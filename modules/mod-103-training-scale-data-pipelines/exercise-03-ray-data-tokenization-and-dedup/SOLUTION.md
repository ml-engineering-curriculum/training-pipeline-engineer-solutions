# Exercise 03 — Ray Data Tokenization and Dedup Over Parquet

Reference solution for an implementation exercise: use [Ray Data][raydata-docs]
to tokenize and deduplicate a Parquet-backed text corpus into training-ready
shards, with the pipeline running across a Ray cluster rather than a single
box.

The exercise is scoped to the **preprocessing** job, not training. The
deliverable is a reproducible dataset artefact (either MDS shards for
Exercise 02, or WebDataset tar shards for Exercise 01) with duplicates
removed and tokenization already applied.

---

## 1. Solution overview

Training-scale corpora are too large to tokenize and deduplicate on a single
machine within an acceptable wall-clock budget. Ray Data gives three things
that matter for this job:

- **Distributed streaming execution** — a lazy dataset that reads Parquet
  with pushdown, applies user functions as streaming operators, and writes
  output without materialising the whole corpus in memory. [^ray-data-overview]
- **Vectorised UDFs** via `map_batches` — the natural shape for Hugging-Face
  tokenizers, which are many-× faster on batches than single records. [^ray-data-transforming]
- **A per-batch key extractor + `groupby().aggregate()`** that scales the
  dedup step across the cluster without fitting the hash table on one node. [^ray-data-groupby]

The solution follows this sequence:

1. Read the Parquet corpus with `ray.data.read_parquet` (column pruning +
   filter pushdown).
2. Normalise text and compute a dedup key with a batched UDF.
3. Group by the dedup key and keep one representative per key.
4. Tokenize the deduped stream with a batched UDF.
5. Write out in the training-ready shard format of choice.

Exact dedup on URL or document hash is the baseline; near-dedup (MinHash
LSH) is treated as an extension and gated behind clear scope notes.

> Scope note: "dedup" here means *exact* dedup on a deterministic key
> (URL-normalized, or sha256 of normalized text). Near-dedup via MinHash
> LSH is discussed in §2.6 as an extension; it is out-of-scope for the
> pass bar because it requires a tunable similarity threshold that should
> be decided by the dataset owner.

---

## 2. Worked answer / implementation

### 2.1 Cluster assumptions

The pipeline is written to run on a Ray cluster, not `ray.init(local=True)`.
Pin:

| Dimension | Pinned value | Why |
|---|---|---|
| Ray version | 2.x LTS line (check `ray --version` and record it) | Ray Data APIs stabilised in 2.x; earlier versions used `Dataset.map_batches` differently |
| Cluster size | ≥ 4 worker nodes × 32 vCPU for the worked example | Enough parallelism to exercise shuffle-based groupby; scale up for a real corpus |
| Object store spill dir | fast local NVMe | Ray spills to disk under memory pressure; cheap disk kills wall-clock [^ray-data-overview] |
| Tokenizer | `transformers.AutoTokenizer.from_pretrained("<model>")` with `use_fast=True` | Fast tokenizers are implemented in Rust and scale well on `map_batches` |
| Input | Parquet with row groups ≥ 64 MiB | Ray reads one row group per task; tiny row groups break parallelism |

### 2.2 Reading Parquet

```python
# pipeline.py (shared imports)
import os
import hashlib
import re
import numpy as np
import ray
from ray.data import Dataset
from transformers import AutoTokenizer

TEXT_COL = "text"
URL_COL = "url"
DEDUP_KEY = "dedup_key"
TOK_COL = "tokens"
MODEL = "gpt2"
MAX_LEN = 2048

def read_corpus(input_glob: str) -> Dataset:
    # Column pruning avoids reading the rest of the row group; filter pushdown
    # avoids deserializing rows that will be dropped.
    ds = ray.data.read_parquet(
        input_glob,
        columns=[URL_COL, TEXT_COL],
        filter=None,  # add a pyarrow.compute expression if a filter is needed
    )
    return ds
```

`read_parquet` returns a streaming `Dataset`; tasks are scheduled one row
group at a time so the cluster never has to hold the whole file in memory.
See the [Ray Data loading guide][raydata-load]. [^ray-data-loading]

### 2.3 Dedup key extraction

A good dedup key is deterministic, cheap, and robust to trivial whitespace
differences. For web-text style corpora the worked example uses a normalized
URL as the primary key, falling back to a normalized-content sha256:

```python
WS_RE = re.compile(r"\s+")

def normalize_url(u: str) -> str:
    # Strip scheme, trailing slash, lowercase host. No parse-the-world.
    u = (u or "").strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = u.split("?")[0].split("#")[0]
    return u.rstrip("/")

def normalize_text(t: str) -> str:
    return WS_RE.sub(" ", (t or "").strip())

def hash_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()

def add_dedup_key(batch: dict) -> dict:
    urls = batch.get(URL_COL, [""] * len(batch[TEXT_COL]))
    keys = []
    for u, t in zip(urls, batch[TEXT_COL]):
        nu = normalize_url(u)
        keys.append(nu if nu else hash_text(normalize_text(t)))
    batch[DEDUP_KEY] = np.asarray(keys)
    return batch
```

Called through `map_batches(add_dedup_key, batch_format="numpy")`; this keeps
the UDF vectorised and avoids per-record Python overhead. [^ray-data-transforming]

### 2.4 Exact dedup with `groupby`

```python
def dedup_exact(ds: Dataset) -> Dataset:
    ds = ds.map_batches(add_dedup_key, batch_format="numpy")
    # Keep the first record per key. Deterministic by (shuffle seed, group order).
    deduped = (
        ds.groupby(DEDUP_KEY)
          .map_groups(lambda g: g.slice(0, 1), batch_format="pyarrow")
    )
    return deduped
```

`groupby(key).map_groups(f)` triggers a shuffle: Ray partitions the dataset
by hash of `key` so every record with the same key lands on the same worker.
The lambda keeps one record per group. The output row order is **not**
deterministic across runs without a pinned shuffle seed; if determinism
matters, set `DataContext.get_current().random_shuffle_seed` before the
shuffle and record it in the run manifest. [^ray-data-groupby]

For very large corpora where `groupby` shuffle is prohibitive, an acceptable
alternative is two-stage:

1. `map_batches` writes `(key, value_offset)` pairs to a sharded hash file.
2. A second pass reads the dataset again and keeps the first offset per key.

This is more code and is only worthwhile if the first approach does not fit
the cluster.

### 2.5 Tokenization via batched UDFs

Tokenization is the expensive step. Wrap the tokenizer in an actor-like UDF
by using `map_batches` with a class-based callable so the tokenizer loads
once per worker:

```python
class Tokenize:
    def __init__(self, model: str = MODEL, max_len: int = MAX_LEN):
        self.tok = AutoTokenizer.from_pretrained(model, use_fast=True)
        self.max_len = max_len

    def __call__(self, batch: dict) -> dict:
        enc = self.tok(
            list(batch[TEXT_COL]),
            padding=False,
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
            return_tensors=None,
        )
        return {
            "input_ids": np.asarray(enc["input_ids"], dtype=object),
            "attention_mask": np.asarray(enc["attention_mask"], dtype=object),
            DEDUP_KEY: batch[DEDUP_KEY],
        }

def tokenize(ds: Dataset, concurrency: int = 32, batch_size: int = 1024) -> Dataset:
    return ds.map_batches(
        Tokenize,
        batch_size=batch_size,
        batch_format="numpy",
        concurrency=concurrency,                      # number of concurrent workers
        num_cpus=1,
    )
```

Three things this commits to:

- **Class-based UDF, not a plain function.** `map_batches` instantiates the
  class once per worker and reuses the tokenizer across batches. A plain
  function would reload the tokenizer every call. [^ray-data-transforming]
- **`batch_format="numpy"` and `use_fast=True` tokenizer.** Both shift work
  from Python to Rust.
- **`concurrency=32`.** Explicit worker count. Ray's default autoscaling
  works but `concurrency` is the knob you should actually set so the number
  of tokenizers is bounded; too many tokenizers compete for memory with no
  throughput gain.

### 2.6 Writing output shards

Two sensible sinks, matching the other exercises:

```python
def write_parquet(ds: Dataset, out_dir: str):
    ds.write_parquet(out_dir)

def write_mds(ds: Dataset, out_dir: str):
    from streaming.base import MDSWriter
    columns = {"tokens": "ndarray:uint32", "attention_mask": "ndarray:uint8"}
    def _write_partition(batch, ctx):
        # Writing per-partition keeps the writer local to each worker.
        with MDSWriter(out=os.path.join(out_dir, f"part-{ctx.task_id}"),
                       columns=columns, size_limit=1 << 26,
                       compression="zstd:7", hashes=["sha1"]) as w:
            for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
                w.write({
                    "tokens": np.asarray(ids, dtype=np.uint32),
                    "attention_mask": np.asarray(mask, dtype=np.uint8),
                })
        return {"written": np.asarray([len(batch["input_ids"])])}
    ds.map_batches(_write_partition, concurrency=16).materialize()
```

`write_parquet` is the simplest sink; use it for the intermediate stage
and for Ray-native downstream jobs. The MDS variant goes straight into
Exercise 02's reader.

### 2.7 Near-dedup (extension, not pass-bar)

For near-duplicate detection (very common in web corpora), the standard
move is MinHash-LSH:

1. Shingle each document into word 5-grams.
2. Compute a MinHash signature (e.g., 128 permutations) per document with a
   batched UDF.
3. Bucket signatures into LSH bands; two documents in the same band for any
   band are near-duplicate candidates.
4. Group candidates and keep one representative per cluster.

Each stage is a `map_batches` plus a final `groupby` on the band id. Pin
the similarity threshold explicitly (e.g., Jaccard ≥ 0.8) and record it in
the run manifest. Near-dedup is documented in the CCNet and C4 papers;
cite whichever one the dataset owner's taste matches and pin the
parameters they used.

### 2.8 Putting it together

```python
def main(input_glob: str, out_dir: str):
    ray.init()  # or ray.init(address="auto") on a running cluster
    ds = read_corpus(input_glob)
    ds = dedup_exact(ds)
    ds = tokenize(ds)
    write_parquet(ds, out_dir)   # or write_mds for Exercise 02 interop

if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
```

No orchestration framework needed — this is one Python file submitted as a
Ray job.

---

## 3. Validation steps

A reviewable solution attaches the output of each of these:

1. **Row-group sizing of the input.** Print the mean row-group size of the
   input Parquet; if < 16 MiB, document why and consider recompacting first.
2. **Dedup correctness.** Count rows before and after `dedup_exact`; pick
   five keys at random and verify only one record per key survives.
3. **Tokenizer idempotency.** Re-tokenize a sample of 100 documents and
   compare byte-for-byte against the pipeline output; they must match.
4. **Length distribution.** Histogram of `len(input_ids)` after
   tokenization. A pile of zeros means the normalizer is dropping content;
   a pile at `MAX_LEN` means truncation is dominant and you may want a
   longer `max_length`.
5. **Determinism.** Run the pipeline twice with the same seed and the same
   input; compare dataset digests. The deduped, tokenized sample counts
   must match exactly; the per-row order may differ unless you pin the
   shuffle seed.
6. **Backpressure.** Record Ray Data metrics (`ray.data.DataContext`) during
   the run. If any operator consistently has > 90 % input queue utilization,
   you are IO-bound; look at `concurrency` on the preceding stage.
7. **Output readability.** Round-trip: open a random output shard with the
   downstream training loader (Exercise 02 or Exercise 01) and iterate a
   few hundred samples; they should decode cleanly.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Streaming vs. materialized | Dataset is `.to_pandas()`-collected on one node | Streaming `Dataset` throughout; `materialize()` only at the sink | Author explains where backpressure propagates |
| Dedup definition | "Dedup" done by Python `set()` on one worker | Deterministic key, group-based dedup, scales across cluster | Key normalization rules documented and justified |
| Tokenizer reuse | Tokenizer reloaded per batch | Class-based UDF loads tokenizer once per worker | `concurrency` chosen by throughput measurement |
| Concurrency control | `concurrency` not set; autoscaler decides | `concurrency` explicitly set for the two hot stages | Author shows a sweep across values |
| Output format | Writes raw JSON or uncompressed Parquet | Parquet with reasonable row-group size, or MDS/WebDataset | Output is byte-identical across two runs with the same seed |
| Validation | No post-run checks | Row count, length histogram, hash check | Round-trip through the training loader |
| Determinism | Shuffle seed not set; row order differs across runs | Seed set, dataset digest stable per run | Near-dedup section exists with pinned similarity threshold |

Pass bar: ≥ 10 / 14, with no 0 in "Dedup definition" or "Validation".

---

## 5. Common mistakes

- **Using `ds.to_pandas()` on the full corpus.** Collects the dataset onto
  one node and defeats every reason you reached for Ray Data. Only collect
  tiny samples (e.g., `ds.limit(100).to_pandas()`) for debugging.
- **Per-row UDFs instead of `map_batches`.** 10–100× slower for tokenizers.
  Always batch.
- **Reloading the tokenizer each batch.** The Hugging-Face `AutoTokenizer`
  import plus initialisation costs tens to hundreds of milliseconds; call
  it once per worker via the class-based UDF.
- **Treating URL normalization as parsing.** `urllib.parse` + a CDN-specific
  normalizer is the correct answer for a production corpus; a one-line
  regex is a worked-example approximation and should be labelled as such
  in the run manifest.
- **Forgetting to pin the shuffle seed.** `groupby` in Ray Data triggers a
  shuffle; without a pinned seed the output row order is not reproducible.
- **Writing Parquet with tiny row groups.** Downstream readers (including
  Ray Data itself) parallelize on row groups. Fewer, larger row groups beat
  many tiny ones; set `write_parquet(..., partition_cols=...)` thoughtfully.
- **Confusing exact and near-dedup.** Near-dedup requires a similarity
  threshold that the dataset owner must pin; do not sneak it into the
  "dedup" baseline.
- **Running on `ray.init(local=True)` forever.** Local mode is for unit
  tests. A real preprocessing job runs on a cluster; local mode hides
  schedulability bugs that only appear at scale.

---

## 6. References

Primary — Ray Data:

- Ray Data overview: <https://docs.ray.io/en/latest/data/data.html>
- Loading data (Parquet): <https://docs.ray.io/en/latest/data/loading-data.html>
- Transforming data (`map_batches`): <https://docs.ray.io/en/latest/data/transforming-data.html>
- Grouping / shuffling data: <https://docs.ray.io/en/latest/data/shuffling-data.html>
- Writing data: <https://docs.ray.io/en/latest/data/saving-data.html>

Supporting:

- Hugging Face Tokenizers — <https://huggingface.co/docs/tokenizers/>
- Apache Arrow / Parquet file structure — <https://arrow.apache.org/docs/>
- MosaicML Streaming (for the MDS output path): <https://docs.mosaicml.com/projects/streaming/>

Governance anchors (cite in the operability section of the deliverable):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (the `Measure` function covers length-distribution and dedup-rate
  reporting as dataset-quality properties).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (ML02 Data Poisoning — a dedup step that drops a copy of an adversarial
  seed is a direct ML02 control; document which representative wins).
- MITRE ATLAS — <https://atlas.mitre.org/>
  (supply-chain and data-poisoning techniques against the training corpus;
  the dedup pass is one of the countermeasures).

Version note: Ray Data API names changed between 2.4 and the current LTS.
Pin the Ray version in the job image and quote it in the run manifest.

[raydata-docs]: https://docs.ray.io/en/latest/data/data.html
[raydata-load]: https://docs.ray.io/en/latest/data/loading-data.html

[^ray-data-overview]: Ray Data overview — <https://docs.ray.io/en/latest/data/data.html>
[^ray-data-loading]: Ray Data loading guide — <https://docs.ray.io/en/latest/data/loading-data.html>
[^ray-data-transforming]: Ray Data transforming guide — <https://docs.ray.io/en/latest/data/transforming-data.html>
[^ray-data-groupby]: Ray Data shuffling / groupby guide — <https://docs.ray.io/en/latest/data/shuffling-data.html>
