# Exercise 01 — WebDataset Tar-Shard Pipeline That Saturates 8 GPUs

Reference solution for an implementation exercise: write a tar-shard dataset in
the [WebDataset][wds-gh] format, consume it with a PyTorch `DataLoader`, and
demonstrate that the resulting pipeline is **not** the bottleneck for a
dense-transformer step on an 8-GPU node.

The point of the exercise is not to copy a notebook — it is to produce a
pipeline where the GPU-side step time is the critical path and every ingest
parameter is chosen against a measured number rather than a vibe.

---

## 1. Solution overview

A "saturation" claim has three parts, and the solution must deliver all three:

1. **A shard layout** — count, size, and compression — that lets the loader
   keep every worker busy with sequential IO rather than per-sample seeks.
2. **A dataloader recipe** — `num_workers`, prefetch, decode fused with
   tokenization, correct shuffling at both shard and sample level — that
   produces a batch in less wall-clock than one GPU step.
3. **A measurement**: GPU-side step time with real data must match GPU-side
   step time with a synthetic batch of the same shape, within a few percent.
   Anything bigger is the pipeline stalling the GPUs; smaller is
   measurement noise.

WebDataset is a thin convention on top of POSIX tar — ordered groups of files
that share a stem are one sample — plus a small Python iterator stack that
expands brace-globs of shard URLs, decodes, batches, and plugs into PyTorch's
`IterableDataset` interface. The convention is documented at
[webdataset/webdataset][wds-gh] and formalized in the project's [getting-started
tutorial][wds-start] and [`DataPipeline` API][wds-api]. The solution leans on
the official API; no custom tar parsing is needed.

> Scope note: "saturate 8 GPUs" in this exercise means the ingest keeps all
> eight GPUs ≥ 95 % busy on a dense transformer step for the duration of a
> short (≥ 1000-step) soak. It does not mean extracting peak IOPs from the
> storage layer — that is Exercise 04's job.

---

## 2. Worked answer / implementation

### 2.1 Shard sizing

WebDataset shards should be large enough that a worker reads them
sequentially for many samples before moving on, and small enough that losing
one does not dominate the epoch. The common operating range cited in the
project docs is **~1 GB per shard**, with the shard count chosen so each
`DataLoader` worker visits many shards per epoch. [^wds-bestpractices]

For an 8-GPU node with 8 workers per rank and a dataset on the order of
hundreds of GB to a few TB:

| Parameter | Value | Why |
|---|---|---|
| Target shard size | ~1 GB (0.5–2 GB) | Sequential read amortizes per-shard open cost; losing one is ≤ 0.3 % of a 300 GB dataset |
| Samples per shard | 10k–100k | Many shuffle-buffer refills per shard; sample size and compression set the exact number |
| Shards per worker per epoch | ≥ 10 | Per-worker shard shuffle has enough entropy to avoid epoch-to-epoch collisions |
| Total shards | ≥ `num_workers × ranks × 10` ≈ **640+** for 8 GPUs × 8 workers | Keeps the per-worker shard list long enough that a failed shard is one in many |

Shards are written as the loose tar convention `shard-{000000..000999}.tar`.
No internal subdirectories — the stem is the sample key.

Compression. **Do not gzip the tar itself.** gzip forces sequential decompress
of the entire shard, breaks random seek inside the shard, and blocks the
`tarfile` reader on a single CPU per shard; use `.tar` and compress *per
column* instead (JPEGs stay JPEG, numpy arrays go through `.npy`, text can
use `.txt` or `.gz` per-sample). This matches the project's own
guidance. [^wds-bestpractices]

### 2.2 Writing shards with `ShardWriter`

```python
# write_shards.py — single-process shard writer.
# For a very large dataset, run one of these per data partition and collect.
import io
from pathlib import Path
import webdataset as wds

def iter_samples(src):
    """Yield (key, dict) pairs. Replace with your source iterator."""
    for i, record in enumerate(src):
        key = f"{i:09d}"
        # keys after __key__ become suffixes: __key__.jpg, __key__.cls, etc.
        yield {
            "__key__": key,
            "jpg": record["image_bytes"],   # already JPEG-encoded
            "cls": str(record["label"]).encode("ascii"),
        }

def main(src, out_dir, max_size_bytes=1 << 30, max_count=100_000):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pattern = str(Path(out_dir) / "shard-%06d.tar")
    with wds.ShardWriter(pattern, maxsize=max_size_bytes, maxcount=max_count) as sink:
        for sample in iter_samples(src):
            sink.write(sample)
```

`ShardWriter` rotates shards when either `maxsize` or `maxcount` fires, both
of which match the sizing table above. The pattern string is a C-style
`printf` spec because it is passed through directly. See the
[`ShardWriter` reference][wds-api].

Important invariants the writer must maintain:

- **Sample grouping by stem.** All files for one sample share `__key__`, and
  the tar reader groups them by consecutive matching stems. The writer must
  emit them contiguously; interleaving will split samples silently.
- **Encoded bytes in, not decoded tensors.** Keep JPEGs as JPEGs on disk —
  decode on the GPU-side workers, not at write time. This is the single
  biggest win for shard size and read throughput.
- **A sidecar manifest.** Write a JSON manifest alongside the shards with
  `{shard_name, num_samples, size_bytes, sha256}` per shard. The epoch
  loader can use it for sanity checks and for the resume logic in
  Exercise 02. Not required by WebDataset itself, but strictly required for
  reviewable training.

### 2.3 Reading shards into a dataloader

```python
# loader.py — WebDataset reader paired with a PyTorch DataLoader.
import torch
import webdataset as wds
from torch.utils.data import DataLoader

SHARD_URLS = "pipe:aws s3 cp s3://bucket/dataset/shard-{000000..000999}.tar -"

def decode_sample(sample):
    # sample is a dict keyed by file suffix; decoding is explicit.
    img = torch.frombuffer(sample["jpg"], dtype=torch.uint8)
    cls = int(sample["cls"].decode())
    return img, cls

def make_dataset(urls=SHARD_URLS, shuffle_shards=2000, shuffle_samples=10_000, batch_size=128):
    return (
        wds.WebDataset(urls, shardshuffle=shuffle_shards, nodesplitter=wds.split_by_node)
        .shuffle(shuffle_samples)        # per-worker sample shuffle buffer
        .decode()                        # default decoders for common types
        .to_tuple("jpg", "cls")
        .map(decode_sample)
        .batched(batch_size, partial=False)
    )

def make_loader(batch_size=128, num_workers=8):
    ds = make_dataset(batch_size=batch_size)
    return DataLoader(
        ds,
        batch_size=None,                 # batching done inside WebDataset
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
```

The key points this recipe commits to, each tied to an official behaviour:

- `pipe:` URL opens an arbitrary shell command and streams stdout. This is
  how WebDataset talks to S3, GCS, or a `curl`-able endpoint without needing
  a filesystem mount. [^wds-start]
- `shardshuffle` is the shard-list shuffle before each epoch; the integer is
  a buffer size on the shard list. `nodesplitter=split_by_node` partitions
  the shard list across DDP ranks so no rank sees the same shard in the same
  epoch. [^wds-multinode]
- The sample-level `.shuffle(N)` is a reservoir buffer across whatever the
  current shard is yielding; pick `N` ≥ one shard's worth of samples so the
  per-batch distribution is not bound to one shard's local order.
- `batch_size=None` on the `DataLoader` because batching happens in the
  `WebDataset` pipeline — do not let the DataLoader rebatch and silently
  reorder.
- `persistent_workers=True` keeps the worker pool alive between epochs; the
  warm-up cost of opening shard streams is paid once.
- `prefetch_factor=4` + `pin_memory=True` keeps a small queue of decoded
  batches ready for the main process to copy to the GPU.

### 2.4 Topology and worker count

| Parameter | Value | Why |
|---|---|---|
| Ranks | 8 (one per GPU) | 1:1 rank:GPU is the standard DDP/FSDP topology |
| `num_workers` per rank | 4–8 | Enough CPU parallelism to keep the GPU fed; see the measurement below for how to pick exactly |
| Shard split | by rank × by worker | `split_by_node` handles rank; `split_by_worker` handles the per-rank split inside `DataLoader` |
| Shuffle | shard list (2000) + sample reservoir (10 000) | Two-level shuffle is the project's recommended pattern [^wds-start] |

`num_workers` has one correct answer: run the measurement in 2.6 with
`{1, 2, 4, 8}` workers and take the smallest value that holds the GPU ≥ 95 %
busy. More workers past the saturation point only costs CPU and RAM.

### 2.5 Fusing decode and tokenization

For an image pipeline the `.decode()` call does the work; for a text or
multimodal pipeline, insert the tokenizer **inside** the pipeline, not after
it:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")

def tokenize(sample):
    ids = tok(sample["txt"].decode("utf-8"), return_tensors=None,
              truncation=True, max_length=2048)["input_ids"]
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "cls": int(sample["cls"].decode())}

ds = (wds.WebDataset(urls, shardshuffle=2000, nodesplitter=wds.split_by_node)
        .shuffle(10_000)
        .map(tokenize)
        .batched(batch_size))
```

Tokenization is the hot CPU step in a text pipeline. Doing it in the
dataloader workers means it parallelizes with GPU compute for free; doing it
after a `collate_fn` serialises on the main process.

### 2.6 Measuring saturation

Three measurements, in this order. If any one fails, keep tuning before
declaring success.

**M1 — Synthetic baseline.** Replace the loader with a function that returns
random tensors of the same shape and dtype. Record step time averaged over
500 steps after a 100-step warm-up. This is the ceiling.

**M2 — Real-data run.** Switch to the WebDataset loader, same model, same
step count. Record step time the same way.

**M3 — Compare.**

```
saturation_ratio = step_time_synthetic / step_time_real_data
```

Target: **≥ 0.95**. Below 0.90, the pipeline is stalling the GPUs. Diagnose
with:

- `nvidia-smi dmon -s u`: SM utilization dropping below 95 % during the
  measurement window means the GPU is waiting for data.
- `iostat -x 1` (or equivalent for the object store): if read throughput is
  flat and well under link capacity, the issue is CPU/decode-bound, not IO.
- Per-worker timing: enable WebDataset's `wds.filters.info` or wrap the
  pipeline in a simple timer and log per-worker per-batch latency.

### 2.7 A complete, minimal training integration

```python
# train_step.py
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

def train(model, loader, steps, log_every=50):
    device = torch.device("cuda", torch.distributed.get_rank() % 8)
    model = DDP(model.to(device), device_ids=[device.index])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95))
    it = iter(loader)
    for step in range(steps):
        batch = next(it)
        batch = [t.to(device, non_blocking=True) for t in batch]
        loss = model(*batch)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % log_every == 0 and torch.distributed.get_rank() == 0:
            print(f"step={step} loss={loss.item():.4f}")
```

This is deliberately boring: DDP with `non_blocking=True` H2D copy, standard
AdamW, no clever tricks. The clever work lives in the loader, which is the
point of the exercise.

---

## 3. Validation steps

Run these in order and keep the artefacts in the PR for a reviewer:

1. **Shard integrity.** Iterate the full dataset once, count samples per
   shard, compare against the sidecar manifest. Any mismatch = a half-written
   shard or a tar grouping bug.
2. **Shuffle entropy.** Record the first-key of each shard as yielded, hash
   it, and confirm the hash differs across two consecutive epochs. A stable
   hash means `shardshuffle` is off.
3. **Rank disjointness.** Log the shard-URL list each rank processes for
   one epoch; the intersection across ranks for that epoch must be empty.
   `nodesplitter=split_by_node` guarantees this but a reviewer should see
   it demonstrated, not asserted.
4. **Saturation.** Report `saturation_ratio` from §2.6 plus the raw
   `step_time_synthetic` / `step_time_real` numbers and the `nvidia-smi` dmon
   trace.
5. **Determinism knob.** `WebDataset` exposes `seed=` for deterministic
   shuffle; set it and show that two runs with the same seed yield the same
   first batch. (Full-run determinism is Exercise 02's problem.)
6. **Failure handling.** Corrupt one shard (truncate the file at a random
   byte offset). The pipeline should log and skip, not crash; set
   `handler=wds.warn_and_continue` and show the log line in the run output.
7. **Epoch boundary.** Confirm the dataset re-shuffles (new shard order, new
   first batch) on epoch 2. A static dataset across epochs is the single
   most common silent correctness bug.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Shard sizing | Shards too small (< 100 MB) or too large (> 5 GB), or gzipped tar | Sizing matches §2.1, no gzip of the tar itself | Learner explains sizing against their own dataset size and worker count, cites the project guidance |
| Writer correctness | Samples split across shards, wrong grouping, no manifest | ShardWriter used, manifest present, keys unique | Manifest includes per-shard SHA-256 and sample count; writer is idempotent |
| Reader topology | `num_workers` guessed, no rank or worker splitting | `split_by_node`, `split_by_worker`, `persistent_workers`, `pin_memory` set | Worker count chosen by measurement, not by rule of thumb |
| Decoder fusion | Decoding/tokenization happens on the main process after collation | Decoding and tokenization live inside the pipeline workers | Explicit microbenchmark of tokenizer throughput per worker |
| Saturation | No synthetic baseline, or `saturation_ratio` not reported | Synthetic vs. real measured, ratio ≥ 0.95, `nvidia-smi` trace attached | Learner traces one failed saturation attempt and names the root cause |
| Failure handling | A corrupt shard crashes the run | `warn_and_continue` wired, bad shards logged | Sidecar manifest reconciled after a run; count of skipped samples reported |
| Shuffle correctness | No per-sample shuffle, or no epoch-level shard shuffle | Two-level shuffle (shard + sample), seed deterministic | Author shows the first-key hash differs across epochs |

Pass bar: ≥ 10 / 14, with no 0 in "Saturation" or "Shuffle correctness".

---

## 5. Common mistakes

- **gzipping the tar.** The single most common performance footgun. `.tar.gz`
  forces sequential decompress of the whole shard on one CPU and defeats the
  worker pool. Compress per-sample columns, not the tar envelope. [^wds-bestpractices]
- **Picking `num_workers` by rule of thumb.** Both over- and under-configured
  values look similar in `top`. Pick by the M1/M2/M3 measurement.
- **Forgetting `nodesplitter`.** Without `split_by_node`, every rank sees the
  full shard list and the epoch size multiplies by the number of ranks —
  usually noticed when the loss curve looks implausibly smooth.
- **Sample-split across shards.** Writing `__key__.jpg` and `__key__.txt`
  into different shards silently loses samples. The writer must keep all
  files for one key contiguous and in one shard.
- **Dropping `persistent_workers=False` by accident.** Worker startup pays
  the shard-open and decoder-import cost on *every epoch*; with hundreds of
  short epochs during debugging this looks like the pipeline is slow when
  the slowdown is just worker respawn.
- **Measuring one step, not 500.** The first batches include JIT, cudnn
  autotune, allocator warm-up, and S3 TCP handshake. A single-step
  measurement is useless.
- **Treating `shuffle_buffer` and `shardshuffle` as the same knob.** They
  shuffle at different granularities; you need both.
- **Reporting tokens/sec total instead of per-GPU.** Totals hide a 1-GPU
  regression when the pipeline stalls one worker.

---

## 6. References

Primary — the WebDataset project itself:

- Repository and README: <https://github.com/webdataset/webdataset>
- Getting started / tutorial: <http://web.archive.org/web/20240813155235/http://web.archive.org/web/20240813155235/https://webdataset.github.io/webdataset/gettingstarted/>
- API reference (`WebDataset`, `ShardWriter`, filters): <http://web.archive.org/web/20240214233422/http://web.archive.org/web/20240214233422/https://webdataset.github.io/webdataset/api/>
- Multinode training guidance (`split_by_node`, `split_by_worker`): <http://web.archive.org/web/20240214233425/http://web.archive.org/web/20240214233425/https://webdataset.github.io/webdataset/multinode/>

Supporting:

- PyTorch `IterableDataset` and `DataLoader` docs — <https://docs.pytorch.org/docs/stable/data.html>
- PyTorch pinned memory docs — <https://docs.pytorch.org/docs/stable/data.html#memory-pinning>

Governance anchors (training-pipeline attack surface — cite in the operability section of the report):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (the `Measure` function frames saturation ratio and shard integrity as
  measurable attributes rather than vibes).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (training-data integrity — ML02 Data Poisoning — is a direct input to
  shard provenance and the sidecar manifest).
- MITRE ATLAS — <https://atlas.mitre.org/>
  (ML supply-chain techniques touching training-data staging).

Version note: WebDataset's shuffle semantics shifted between the 0.1 and 0.2
line (`shardshuffle` default changed, `WebDataset(...)` composable syntax
added). Pin the version in your lab image and cite it before quoting any
shuffle-buffer number.

[wds-gh]: https://github.com/webdataset/webdataset
[wds-start]: http://web.archive.org/web/20240813155235/http://web.archive.org/web/20240813155235/https://webdataset.github.io/webdataset/gettingstarted/
[wds-api]: http://web.archive.org/web/20240214233422/http://web.archive.org/web/20240214233422/https://webdataset.github.io/webdataset/api/

[^wds-start]: WebDataset getting-started tutorial — <http://web.archive.org/web/20240813155235/http://web.archive.org/web/20240813155235/https://webdataset.github.io/webdataset/gettingstarted/>
[^wds-bestpractices]: WebDataset README, "Best Practices" — <https://github.com/webdataset/webdataset#best-practices>
[^wds-multinode]: WebDataset multinode guidance — <http://web.archive.org/web/20240214233425/http://web.archive.org/web/20240214233425/https://webdataset.github.io/webdataset/multinode/>
