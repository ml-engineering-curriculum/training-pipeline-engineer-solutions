# Exercise 02 — MosaicML StreamingDataset Conversion with Deterministic Resume

Reference solution for an implementation exercise: convert an existing dataset
into the [MosaicML Streaming][streaming-gh] `.mds` shard format and demonstrate
that a training job can **resume mid-epoch after any restart** without
skipping, repeating, or reordering samples relative to the pre-crash run.

The two deliverables that matter are:

1. A working MDS writer that produces a shard tree the `StreamingDataset`
   loader can consume from object storage.
2. A crash/restart drill that proves the loader's resume contract — same seed,
   same shuffle order, and the training continues on the *next unseen* sample.

---

## 1. Solution overview

MosaicML Streaming is built around three commitments:

- **Content-addressed shards.** Samples are laid out in `.mds` binary shards
  with an `index.json` that lists every shard, its size, and the offset of
  every sample inside it. A reader can seek to any sample without touching
  the other shards. [^streaming-dataset-format]
- **Elastic determinism.** The shuffle order is derived from `(seed, epoch,
  world_size, canonical_num_nodes)` — not from a shuffled list materialised
  at load time. Two jobs that share those four values produce the same
  per-rank sample sequence even if the number of nodes differs (hence
  "canonical"). [^streaming-shuffle]
- **State-dict resume.** `StreamingDataLoader.state_dict()` and
  `load_state_dict()` snapshot the dataset's position (sample counter and
  shuffle state) so that a `checkpoint + resume` lands the next step on the
  sample the original run would have seen next. [^streaming-resume]

A correct solution glues those three together: write MDS shards, consume them
through `StreamingDataset` wrapped by `StreamingDataLoader`, and persist the
dataloader state alongside model and optimizer state in every checkpoint.

> Scope note: this exercise does not require you to design a new shuffle
> algorithm. It requires you to **choose** the Streaming shuffle algorithm
> that fits your topology, pin its parameters, and prove resume works.

---

## 2. Worked answer / implementation

### 2.1 Pinning the target format

A reviewable conversion fixes these values *before* writing a shard:

| Dimension | Pinned value (worked example) | Why |
|---|---|---|
| Columns | `tokens: ndarray:uint32`, `attention_mask: ndarray:uint8` | Pre-tokenized at write time; the training loop does zero tokenization work |
| Shard size | ~64 MiB `size_limit` | Streaming's recommended range for fast random access and small resume slips [^streaming-converting] |
| Compression | `zstd:7` on shard payload | ~2× space savings on text; CPU-cheap to decode in workers |
| Hashing | `sha1` per shard, stored in `index.json` | Lets the loader detect truncated downloads |
| Output URL | `s3://bucket/dataset/mds/` | Object store is the canonical remote; local disk is the `local` cache |
| World-size planning | `canonical_num_nodes = 8` | The number of nodes the shuffle order is *derived for* — pin this independently of any particular run's node count |
| Shuffle algorithm | `py1e` (default in current releases) | Elastic-deterministic; see 2.4 |
| Seed | `17` | Any fixed integer; record it in the run manifest |

`canonical_num_nodes` is the one knob new users most often get wrong. It is
*not* the number of nodes the first job runs on — it is the number of nodes
you promise all future resumes will be derived from. Change it and the
shuffle order changes; keep it fixed across a dataset's lifetime and you can
resume on any node count. [^streaming-shuffle]

### 2.2 Writing MDS shards with `MDSWriter`

```python
# write_mds.py
from pathlib import Path
import numpy as np
from streaming.base import MDSWriter

COLUMNS = {
    "tokens": "ndarray:uint32",
    "attention_mask": "ndarray:uint8",
}

def iter_samples(src):
    for rec in src:
        yield {
            "tokens": np.asarray(rec["input_ids"], dtype=np.uint32),
            "attention_mask": np.asarray(rec["attention_mask"], dtype=np.uint8),
        }

def main(src, out_dir, size_limit=1 << 26, compression="zstd:7", hashes=("sha1",)):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with MDSWriter(
        out=out_dir,
        columns=COLUMNS,
        size_limit=size_limit,
        compression=compression,
        hashes=list(hashes),
    ) as out:
        for sample in iter_samples(src):
            out.write(sample)
```

Notes tied to the API:

- `columns` fixes the schema and dtypes; the writer refuses to mix shapes
  within a column. Pre-tokenization happens *here*, once, not inside the
  training loop.
- `size_limit` is a soft cap — the writer rotates shards when a sample would
  push the shard past the limit.
- `compression` and `hashes` are per-shard; both land in `index.json` so the
  reader can validate on download. [^streaming-converting]

Running this writes a directory tree:

```
s3://bucket/dataset/mds/
├── shard.00000.mds.zstd
├── shard.00001.mds.zstd
├── …
└── index.json
```

`index.json` enumerates every shard with its compressed size, raw size,
sample count, and hash. This is the metadata the loader downloads first;
individual shards are fetched lazily. [^streaming-dataset-format]

### 2.3 Reading with `StreamingDataset` + `StreamingDataLoader`

```python
# loader.py
import torch
from streaming import StreamingDataset, StreamingDataLoader

def make_dataset():
    return StreamingDataset(
        remote="s3://bucket/dataset/mds/",
        local="/mnt/local-nvme/dataset-cache",
        shuffle=True,
        shuffle_seed=17,
        shuffle_algo="py1e",
        num_canonical_nodes=8,
        batch_size=16,       # per-device micro-batch; needed for correct resume slop math
        predownload=8 * 16,  # ~ 8 batches of lookahead per worker
    )

def make_loader():
    return StreamingDataLoader(
        make_dataset(),
        batch_size=16,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )
```

What each knob commits to:

- `remote` + `local` is Streaming's canonical cache contract — shards are
  downloaded on demand from `remote` into `local`, deleted when the shard is
  evicted, and never written back. Use a fast local SSD. [^streaming-dataset-format]
- `shuffle=True` plus `shuffle_seed` and `shuffle_algo` picks a deterministic
  elastic shuffle (see 2.4).
- `num_canonical_nodes=8` must match whatever value you committed to when
  writing / registering the dataset. Different canonical values ⇒ different
  shuffle streams.
- `batch_size` on `StreamingDataset` is the **per-device** micro-batch, used
  internally for resume alignment. It must match the `batch_size` on
  `StreamingDataLoader` (and your actual training micro-batch). [^streaming-resume]
- `StreamingDataLoader` is the subclass of `torch.utils.data.DataLoader`
  that exposes `state_dict()` / `load_state_dict()`. **Do not** wrap
  `StreamingDataset` in plain `DataLoader` if you need resume; the state
  lives on the `StreamingDataLoader`. [^streaming-resume]

### 2.4 Choosing a shuffle algorithm

Streaming ships several algorithms; the ones you need to know are:

| Algo | Property | When to pick |
|---|---|---|
| `py1e` | Elastic, deterministic across node count given fixed `num_canonical_nodes`. Shuffles inside shuffle-blocks so adjacent samples don't come from the same shard. | **Default.** Works for most dense pretraining jobs. |
| `py2s` | Two-stage shuffle; higher memory, better mixing when shard counts are small. | Small datasets or small shard counts |
| `naive` | Full shard shuffle, loads a shard-list permutation in each worker. | Never in production; useful for debugging. |

All three are listed in Streaming's shuffle documentation. [^streaming-shuffle]
For the worked example we take `py1e` because the elastic-determinism
property is exactly what the resume contract needs — re-running on 4 nodes
or 16 nodes gives the same per-sample order as the original 8-node run.

### 2.5 Persisting dataloader state in checkpoints

The point of the exercise. Save and restore dataloader state alongside the
model state:

```python
# checkpoint.py
import torch

def save_checkpoint(path, model, optimizer, loader, step):
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "loader": loader.state_dict(),   # StreamingDataLoader state
    }, path)

def load_checkpoint(path, model, optimizer, loader):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    loader.load_state_dict(ckpt["loader"])
    return ckpt["step"]
```

Three invariants the training loop must uphold:

1. **Save after the step, before the next batch.** If you save in the middle
   of a step, the dataloader's internal counter is at the next sample but
   the model and optimizer haven't applied that step. On resume the sample
   is skipped, not replayed.
2. **Rank-0 writes the checkpoint; all ranks save their own dataloader
   state.** Each rank has an independent `StreamingDataLoader` state; a
   single rank's state is not enough. Use rank-sharded checkpoints or
   gather and write per-rank state.
3. **Resume on the same `batch_size` and `num_canonical_nodes`.** Changing
   either of these across a resume changes the sample stream and the
   training loss will take a visible step.

### 2.6 Training-loop skeleton with resume

```python
# train.py
import torch, torch.distributed as dist

def train(steps, model, optimizer, loader, ckpt_path, save_every=1000):
    start = 0
    if ckpt_path.exists():
        start = load_checkpoint(ckpt_path, model, optimizer, loader)
    model.train()
    it = iter(loader)
    for step in range(start, steps):
        batch = next(it)
        loss = model(**batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step and step % save_every == 0 and dist.get_rank() == 0:
            save_checkpoint(ckpt_path, model, optimizer, loader, step + 1)
```

Deliberately boring. The resume correctness lives in the loader, not in the
training loop.

---

## 3. Validation steps

A reviewable solution attaches the output of each of these:

1. **Schema conformance.** Open the generated `index.json`, print the
   column set, dtype set, and shard count, and confirm they match §2.1.
2. **Hash check.** Pick five shards at random, re-fetch them, and recompute
   the sha1. Streaming does this internally when `validate_hash` is on;
   log the result and confirm no mismatch. [^streaming-dataset-format]
3. **Replay determinism.** Run two short sessions (say, 50 steps each) from
   scratch with the same seed and world size. Hash the first token-id vector
   of batch 0 and batch 25 in both runs; they must match exactly.
4. **Elastic determinism.** Run 50 steps on 2 nodes and 50 steps on 4 nodes
   with the same `num_canonical_nodes`. The global sample sequence (sorted
   across ranks) over the same number of global samples must match.
5. **Resume contract — happy path.** Run 100 steps, save at step 50, kill
   the process, restart. Record the input-id sum of batches 50–99 in both
   the uninterrupted and resumed runs; they must match.
6. **Resume contract — mid-epoch.** Pick a step that crosses a shard
   boundary (easy to find by logging the current shard in each worker).
   Verify the resumed sample matches the uninterrupted sample.
7. **Local-cache bound.** Set a `cache_limit` smaller than the dataset,
   run to completion, and confirm the loader evicts shards without
   deadlocking or re-downloading in a hot loop. [^streaming-dataset-format]

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Schema fit | Columns include raw text (tokenization happens inside the training loop) | Pre-tokenized columns with fixed dtypes | Author documents dtype choice (`uint32` vs `int64`) against vocab size |
| Shard sizing | Shards wildly off recommended size, no hash, no compression recorded | `size_limit` in §2.1 range, zstd compression, sha1 hash | Writer is idempotent + can resume a partial write |
| Reader config | Shuffle off, or `num_canonical_nodes` not pinned | Deterministic shuffle, canonical nodes pinned, `batch_size` consistent | Author explains why `py1e` was chosen over `py2s` |
| State persistence | Only model/optimizer saved; dataloader re-starts from epoch 0 | `StreamingDataLoader.state_dict()` saved and restored | Per-rank state saved + resume works across a different node count |
| Determinism proof | No determinism check attached | Replay + resume checks pass | Also shows elastic determinism across world sizes |
| Cache management | Local cache unbounded; eventually fills disk | `cache_limit` set, no runtime deadlock | Author plots cache hit-rate vs. `predownload` |
| Boundary handling | Resume crosses a shard boundary and skips or repeats samples | Cross-boundary resume reproduces uninterrupted stream | Author adds a dedicated test for the boundary case |

Pass bar: ≥ 10 / 14, with no 0 in "State persistence" or "Determinism proof".

---

## 5. Common mistakes

- **Wrapping `StreamingDataset` with plain `DataLoader`.** The state_dict
  machinery lives on `StreamingDataLoader`; the plain DataLoader cannot
  resume mid-epoch. [^streaming-resume]
- **Changing `num_canonical_nodes` between runs.** Different canonical value
  = different shuffle stream. A run that resumes with a different canonical
  value will land in the wrong part of the dataset and training loss will
  jump.
- **Changing `batch_size` across resume.** Streaming's internal position
  counter is denominated in samples, but alignment relies on knowing the
  micro-batch at save time. Resume on the same `batch_size` or the resume
  math is wrong.
- **Not calling `load_state_dict` on rank 0 only.** Every rank must restore
  its own dataloader state. A broadcast of one rank's state desynchronises
  the ranks.
- **Letting local cache grow unbounded.** Set `cache_limit`, otherwise a
  multi-TB dataset will fill every node disk on the first epoch.
- **Dropping `shuffle_seed`.** Defaults to `9176`, but relying on the default
  is a correctness landmine. Pin the seed in the run manifest.
- **Mixing `MDSWriter` output across disjoint runs without merging
  `index.json`.** Each writer invocation produces an `index.json` for *its*
  shards. To extend a dataset, use Streaming's merge utility, not a manual
  file copy. [^streaming-converting]
- **Saving the checkpoint mid-step.** The dataloader has advanced; the model
  hasn't. On resume the step is skipped. Save *after* `optimizer.step()`.

---

## 6. References

Primary — the MosaicML Streaming project itself:

- Repository and README: <https://github.com/mosaicml/streaming>
- Streaming docs root: <https://docs.mosaicml.com/projects/streaming/>
- Dataset format (`MDSWriter`, `index.json`, hashes, compression):
  <https://docs.mosaicml.com/projects/streaming/en/stable/getting_started/dataset_format.html>
- Converting datasets:
  <https://docs.mosaicml.com/projects/streaming/en/stable/preparing_datasets/basic_dataset_conversion.html>
- Shuffle algorithms (`py1e`, `py2s`, canonical nodes):
  <https://docs.mosaicml.com/projects/streaming/en/stable/dataset_configuration/shuffling.html>
- Deterministic resume (`StreamingDataLoader.state_dict`):
  <https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html>

Supporting:

- PyTorch `DataLoader` and `IterableDataset`: <https://docs.pytorch.org/docs/stable/data.html>

Governance anchors (cite in the operability section of the deliverable):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (the `Manage` function covers recovery-from-failure as a governance
  property of the training pipeline, not a vibe).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (training-data integrity — ML02 — is enforced by the shard hashes and
  `validate_hash`).
- MITRE ATLAS — <https://atlas.mitre.org/>
  (ML supply-chain techniques touching training-data staging; MDS shard
  hashes are the countermeasure for shard tampering).

Version note: Streaming's defaults for `shuffle_algo` and
`num_canonical_nodes` have shifted across releases. Pin the Streaming
version in your lab image and quote it in the run manifest.

[streaming-gh]: https://github.com/mosaicml/streaming

[^streaming-dataset-format]: Streaming — "Dataset format" — <https://docs.mosaicml.com/projects/streaming/en/stable/getting_started/dataset_format.html>
[^streaming-converting]: Streaming — "Basic dataset conversion" — <https://docs.mosaicml.com/projects/streaming/en/stable/preparing_datasets/basic_dataset_conversion.html>
[^streaming-shuffle]: Streaming — "Shuffling" — <https://docs.mosaicml.com/projects/streaming/en/stable/dataset_configuration/shuffling.html>
[^streaming-resume]: Streaming — "Fast resumption" — <https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html>
