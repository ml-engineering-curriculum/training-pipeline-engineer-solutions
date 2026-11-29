# exercise-01 — DCP Async Save, Stateful Sampler, and Reshard — Solution

## 1. Solution overview

This is an **implementation** exercise. The deliverable is a small trainer
that uses PyTorch Distributed Checkpoint (DCP) to:

1. Save the full training-loop state — model, optimizer, LR scheduler, per-rank
   RNGs, sampler position, step counter, and AMP scaler if used — via
   `torch.distributed.checkpoint.async_save`.
2. Prove via a reshape driver that a checkpoint written at world size `N`
   loads correctly onto world size `M ≠ N`.
3. Produce a `report.md` with numeric comparisons of `none / sync / async`
   save overhead on the learner's own fabric.

The APIs, patterns, and pitfalls below come from the PyTorch Distributed
Checkpoint documentation and the "Getting Started with Distributed
Checkpoint (DCP)" recipe.[^dcp-ref][^dcp-recipe][^dcp-stateful]

No measurements are invented in this solution. The `report.md` sections that
require numbers are presented as *templates* the learner fills in from their
own run; the solution shows the shape, columns, and defensible method, not
fabricated results.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-01-dcp-async-save-and-reshard/
├── trainer.py          # DCP-based trainer with --save-mode flag
├── sampler.py          # Stateful sampler implementing Stateful protocol
├── reshape_test.sh     # N-rank save → M-rank resume driver
├── bench.sh            # none / sync / async measurement harness
├── analyze.py          # reduces JSONL traces → tables for report.md
├── traces/             # per-run JSONL output (gitignored)
└── report.md           # the write-up (templated below)
```

### 2.2 `AppState` — the Stateful wrapper

`AppState` is the single object DCP saves and loads. Implementing the
`Stateful` protocol lets DCP call `state_dict()` / `load_state_dict()`
without the trainer having to know DCP's internals.[^dcp-stateful]

```python
# trainer.py (excerpt)
import random
import numpy as np
import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)

class AppState(Stateful):
    """
    Single Stateful object DCP saves/loads. Every field here is part of the
    recoverable training state — anything NOT in state_dict will reset to
    its post-init value on resume.
    """

    def __init__(self, model, optim, scheduler, sampler, scaler=None):
        self.model = model
        self.optim = optim
        self.scheduler = scheduler
        self.sampler = sampler       # see sampler.py below
        self.scaler = scaler         # torch.cuda.amp.GradScaler or None
        self.step = 0

    def state_dict(self):
        # Use the DCP state-dict helpers so FSDP2 DTensors are shaped right.
        opts = StateDictOptions(full_state_dict=False, cpu_offload=False)
        msd = get_model_state_dict(self.model, options=opts)
        osd = get_optimizer_state_dict(self.model, self.optim, options=opts)
        sd = {
            "model": msd,
            "optim": osd,
            "scheduler": self.scheduler.state_dict(),
            "sampler": self.sampler.state_dict(),
            "step": self.step,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(),
            "rng_py": random.getstate(),
            "rng_np": np.random.get_state(),
        }
        if self.scaler is not None:
            sd["scaler"] = self.scaler.state_dict()
        return sd

    def load_state_dict(self, sd):
        opts = StateDictOptions(full_state_dict=False, cpu_offload=False)
        set_model_state_dict(self.model, sd["model"], options=opts)
        set_optimizer_state_dict(self.model, self.optim, sd["optim"], options=opts)
        self.scheduler.load_state_dict(sd["scheduler"])
        self.sampler.load_state_dict(sd["sampler"])
        self.step = int(sd["step"])
        torch.set_rng_state(sd["rng_cpu"])
        torch.cuda.set_rng_state(sd["rng_cuda"])
        random.setstate(sd["rng_py"])
        np.random.set_state(sd["rng_np"])
        if self.scaler is not None and "scaler" in sd:
            self.scaler.load_state_dict(sd["scaler"])
```

Why each field is required:

| Field | Why checkpointed |
|---|---|
| `model` (sharded) | Parameters are the thing we are training; without them the resume is a cold start. |
| `optim` (sharded) | Adam moments encode gradient history; dropping them resets effective LR for several thousand steps. |
| `scheduler` | Warmup / decay are step-indexed; without the scheduler state the LR jumps on resume. |
| `sampler` | Without the position the dataloader re-emits already-seen batches; loss trace discontinuity. |
| `step` | Scheduler + logs + `save_every` arithmetic are all step-indexed. |
| `rng_cpu`, `rng_cuda`, `rng_py`, `rng_np` | Dropout / augmentation / init use these; without them post-resume steps are not deterministic replays. |
| `scaler` (AMP only) | The dynamic loss-scale is adaptive state; a fresh scaler will overshoot and NaN on resume. |

### 2.3 The stateful sampler

```python
# sampler.py
import torch
from torch.utils.data import Sampler

class StatefulDistributedSampler(Sampler):
    """
    Minimal stateful sampler. On resume, it re-emits the next unseen index.

    Option-1 "store position" variant: survives world-size changes because
    (epoch, seed) fully determines the global shuffle; position is advanced
    forward-only across a reshape.
    """

    def __init__(self, dataset_size, world_size, rank, seed=0):
        self.dataset_size = dataset_size
        self.world_size = world_size
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.position = 0   # absolute index into the per-epoch global order

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.dataset_size, generator=g).tolist()
        # Deal to rank with a stride; survives world-size changes because
        # `order` is identical across ranks for the same (seed, epoch).
        while self.position < self.dataset_size:
            idx = self.position
            self.position += 1
            if idx % self.world_size == self.rank:
                yield order[idx]
        # End of epoch.
        self.epoch += 1
        self.position = 0

    def state_dict(self):
        return {"epoch": self.epoch, "position": self.position, "seed": self.seed}

    def load_state_dict(self, sd):
        self.epoch = int(sd["epoch"])
        self.position = int(sd["position"])
        self.seed = int(sd["seed"])
```

Note: `world_size` and `rank` are *not* in `state_dict` — they are re-read
from the `torch.distributed` process group on resume so that an `N → M`
reshape picks up the new topology automatically.

### 2.4 The save / load path

```python
# trainer.py (save + load excerpts)
import os, time, uuid
import torch.distributed.checkpoint as dcp

CKPT_DIR = os.environ["CKPT_DIR"]       # e.g. /mnt/lustre/runs/run-123

def _latest_step_dir(base):
    if not os.path.isdir(base):
        return None
    steps = []
    for name in os.listdir(base):
        if name.startswith("step-") and not name.endswith(".tmp"):
            try:
                steps.append((int(name.removeprefix("step-")), name))
            except ValueError:
                pass
    return os.path.join(base, max(steps)[1]) if steps else None

def maybe_resume(app_state):
    latest = _latest_step_dir(CKPT_DIR)
    if latest is None:
        return  # cold start
    # DCP load replaces the in-memory app_state in-place via Stateful protocol.
    dcp.load({"app": app_state}, checkpoint_id=latest)
    if torch.distributed.get_rank() == 0:
        print(f"[resume] loaded from {latest} at step {app_state.step}")

_pending_future = None

def save_checkpoint(app_state, mode: str):
    """
    mode = "none" | "sync" | "async".
    Atomic rename pattern: write into step-<N>.tmp/, rename on success.
    """
    global _pending_future
    if mode == "none":
        return
    step = app_state.step
    tmp = os.path.join(CKPT_DIR, f"step-{step}.tmp")
    final = os.path.join(CKPT_DIR, f"step-{step}")

    # Await any previous async save BEFORE starting the next one.
    # DCP does not serialize these for you; two in flight corrupts both.
    if _pending_future is not None:
        _pending_future.result()
        _pending_future = None

    if mode == "sync":
        dcp.save({"app": app_state}, checkpoint_id=tmp)
        _atomic_rename(tmp, final)
    elif mode == "async":
        fut = dcp.async_save({"app": app_state}, checkpoint_id=tmp)

        # Register a completion callback that does the rename on the
        # storage-writer thread after the planner/writer is done.
        def _on_done(f):
            try:
                f.result()
                _atomic_rename(tmp, final)
            except Exception as e:
                # Do not swallow silently — the next iteration will inherit
                # a half-written step-N.tmp directory if we do.
                if torch.distributed.get_rank() == 0:
                    print(f"[save] async save failed: {e}")
                raise
        fut.add_done_callback(_on_done) if hasattr(fut, "add_done_callback") else None
        _pending_future = fut
    else:
        raise ValueError(f"unknown save mode: {mode}")

def _atomic_rename(tmp, final):
    # Only rank 0 performs the rename; others barrier.
    if torch.distributed.get_rank() == 0:
        os.rename(tmp, final)
    torch.distributed.barrier()
```

Two subtleties worth calling out:

- **Await the prior async future before starting the next.** Two concurrent
  DCP writes corrupt both because the staging buffer is shared.[^dcp-async]
- **Atomic rename.** On a crash mid-save, the loader looks for `step-<N>/`
  (no `.tmp` suffix). The half-written `step-<N>.tmp/` directory is left for
  a janitor to clean up, but it never confuses the resume path.

### 2.5 The reshape driver

```bash
# reshape_test.sh
#!/usr/bin/env bash
set -euo pipefail

CKPT_DIR="${CKPT_DIR:-$PWD/ckpts/reshape}"
TRACE_DIR="${TRACE_DIR:-$PWD/traces}"
N="${N:-4}"
M="${M:-2}"
S1="${S1:-200}"
S2="${S2:-200}"
SAVE_EVERY="${SAVE_EVERY:-50}"

rm -rf "$CKPT_DIR" "$TRACE_DIR"
mkdir -p "$CKPT_DIR" "$TRACE_DIR"

echo "=== Phase 1: train at world size N=$N for $S1 steps ==="
torchrun --nproc_per_node="$N" trainer.py \
    --ckpt-dir "$CKPT_DIR" \
    --save-mode async --save-every "$SAVE_EVERY" \
    --max-steps "$S1" \
    --trace "$TRACE_DIR/trace-N.jsonl"

echo "=== Phase 2: resume at world size M=$M for $S2 more steps ==="
torchrun --nproc_per_node="$M" trainer.py \
    --ckpt-dir "$CKPT_DIR" \
    --save-mode async --save-every "$SAVE_EVERY" \
    --max-steps "$((S1 + S2))" \
    --trace "$TRACE_DIR/trace-M.jsonl"

echo "=== Control: fresh run at world size M=$M for S1+S2 steps ==="
rm -rf "$CKPT_DIR-ctrl"
mkdir -p "$CKPT_DIR-ctrl"
torchrun --nproc_per_node="$M" trainer.py \
    --ckpt-dir "$CKPT_DIR-ctrl" \
    --save-mode none \
    --max-steps "$((S1 + S2))" \
    --trace "$TRACE_DIR/trace-ctrl.jsonl"

python analyze.py --traces "$TRACE_DIR" --out "$TRACE_DIR/reshape.md"
```

### 2.6 The measurement harness

```bash
# bench.sh
#!/usr/bin/env bash
set -euo pipefail

CKPT_DIR="${CKPT_DIR:-$PWD/ckpts/bench}"
TRACE_DIR="${TRACE_DIR:-$PWD/traces/bench}"
N="${N:-4}"
STEPS="${STEPS:-500}"
EVERY="${EVERY:-100}"

run () {
    local mode="$1"
    rm -rf "$CKPT_DIR-$mode"
    mkdir -p "$CKPT_DIR-$mode"
    torchrun --nproc_per_node="$N" trainer.py \
        --ckpt-dir "$CKPT_DIR-$mode" \
        --save-mode "$mode" --save-every "$EVERY" \
        --max-steps "$STEPS" \
        --trace "$TRACE_DIR/bench-$mode.jsonl"
}

mkdir -p "$TRACE_DIR"
run none
run sync
run async

python analyze.py --mode bench --traces "$TRACE_DIR" --out "$TRACE_DIR/bench.md"
```

`analyze.py` is straightforward JSONL → pandas → markdown: it computes mean
and P99 step time on the `saving=False` subset and the `saving=True` subset
separately, and computes amortized per-save overhead as
`(total_wallclock - baseline_wallclock) / n_saves`.

### 2.7 `report.md` template

```markdown
# DCP async + reshape — measurement report

## Environment
- PyTorch version: <pin exact, e.g. 2.5.1>
- CUDA / NCCL: <pin>
- Storage tier: <Lustre / WEKA / FSx / local NVMe — pick one, cite mod-105 ch. 7>
- GPUs: <e.g. 4 × H100 80 GB, 1 node>
- Model: <params, layers, dtype>

## 1. State inventory
| Field | Purpose | Why checkpointed |
|---|---|---|
| model | sharded params | resume continuity |
| optim | Adam moments | preserve adaptive-LR state |
| scheduler | LR curve state | post-resume LR must not jump |
| sampler | (epoch, position, seed) | avoid batch replay |
| step | int | scheduler/logging alignment |
| rng_cpu / rng_cuda / rng_py / rng_np | per-rank RNGs | deterministic augmentation/dropout |
| scaler (AMP only) | dynamic loss scale | avoid first-step NaN on resume |

Omissions: <none, or defended here>.

## 2. Resume equivalence
- trace-N.jsonl → first N-rank run, steps 0–S1.
- trace-M.jsonl → resumed M-rank run, steps S1–S1+S2.
- Concatenation is visually smooth across step S1.
- Control (fresh M-rank run, 0 → S1+S2, different seed) has the same shape
  without the crash boundary. (Expected drift: FSDP collective
  non-determinism; exact bitwise match is not expected — see ch. 6.)

## 3. Save-cost measurement
| Mode | Mean step (non-saving) | Mean step (saving) | P99 overall | Amortized per-save overhead |
|---|---|---|---|---|
| none | <ms> | — | <ms> | — |
| sync | <ms> | <ms> | <ms> | <ms> |
| async | <ms> | <ms> | <ms> | <ms> |

- Is async materially cheaper than sync on the critical path? By <X ms>.
- Storage tier write bandwidth during the async save: <GB/s>. Cross-ref
  mod-105 ch. 7's write-bandwidth table.
- Recommended `--save-every`: computed from the failure-window formula —
  `save_interval ≈ sqrt(2 · T_save · T_mean_between_failures / cost_per_lost_step)`.
  With measured `T_save = <s>` and assumed MTBF `= <h>`, the optimum is
  `<N>` steps.

## 4. Failure modes hit
- <symptom> → <diagnosis> → <fix>  (at least 3)
```

The learner fills in the `< >` placeholders from their own JSONL traces.

## 3. Validation steps

A reviewer should be able to verify the solution by running:

1. **Smoke test on 2 GPUs.** `torchrun --nproc_per_node=2 trainer.py
   --save-mode async --save-every 10 --max-steps 50 --ckpt-dir /tmp/dcp-smoke`.
   The trainer prints `[save] step-20`, `[save] step-40`, `[save] step-50`
   and `/tmp/dcp-smoke/` contains `step-20/`, `step-40/`, `step-50/` with
   no leftover `.tmp` directories.

2. **Field round-trip test.** Run `trainer.py` for 20 steps, kill it, dump
   each `AppState` field to a file before kill. Resume; dump again after
   step 20 reload. Every field must match (use `torch.equal` for tensors,
   `==` for scalars, `tuple(np.random.get_state()) ==` for numpy RNG).

3. **Reshape end-to-end.** `bash reshape_test.sh` with `N=4`, `M=2`,
   `S1=S2=200`. Inspect `traces/trace-N.jsonl`, `trace-M.jsonl`,
   `trace-ctrl.jsonl`. The resumed trace's loss at step `S1+1` must be
   within `±σ` of the pre-crash loss at step `S1`, where `σ` is the
   last-50-step rolling stddev of the pre-crash trace. A discontinuity
   larger than `3σ` fails the exercise.

4. **Bench.** `bash bench.sh` with `N=4`, `STEPS=500`, `EVERY=100`.
   Output table must distinguish saving-step vs non-saving-step means
   (treating them together obscures the async win).

5. **Atomic-rename guarantee.** `kill -9` the trainer during a save.
   Inspect `CKPT_DIR`: there may be `step-<N>.tmp/` but no half-written
   `step-<N>/`. Resume must load the previous successful step, not the
   torn one.

6. **Concurrent save guard.** With `--save-every 1` for 30 steps, the
   trainer must not corrupt — the `_pending_future.result()` barrier
   serializes async saves. Confirm by checking the resume loads cleanly
   at step 30.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| State completeness | `AppState.state_dict` includes model, optim, scheduler, step, 4 RNGs, sampler, scaler (if AMP). Learner can explain each. | 2 |
| DCP APIs | Uses `dcp.save` / `dcp.async_save` / `dcp.load`, not `torch.save`. Uses `get_model_state_dict` / `set_model_state_dict`. | 2 |
| Stateful sampler | `state_dict`/`load_state_dict` round-trip (epoch, position). On resume, next batch is the correct one — verified by a smoke test. | 1 |
| Atomic rename | `step-<N>.tmp/` → `step-<N>/` pattern present; no half-written `step-<N>/` after SIGKILL during save. | 1 |
| Future serialization | Prior `async_save` future is awaited before the next save starts. | 1 |
| Reshape works | `N → M` reshape runs to completion; resumed trace is smooth across the boundary. | 2 |
| Measurement rigor | `none / sync / async` reported with mean (non-saving), mean (saving), P99, amortized per-save overhead. Saving vs non-saving steps are separated. | 2 |
| Save-interval formula | `--save-every` recommendation derived from an explicit failure-window formula with declared `T_save` and MTBF, not "felt right". | 1 |
| Honesty on omissions | Any hardware limitation (e.g., cannot do 4 → 8) is stated, not fabricated. | 1 |
| Failure-mode section | Three real, named, diagnosed issues from the drill. | 2 |

Pass ≥ 11/15. Distinction = 14–15/15. Auto-fail if any number in the
report is fabricated (e.g., bandwidth cited without a run or a reference).

## 5. Common mistakes

- **Rank-0 gathers everything.** The chapter-2 anti-pattern. A
  `rank==0: torch.save(model.state_dict())` call forces an all-gather of
  the full model to one rank; on a 400 B-param model this OOMs on H100.
  DCP writes each shard from its owning rank.[^dcp-ref]
- **Forgetting the sampler.** Resuming without the sampler state replays
  the first `step * batch_size` examples. The loss trace at resume dips
  (the model has seen these before) and then rises, producing a
  distinctive "dive-and-recover" shape across the boundary.
- **Two async saves in flight at once.** Without
  `_pending_future.result()` before the next `async_save`, DCP's staging
  buffer is reused mid-write; the second save overwrites the first.
  Symptom: random "unexpected eof" on resume.[^dcp-async]
- **Non-atomic rename.** Writing directly into `step-<N>/` and crashing
  leaves a partial directory that `_latest_step_dir()` happily picks on
  resume. DCP's load then fails deep in the storage planner with a
  confusing stack trace. Always write to `.tmp/` and rename.
- **Mismatched DCP version.** Checkpoints written by an older `dcp`
  planner may not load by a newer one if intermediate state-dict schemas
  changed. Pin the PyTorch version in the report and note the known
  compatibility window.[^dcp-ref]
- **Reporting only wall-clock.** Mixing saving-step wall-clock into the
  non-saving-step mean washes out the whole point of async save. Report
  the two subsets separately.
- **Over-trusting `--save-every 1`.** A save every step turns the async
  future serializer into a bottleneck and the async mode starts to look
  like sync. The exercise's `every=100` default is already in a regime
  where async wins; the learner should defend their chosen interval, not
  copy it.

## 6. References

- PyTorch, `torch.distributed.checkpoint` API reference.[^dcp-ref]
- PyTorch recipe, *Getting Started with Distributed Checkpoint (DCP)*.[^dcp-recipe]
- PyTorch, `torch.distributed.checkpoint.stateful` — the Stateful protocol.[^dcp-stateful]
- PyTorch, `torch.distributed.checkpoint.async_save` reference.[^dcp-async]
- PyTorch, `torch.distributed.fsdp.fully_shard` API reference.[^fsdp2-ref]
- Course `training-pipeline-engineer-learning` chapters 2, 3, 4 of
  mod-106 (local context — anti-pattern, DCP walkthrough, re-entrant
  resume contract).

[^dcp-ref]: PyTorch, `torch.distributed.checkpoint` — https://pytorch.org/docs/stable/distributed.checkpoint.html
[^dcp-recipe]: PyTorch, "Getting Started with Distributed Checkpoint (DCP)" — https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html
[^dcp-stateful]: PyTorch, `torch.distributed.checkpoint.stateful.Stateful` — https://pytorch.org/docs/stable/distributed.checkpoint.html
[^dcp-async]: PyTorch, `torch.distributed.checkpoint.async_save` — https://pytorch.org/docs/stable/distributed.checkpoint.html
[^fsdp2-ref]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
