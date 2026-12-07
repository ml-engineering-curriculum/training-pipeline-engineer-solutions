# exercise-06 — Communication–Compute Overlap Measurement — Solution

## 1. Solution overview

This is a **measurement + attribution** exercise. The deliverable is:

1. A trainer that runs the same model under two configurations — the
   `fully_shard` default, and the default with `reshard_after_forward=False`
   on the last block — so the overlap behavior changes.[^fsdp2]
2. An NSYS and PyTorch Profiler collection harness that yields per-step
   timelines separating compute kernels (matmuls, pointwise ops) from
   NCCL kernels (all-gather, reduce-scatter, all-reduce).[^prof][^nsys]
3. An `overlap_report.md` that reports, per step:
   - total NCCL time on the critical path (unmasked by compute),
   - total NCCL time overlapped with compute,
   - the overlap ratio = `overlapped_nccl / total_nccl`,
   - the resulting gap-to-peak attribution (feeds back into the ex-1
     gap-report `comm_overhead` bucket).
4. A short rubric for distinguishing "comm is the bottleneck" from
   "compute is the bottleneck but comm happens to dwell on the same
   stream".

APIs and conventions come from the PyTorch FSDP2 `fully_shard`
documentation,[^fsdp2] the PyTorch Profiler (Kineto) docs,[^prof] the
NVIDIA Nsight Systems user guide,[^nsys] and the NCCL communicator /
stream semantics documentation.[^nccl-streams][^nccl-perf] No overlap
number is invented — the report is a template whose numeric cells
come from the learner's own traces.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-06-comm-compute-overlap-measurement/
├── overlap/
│   ├── __init__.py
│   ├── trainer.py        # FSDP2 trainer with overlap-knob flags
│   ├── kineto.py         # per-step JSONL + overlap attribution
│   └── nsys.py           # nsys driver + post-process to per-step
├── bench/
│   ├── profile_kineto.sh
│   ├── profile_nsys.sh
│   └── overlap_sweep.sh
├── overlap_report.md
└── README.md
```

### 2.2 Why overlap matters — FSDP2 semantics

With `fully_shard` the parameter shards are gathered just before the
forward of each block and freed after. In the backward, grads are
reduce-scattered after each block.[^fsdp2] If the all-gather runs on a
separate CUDA stream from the compute, and the compute stream has
useful work to do while the all-gather is in flight, the comm cost is
hidden. If the compute stream is empty (because the next block needs
the gathered params), the all-gather appears directly on the critical
path.

FSDP2 exposes knobs that change overlap:[^fsdp2]

- `reshard_after_forward=True` (default) — free params after forward,
  must re-gather in backward (more comm, more overlap opportunity).
- `reshard_after_forward=False` on selected modules — keep params,
  trade memory for less comm. Useful on the final block whose output
  has no "next" compute to hide behind.
- `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` —
  the reduce-scatter runs in fp32 for numerical reasons, which makes
  it ~2× longer in bytes.[^fsdp2]

### 2.3 Collection — PyTorch Profiler

The Profiler (Kineto) records each kernel with its stream and category.
NCCL kernels appear as `ncclKernel_*` / `nccl*` in the operator trace;
their stream is the NCCL communicator's stream, distinct from the
compute stream.[^prof][^nccl-streams]

```python
# overlap/kineto.py
import json
import pathlib
from collections import defaultdict

import torch
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler


def profile_steps(model, data_iter, *, out_dir: str, steps: int = 20,
                  warmup: int = 5, active: int = 10):
    """Run `steps` steps under the profiler; write Chrome trace to `out_dir`."""
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    sched = schedule(skip_first=warmup, wait=1, warmup=1, active=active, repeat=1)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=sched,
        on_trace_ready=tensorboard_trace_handler(out_dir),
        record_shapes=False,
        with_stack=False,
    ) as prof:
        for i in range(steps):
            batch = next(data_iter)
            out = model(batch)
            loss = out.square().mean()
            loss.backward()
            prof.step()


def compute_overlap_from_kineto(trace_path: str) -> dict:
    """Parse a Chrome-format trace and compute per-step overlap stats.

    The Chrome trace JSON has one `ph: X` event per kernel with
    (ts, dur, name, tid). NCCL kernels have names starting with
    `ncclKernel_` / `nccl` / `AllGather` / `ReduceScatter`[^nccl-streams].
    Compute kernels are tagged as `matmul`, `gemm`, `conv`, pointwise, etc.
    The attribution splits each step into:

      compute_total  = sum of compute kernel durations
      nccl_total     = sum of NCCL kernel durations
      overlapped     = sum of (compute dur ∩ nccl dur) across all pairs
      critical_nccl  = nccl_total - overlapped
    """
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]

    kernels = [e for e in events if e.get("ph") == "X" and "dur" in e]

    def is_nccl(name):
        return name.startswith(("ncclKernel_", "nccl", "AllGather",
                                "ReduceScatter", "AllReduce"))

    nccl = [(e["ts"], e["ts"] + e["dur"]) for e in kernels if is_nccl(e["name"])]
    compute = [(e["ts"], e["ts"] + e["dur"]) for e in kernels
               if not is_nccl(e["name"]) and e["dur"] > 10]  # us

    overlapped = _interval_overlap(nccl, compute)
    nccl_total = sum(b - a for a, b in nccl)
    compute_total = sum(b - a for a, b in compute)
    return {
        "compute_total_us": compute_total,
        "nccl_total_us": nccl_total,
        "overlapped_us": overlapped,
        "critical_nccl_us": nccl_total - overlapped,
        "overlap_ratio": overlapped / nccl_total if nccl_total else 0.0,
    }


def _interval_overlap(a, b) -> int:
    """Return total overlap duration between two interval lists (microseconds).

    Standard sweep-line: project all endpoints to a sorted list; at
    every point maintain how many `a` and `b` intervals are open; sum
    `min(open_a, 1) * min(open_b, 1) * delta_t` across segments.
    """
    events = []
    for s, e in a:
        events.append((s, "a_in"))
        events.append((e, "a_out"))
    for s, e in b:
        events.append((s, "b_in"))
        events.append((e, "b_out"))
    events.sort()
    open_a = open_b = 0
    total = 0
    last = events[0][0]
    for t, kind in events:
        if open_a > 0 and open_b > 0:
            total += t - last
        last = t
        if kind == "a_in":   open_a += 1
        elif kind == "a_out": open_a -= 1
        elif kind == "b_in":  open_b += 1
        else:                 open_b -= 1
    return total
```

### 2.4 Collection — Nsight Systems

Nsight Systems gives finer kernel timing and clearer per-stream lanes
than Kineto, at the cost of a heavier harness. For an N-rank trainer:[^nsys]

```bash
# bench/profile_nsys.sh
#!/usr/bin/env bash
set -euo pipefail

N="${N:-4}"
OUT="${OUT:-nsys-report}"

mkdir -p "$OUT"

# Rank 0 profiles; other ranks run unprofiled to keep overhead off
# the critical path.
torchrun --nproc_per_node="$N" \
    --role profiler \
    bash -c '
        if [ "$RANK" = "0" ]; then
            nsys profile -o "'"$OUT"'/rank0" --sample=none --trace=cuda,nvtx,osrt \
                -t cuda,nvtx \
                python -m overlap.trainer --nvtx-ranges
        else
            python -m overlap.trainer
        fi
    '

# Post-process: emit per-step compute vs nccl totals from the nsys SQLite.
nsys stats --report cuda_gpu_kern_sum --format json "$OUT/rank0.nsys-rep" \
    > "$OUT/kern_sum.json"
python -m overlap.nsys --in "$OUT/kern_sum.json" --out "$OUT/per_step.jsonl"
```

Trainer-side NVTX ranges make the per-step boundaries easy to find:

```python
# overlap/trainer.py (excerpt)
import torch.cuda.nvtx as nvtx


def step(model, batch, optim):
    with nvtx.range("step"):
        with nvtx.range("forward"):
            out = model(batch)
            loss = out.square().mean()
        with nvtx.range("backward"):
            loss.backward()
        with nvtx.range("optim"):
            optim.step()
            optim.zero_grad(set_to_none=True)
```

### 2.5 Overlap-knob sweep

The exercise asks for two configs to compare — default FSDP2 vs a
tuned FSDP2 — plus a documented reason the tuning was predicted to
help before measuring.

```python
# overlap/trainer.py (excerpt)
import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy


def build(variant: str):
    model = _build_model()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    for i, blk in enumerate(model.blocks):
        kwargs = {"mp_policy": mp}
        if variant == "tuned":
            # Keep the final block's params resident — there is no
            # "next block" forward to hide its re-gather behind. The
            # memory cost is one block's params; the comm cost saved
            # is the all-gather on the critical path of backward.[^fsdp2]
            if i == len(model.blocks) - 1:
                kwargs["reshard_after_forward"] = False
        fully_shard(blk, **kwargs)
    fully_shard(model, mp_policy=mp)
    return model
```

### 2.6 `overlap_report.md` template

```markdown
# Comm–compute overlap report — <run id>

## 1. Environment
- Hardware: <e.g. 8 × H100 SXM5 80GB>  interconnect: <NVLink + NDR IB / RoCE>
- PyTorch: <pin>  NCCL: <pin>  CUDA: <pin>
- Model: <params>, <layers>, <hidden>
- FSDP2 policy: `fully_shard` per-block + root; mp: bf16 params, fp32 reduce[^fsdp2]

## 2. Per-step attribution (10 profiled steps, steady state)
### Default
| metric | mean | p99 |
|---|---|---|
| compute_total (ms) | ... | ... |
| nccl_total (ms) | ... | ... |
| overlapped (ms) | ... | ... |
| critical_nccl (ms) | ... | ... |
| overlap_ratio | ... | ... |
| step_time (ms) | ... | ... |
| TFLOPs/s/GPU | ... | ... |
| MFU (ex-1) | ... | ... |

### Tuned (reshard_after_forward=False on last block)
| metric | mean | p99 |
|---|---|---|
| compute_total (ms) | ... | ... |
| nccl_total (ms) | ... | ... |
| overlapped (ms) | ... | ... |
| critical_nccl (ms) | ... | ... |
| overlap_ratio | ... | ... |
| step_time (ms) | ... | ... |
| TFLOPs/s/GPU | ... | ... |
| MFU (ex-1) | ... | ... |

Prediction before the sweep: `reshard_after_forward=False` on the last
block reduces the critical_nccl of the first backward step by
roughly the duration of that block's all-gather, at the cost of one
block's param memory. The post-measurement delta validates the
prediction (or, when it does not, that mismatch is the finding).

## 3. Gap-to-peak attribution (feeds the ex-1 report)
- `comm_overhead` bucket for the ex-1 gap report:
  `critical_nccl / step_time = <X%>`
- Overlap-headroom remaining:
  `(nccl_total - critical_nccl) / nccl_total = <Y%>`
- If `overlap_ratio > 0.8` and `critical_nccl / step_time < 10%`, the
  run is **compute-bound** — further FSDP2 tuning will not help; look
  at ex-2/ex-3/ex-5 for compute-side levers.
- If `overlap_ratio < 0.5` **and** `nccl_total > 25%` of step time,
  the run is **comm-bound** — collective sizing, bucket size, or
  fabric-tier choices are the correct next lever (see mod-105 ch. 4).

## 4. Known failure modes seen
| Symptom | Diagnosis | Fix |
|---|---|---|
| NCCL spike in last backward step | last block's all-gather on critical path | `reshard_after_forward=False` on last block[^fsdp2] |
| nccl_total ~0 but step_time still high | compute-bound; no gap in overlap sense | look at ex-2/ex-5 |
| overlap_ratio = 1.0 reported | sweep-line bug or NCCL kernel misclassified | audit the regex in `is_nccl` |
```

## 3. Validation steps

1. **Profiler runs record NCCL kernels on their own stream.** In the
   Chrome trace, NCCL events appear in a different `tid` lane from
   compute events. If they share a lane, the compute stream and the
   NCCL stream have been coalesced (unlikely under FSDP2 defaults;
   investigate stream-pool overrides).[^nccl-streams][^prof]
2. **Overlap computation round-trip.** Hand-craft a synthetic pair of
   intervals (`compute=[(0,10)]`, `nccl=[(5,15)]`) and feed to
   `_interval_overlap`; expect `5`. Catches sweep-line bugs.
3. **Default FSDP2 gives nonzero overlap.** On any realistic model
   and 2+ GPUs, the default `fully_shard` configuration produces a
   nonzero `overlapped_us`. If the result is zero, the profiler window
   missed one of the kernels or the `is_nccl` regex missed its target
   kernel name — update it.[^nccl-streams]
4. **Tuned-vs-default comparison.** Across 10 steady-state steps,
   `tuned.critical_nccl < default.critical_nccl` in the mean, by more
   than the step-to-step jitter (e.g., 2× the stddev). If the delta
   is within jitter, report it as such; do not invent a win.
5. **Nsys cross-check.** For a single step, the NCCL-time fraction
   from the Kineto trace agrees with the same fraction from the nsys
   trace to within 10%. A larger gap usually means one of the two
   traces missed events in a profiling window; re-run the shorter one
   with a longer `active` window.
6. **No overlap > 1.0.** The computed overlap ratio is `overlapped /
   nccl_total ∈ [0, 1]`. A value > 1.0 is a bug in the attribution,
   not a real signal.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Two configs | Default and tuned FSDP2 with a documented hypothesis before the sweep[^fsdp2] | 1 |
| Profiler collection | PyTorch Profiler with `ProfilerActivity.{CPU,CUDA}`, schedule with warmup/active[^prof] | 1 |
| NSYS cross-check | `nsys profile` collection, NVTX step/forward/backward ranges, agreement with Kineto within 10%[^nsys] | 2 |
| NCCL stream separation | Report confirms NCCL kernels are on a separate stream from compute[^nccl-streams] | 1 |
| Overlap sweep-line | `_interval_overlap` correct; unit-tested on a synthetic pair | 2 |
| Attribution | `critical_nccl`, `overlap_ratio`, `step_time` fractions reported per config | 2 |
| Classification | Compute-bound vs comm-bound decision backed by the overlap_ratio + nccl/step thresholds | 1 |
| Feeds ex-1 | `comm_overhead` bucket value for the ex-1 gap report is derived here | 1 |
| No invented wins | Deltas smaller than jitter are reported as such, not spun[^nccl-perf] | 1 |
| Versions pinned | PyTorch, NCCL, CUDA pins at top of report | 1 |
| MP policy noted | bf16 param / fp32 reduce documented; reduce-scatter duration cost acknowledged[^fsdp2] | 1 |

Pass ≥ 10/14. Auto-fail if the report claims an overlap improvement
without a sweep-line computation, if the tuned vs default comparison
is within step-to-step jitter but claimed as a win, or if the
critical-path NCCL fraction is reported without separating compute
and NCCL kernels by stream.

## 5. Common mistakes

- **Treating NCCL time as always critical.** `nccl_total` counts every
  NCCL kernel. The portion overlapped with compute does not slow the
  step; only `critical_nccl` does. Headline "40% of step is comm" is
  misleading if 35 of those 40 pp are overlapped.[^nccl-streams]
- **Attributing by wall clock without profiler lanes.** Dividing total
  wall-clock across "what feels like comm" and "what feels like
  compute" produces vibes numbers. The attribution must come from a
  profiler trace with per-kernel stream info.[^prof][^nsys]
- **Shared NCCL-and-compute stream.** On some setups (custom stream
  pools, torch.distributed with `use_launch_stream`), NCCL kernels end
  up on the same stream as compute and overlap is forced to zero.
  Detect this in the trace before interpreting the number.[^nccl-streams]
- **Measuring one step.** Step-to-step jitter from NCCL algorithm
  selection (e.g., Ring vs Tree) can swing the NCCL time per step by
  10-20%. Always report over ≥ 10 steady-state steps.[^nccl-perf]
- **Misclassifying `cudaStreamSynchronize` as compute.** `cudaStreamSynchronize`
  shows up in the profiler as a CPU call; it has no GPU duration but
  may be blocking the trainer's forward progress. Attribution should
  not count it toward compute or NCCL — it is pure waiting.
- **Confusing reduce-scatter dtype with param dtype.** With
  `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, the
  reduce-scatter runs in fp32. The NCCL bytes are twice the parameter
  count × fp32 size. Comparing against a bf16-reduce config without
  noting this inflates the "FSDP2 is comm-heavy" headline.[^fsdp2]
- **Reading "overlap_ratio=1.0" as a win.** If the overlap ratio is
  1.0 with `nccl_total > 0`, every NCCL kernel is fully overlapped
  and comm is literally free on this run. That is almost never real.
  Audit the kernel-category regex and the sweep-line code; most often
  one of the NCCL kernels was misclassified and is now counted as
  compute.
- **Reporting the tuning win without a hypothesis.** "We flipped
  `reshard_after_forward=False` and got 3% faster" is a weak claim;
  "the final block's re-gather sits on the backward critical path
  because no 'next' compute hides it; disabling reshard on that one
  block should cut critical_nccl by the duration of that block's
  all-gather, costing one block's param memory" is the claim the
  measurement is designed to test.[^fsdp2]

## 6. References

- PyTorch FSDP2 `fully_shard` reference — overlap-relevant flags
  (`reshard_after_forward`, `MixedPrecisionPolicy`).[^fsdp2]
- PyTorch Profiler (Kineto) documentation — per-kernel timing and
  activity categories.[^prof]
- NVIDIA Nsight Systems user guide — multi-rank profiling and NVTX
  usage.[^nsys]
- NCCL documentation — stream semantics, collective kernels, and
  performance considerations.[^nccl-streams][^nccl-perf]

[^fsdp2]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
[^prof]: PyTorch Profiler documentation — https://pytorch.org/docs/stable/profiler.html
[^nsys]: NVIDIA Nsight Systems User Guide — https://docs.nvidia.com/nsight-systems/UserGuide/
[^nccl-streams]: NVIDIA NCCL, Communicators and Streams — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html
[^nccl-perf]: NVIDIA NCCL, Performance Notes — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/performance.html
