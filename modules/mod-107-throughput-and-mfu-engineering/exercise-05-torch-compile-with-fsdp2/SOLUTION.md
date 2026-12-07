# exercise-05 — `torch.compile` with FSDP2 — Integration, Recompiles, and Cache — Solution

## 1. Solution overview

This is an **integration + diagnosis** exercise. The deliverable is:

1. A trainer that composes `torch.compile` with FSDP2 (`fully_shard`),
   demonstrating the two supported compilation granularities: compile
   the whole model vs compile each transformer block.
2. A recompile-trap test suite — inputs that silently cause Dynamo to
   re-trace the graph, and the fixes.
3. A `compile_report.md` that pins warmup time, first-step time, steady
   state step time, number of graph breaks, and number of recompiles
   from the TORCH_LOGS output, plus the configuration of the compile
   cache (`TORCHINDUCTOR_FX_GRAPH_CACHE`, `TORCHINDUCTOR_CACHE_DIR`)
   that survives process restarts.

APIs and diagnostic flags come from the PyTorch 2.x `torch.compile`
reference,[^compile] the `TORCH_LOGS` troubleshooting guide,[^torchlogs]
the `torch._dynamo` config and recompile-reasons page,[^dynamo-recompile]
the FSDP2 `fully_shard` API,[^fsdp2] and the Inductor caching
documentation.[^inductor-cache] No speed-up number is invented — the
report presents a template whose numeric cells the learner fills in.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-05-torch-compile-with-fsdp2/
├── compile_trainer/
│   ├── __init__.py
│   ├── model.py          # minimal FSDP2-sharded transformer
│   ├── compile_modes.py  # whole-model vs per-block
│   └── diag.py           # recompile counter + graph-break counter
├── traps/
│   ├── variable_shape.py
│   ├── python_control_flow.py
│   ├── dynamic_hparams.py
│   └── unsupported_op.py
├── bench/
│   ├── warmup.sh
│   ├── steady.sh
│   └── cache_resume.sh
├── compile_report.md
└── README.md
```

### 2.2 The two compile granularities

PyTorch 2.x supports compiling the whole model (`compile(model)`), or
each submodule separately (`for blk in model.blocks: compile(blk)`).
With FSDP2, the per-block pattern is usually preferred because the
Dynamo cache keys are smaller, first-compile time is lower, and a
single recompile trap only invalidates one block, not the whole
model.[^compile][^dynamo-recompile]

```python
# compile_trainer/compile_modes.py
from enum import Enum

import torch
import torch.nn as nn


class CompileMode(str, Enum):
    NONE = "none"
    WHOLE = "whole"
    PER_BLOCK = "per-block"


def apply_compile(model: nn.Module, mode: CompileMode,
                  compile_opts: dict | None = None) -> nn.Module:
    opts = compile_opts or {"mode": "default", "fullgraph": False}
    if mode is CompileMode.NONE:
        return model
    if mode is CompileMode.WHOLE:
        return torch.compile(model, **opts)
    if mode is CompileMode.PER_BLOCK:
        for i, blk in enumerate(model.blocks):
            model.blocks[i] = torch.compile(blk, **opts)
        return model
    raise ValueError(mode)
```

Composition order with FSDP2 matters.[^compile][^fsdp2]

```python
# compile_trainer/model.py (excerpt)
import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from .compile_modes import CompileMode, apply_compile


class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        y, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + y
        return x + self.ff(self.ln2(x))


class Model(nn.Module):
    def __init__(self, d=1024, n_heads=16, L=8):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(L)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def build(mode: CompileMode) -> nn.Module:
    model = Model().cuda()

    # Order: FSDP wraps first (so Dynamo sees sharded parameters),
    # then compile. The reverse order ("compile first, then FSDP")
    # confuses Dynamo about parameter identity and triggers extra
    # recompiles.[^compile][^fsdp2]
    for blk in model.blocks:
        fully_shard(blk, mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    fully_shard(model, mp_policy=MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32))

    return apply_compile(model, mode)
```

### 2.3 The four recompile traps

Dynamo caches compiled graphs keyed by **tensor shape, dtype, device,
and a hash of guards**.[^dynamo-recompile] A guard failure triggers a
re-trace; ten consecutive failures in a cache slot evict it. The four
traps below are the ones learners hit in practice.

#### Trap 1 — variable-shape inputs

```python
# traps/variable_shape.py
"""Recompile trap: dataloader emits variable sequence length.

Default `torch.compile` shape handling assumes a specialized shape;
each new shape triggers a retrace. For packed training (ex-4), the
packed sample is fixed-length — the problem is different: bucketed
loaders with 3-5 length buckets will retrace up to 3-5 times, then
settle. The *per-token-length* loader (every batch has a different
shape) recompiles indefinitely.
"""

# Diagnosis
#   TORCH_LOGS="recompiles" python trap.py
#   ... "Recompile due to: tensor 'x' size [2, 1234, 1024] != [2, 1235, 1024]"

# Fix 1 — mark the dynamic axis as dynamic:
#   torch.compile(model, dynamic=True)       # all-shapes-dynamic (slower graphs)
#
# Fix 2 — mark only the known-dynamic axes (recommended):
#   torch._dynamo.mark_dynamic(x, 1)         # S is dynamic, B and H fixed
#   torch._dynamo.mark_dynamic(y, 1)         # y (labels) tracks x's S
#
# Fix 3 — bucket the loader to a small, closed set of shapes and
# accept the N first-compile warmups. This is what production trainers
# usually do; mark_dynamic produces graphs with more guards and
# occasionally slower kernels.
```

#### Trap 2 — Python control flow on tensor values

```python
# traps/python_control_flow.py
"""Recompile trap: Python `if x > 0:` on a tensor condition.

Dynamo treats the branch as a graph break; the model runs partially
compiled and partially eager on each side of the break. Each distinct
branch outcome is a separate cache slot, so a data-dependent branch
can force recompiles every batch.
"""

# Diagnosis
#   TORCH_LOGS="graph_breaks" python trap.py
#   ... "Attempt to trace through data-dependent control flow"

# Fix — use torch.where or (on supported cases) torch.cond:
#   y = torch.where(x > 0, x, torch.zeros_like(x))   # one graph, no break
#
# For state-of-the-art, torch.cond (`torch._higher_order_ops.cond`) can
# capture both branches into one compiled graph, but its practical
# coverage is narrower than torch.where. Default to torch.where.[^compile]
```

#### Trap 3 — dynamic hyperparameters (dropout_p, lr) read from a tensor

```python
# traps/dynamic_hparams.py
"""Recompile trap: scheduler updates a Python float, and that float
flows into a torch call as a kwarg.

`F.dropout(x, p=0.1)`  — p is a Python float — Dynamo specializes.
`F.dropout(x, p=state["dropout_p"])` where state["dropout_p"] changes
every warmup step — Dynamo retraces on each new value.
"""

# Diagnosis
#   TORCH_LOGS="recompiles" python trap.py
#   ... "Recompile due to: `L['p']` was 0.1, is now 0.11"

# Fix — move the schedule outside the compiled region, or pass the
# value as a tensor so Dynamo treats it as data not a constant:
#   p = torch.tensor(state["dropout_p"], device=x.device)
#   y = torch.nn.functional.dropout(x, p=p.item())  # STILL recompiles
# Correct fix: convert to tensor inputs the op supports, or hoist the
# schedule out of the compiled region (apply dropout eagerly).
```

#### Trap 4 — unsupported op forces a graph break

```python
# traps/unsupported_op.py
"""Recompile trap: a custom CUDA kernel or Python callback forces a
graph break.

Dynamo cannot see inside a custom C++/CUDA op unless it is registered
as a torch operator. Each graph break halves compile-time wins and can
introduce spurious recompiles on the compiled sub-graphs around it.
"""

# Diagnosis
#   TORCH_LOGS="graph_breaks" python trap.py
#   ... "graph break in <user_defined_fn>, reason: ..."

# Fix — register the custom op with torch.library.custom_op[^compile]:
#   @torch.library.custom_op("mymod::my_kernel", mutates_args=())
#   def my_kernel(x: torch.Tensor) -> torch.Tensor:
#       return _cuda_kernel.call(x)
# Once registered, Dynamo treats the call as an opaque but allowed node.
```

### 2.4 Diagnostics: recompile and graph-break counters

```python
# compile_trainer/diag.py
import os
from contextlib import contextmanager

import torch


@contextmanager
def compile_diag():
    """Enable the counters that make recompiles visible.

    TORCH_LOGS supports the categories: "recompiles", "graph_breaks",
    "dynamo", "guards", "inductor", ...[^torchlogs]. "recompiles" and
    "graph_breaks" are the two the trainer needs to react to in CI.
    """
    old = os.environ.get("TORCH_LOGS", "")
    os.environ["TORCH_LOGS"] = ",".join(filter(None, [old, "recompiles", "graph_breaks"]))
    # Also force the counters in torch._dynamo to be collected.
    torch._dynamo.reset()
    counters_before = dict(torch._dynamo.utils.counters["stats"])
    try:
        yield
    finally:
        counters_after = dict(torch._dynamo.utils.counters["stats"])
        n_recompiles = counters_after.get("unique_graphs", 0) \
                       - counters_before.get("unique_graphs", 0)
        n_graph_breaks = counters_after.get("graph_break", 0) \
                         - counters_before.get("graph_break", 0)
        print(f"[compile-diag] recompiles={n_recompiles} graph_breaks={n_graph_breaks}")
        if old:
            os.environ["TORCH_LOGS"] = old
        else:
            del os.environ["TORCH_LOGS"]
```

### 2.5 Compile cache that survives restart

Without a persistent cache, every process restart pays the full
compile cost. The Inductor FX graph cache and the Triton kernel cache
each have an on-disk location:[^inductor-cache]

```bash
# Set once, early in the trainer / job script.
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR=/mnt/shared/inductor-cache/$USER
export TRITON_CACHE_DIR=/mnt/shared/triton-cache/$USER
```

Rules learned by trial[^inductor-cache]:

- Put the cache on a shared filesystem if every worker should share
  compiled artifacts; local NVMe if not.
- Tie the cache path to the PyTorch version. A PyTorch upgrade
  invalidates the cache silently (compiled artifacts remain, but hash
  misses on every call). Keep one directory per PyTorch version.
- Do not share a cache between different accelerators. Compiled Triton
  code for SM80 is not valid for SM90.

### 2.6 `compile_report.md` template

```markdown
# torch.compile + FSDP2 report — <run id>

## 1. Environment
- Hardware: <e.g. 8 × H100 SXM5 80GB>
- PyTorch: <pin>  Triton: <pin>  CUDA: <pin>
- Model: <params, layers, hidden>
- FSDP2 policy: `fully_shard` per-block + root; mp: bf16 params, fp32 reduce[^fsdp2]

## 2. Compile granularity comparison
| mode | first-step ms | step-10 ms | steady-state ms | warmup wall-clock | recompiles | graph breaks |
|---|---|---|---|---|---|---|
| none | ... | ... | ... | ... | 0 | 0 |
| whole | ... | ... | ... | ... | ... | ... |
| per-block | ... | ... | ... | ... | ... | ... |

Per-block is expected to show **lower first-step** (fewer guards per
graph) and **lower warmup** than whole-model compile, at a steady-state
within noise.[^compile][^dynamo-recompile]

## 3. Trap diagnostics (run the four `traps/*.py` scripts)
| Trap | TORCH_LOGS category | Symptom | Fix applied |
|---|---|---|---|
| variable-shape | `recompiles` | retrace per unique (B, S) | `mark_dynamic(x, 1)` or bucket loader |
| control-flow | `graph_breaks` | partial compile per branch | `torch.where` |
| dynamic hparam | `recompiles` | retrace on p float change | hoist schedule outside compile |
| unsupported op | `graph_breaks` | opaque call to user fn | register as `torch.library.custom_op` |

## 4. Persistent cache
- `TORCHINDUCTOR_FX_GRAPH_CACHE=1`  → first-step on restart: <X ms>
- `TORCHINDUCTOR_FX_GRAPH_CACHE=0`  → first-step on restart: <Y ms>
- Cache dir: <path>  Size after 500 steps: <MB>
- Cache invalidation policy documented: <PyTorch version in cache path; one dir per accelerator>

## 5. Known-good configuration
```
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR=/path/pt<version>/<arch>/inductor
export TRITON_CACHE_DIR=/path/pt<version>/<arch>/triton
# compile in per-block mode
model = build(CompileMode.PER_BLOCK)
```
```

## 3. Validation steps

1. **FSDP2 before compile.** Trainer prints the module tree and each
   `Block` is a `FSDPModule` before `torch.compile` is called. If the
   order is reversed, Dynamo re-traces on the first FSDP all-gather.[^fsdp2]
2. **Per-block warmup is shorter than whole-model.** `bench/warmup.sh`
   runs both modes with the same seed; per-block warmup wall-clock is
   smaller. If it is not, the model is too small and the cache-slot
   overhead dominates — report it rather than hide it.[^compile]
3. **Steady state within noise.** At step 50+, per-block and whole-model
   step time are within 5% of each other; the difference is in warmup,
   not steady-state.
4. **Recompile counter at zero in steady state.** With `TORCH_LOGS="recompiles"`,
   after step 20 no new recompile lines should appear. If they do,
   one of the four traps is active.[^torchlogs][^dynamo-recompile]
5. **Graph-break counter stable in steady state.** Same — no new graph
   break messages after warmup.
6. **Cache resume shortens first step on restart.** `bench/cache_resume.sh`
   runs the trainer twice. With cache enabled, run-2 first-step is a
   fraction of run-1 first-step. With cache disabled, they match.[^inductor-cache]
7. **Traps reproduce and fix cleanly.** Each `traps/*.py` first
   prints at least 3 recompiles (or graph breaks) in its "bad" branch,
   then 0 in its "fixed" branch within the same script invocation.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| FSDP2 then compile | Order documented; reverse order's cost demonstrated or cited[^fsdp2][^compile] | 1 |
| Granularity comparison | None / whole / per-block table filled from a real run | 2 |
| Trap 1 (shape) | Variable-shape recompile reproduced; `mark_dynamic` or bucketing fix measured[^dynamo-recompile] | 1 |
| Trap 2 (control flow) | Python branch-on-tensor reproduced; `torch.where` fix measured | 1 |
| Trap 3 (hparam) | Dynamic kwarg recompile reproduced; schedule hoisted outside compile | 1 |
| Trap 4 (unsupported op) | Custom op reproduced; `torch.library.custom_op` registration measured[^compile] | 1 |
| TORCH_LOGS usage | `recompiles` and `graph_breaks` categories cited and present in trainer output[^torchlogs] | 1 |
| Counter diagnostics | `torch._dynamo.utils.counters` used, not visual inspection | 1 |
| Persistent cache | `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, cache dir pinned per PyTorch version and arch[^inductor-cache] | 2 |
| Cache resume | Measured first-step delta between cache-hit and cache-miss runs | 1 |
| Versions pinned | PyTorch, Triton, CUDA pins at top of report | 1 |
| No invented numbers | Every cell in §2/§3/§4 of the report cites a run artifact | 2 |

Pass ≥ 11/15. Auto-fail if the report claims "N× speedup" without a
recompile-free baseline comparison, or if the persistent cache config
is only "set the env var" without pinning the invalidation strategy.

## 5. Common mistakes

- **Compiling before FSDP-wrapping.** Dynamo traces the eager module,
  then FSDP wraps the parameters out from under the compiled graph.
  The resulting guards fail on the first step and the graph is
  retraced. Always `fully_shard` first, `torch.compile` second.[^fsdp2][^compile]
- **`fullgraph=True` on a whole transformer.** `fullgraph=True` turns
  any graph break into an error. For a production trainer this fails
  on the first custom op, optimizer step, or tensor-condition branch.
  Use the default `fullgraph=False` and treat graph breaks as warnings
  to triage.[^compile]
- **Ignoring warmup in the headline speedup.** "2× faster" based on
  the first 10 steps includes compile time. Report warmup and
  steady-state separately; the ex-6 trainer bench does this correctly.
- **`torch.compile(model)` under autograd Function recursion.** A
  custom `torch.autograd.Function` inside the model causes Dynamo to
  graph-break at the backward boundary unconditionally. Prefer a
  torch-native composite op whenever possible; when a custom Function
  is required, register it so Dynamo sees it as opaque.[^compile]
- **Shared cache across PyTorch versions.** The on-disk cache doesn't
  invalidate when PyTorch is upgraded. Symptom: every run after the
  upgrade pays the full warmup, with no error message. Fix: include
  the PyTorch version in `TORCHINDUCTOR_CACHE_DIR`.[^inductor-cache]
- **Shared cache across GPU architectures.** Triton compiles per-arch.
  A cache written on SM80 (A100) is not valid for SM90 (H100). Include
  the arch in the cache dir.[^inductor-cache]
- **Mistaking a slow first step for a broken compile.** The first
  compiled step runs the full Dynamo trace + Inductor lowering + Triton
  codegen. Seconds-to-minutes is expected. The signal of a real
  problem is recompiles **after** warmup, not a slow first step.[^compile]
- **"dynamic=True" by default.** Marking everything dynamic produces
  graphs with many guards that run noticeably slower than
  shape-specialized graphs. Prefer `mark_dynamic` on the specific
  axes that actually vary.[^dynamo-recompile]

## 6. References

- PyTorch `torch.compile` reference — compile modes, options, custom op
  registration.[^compile]
- PyTorch `TORCH_LOGS` troubleshooting guide — categories including
  `recompiles` and `graph_breaks`.[^torchlogs]
- PyTorch `torch._dynamo` recompilations and troubleshooting
  documentation.[^dynamo-recompile]
- PyTorch FSDP2 `fully_shard` reference.[^fsdp2]
- PyTorch Inductor and Triton cache documentation — environment variables
  and invalidation.[^inductor-cache]

[^compile]: PyTorch, `torch.compile` — https://pytorch.org/docs/stable/generated/torch.compile.html
[^torchlogs]: PyTorch, `TORCH_LOGS` troubleshooting — https://pytorch.org/docs/stable/logging.html
[^dynamo-recompile]: PyTorch, `torch._dynamo` — "Troubleshooting Recompilations" — https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html
[^fsdp2]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
[^inductor-cache]: PyTorch, Inductor caching — https://pytorch.org/docs/stable/torch.compiler_inductor.html
