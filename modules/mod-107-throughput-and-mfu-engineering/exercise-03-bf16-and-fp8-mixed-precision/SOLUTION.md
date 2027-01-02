# exercise-03 — BF16 and FP8 Mixed-Precision Rollout — Solution

## 1. Solution overview

This is a **rollout plan + implementation** exercise. The deliverable is:

1. A trainer that supports three precision modes via one flag:
   `fp32` (baseline), `bf16` (autocast), and `fp8` (NVIDIA Transformer
   Engine `te.Linear` + `te.fp8_autocast`).
2. A rollout checklist (`rollout_plan.md`) that sequences the enabling
   steps, the per-step validation gates, and the rollback triggers.
3. A `precision_report.md` with side-by-side numbers:
   - loss curves at the first 500 steps (bf16 vs fp32 reference),
   - step time and MFU per dtype,
   - fp8 delayed-scaling / amax history configuration pinned.

The APIs, dtype constraints, and known-good patterns come from the
PyTorch `torch.amp` package docs,[^amp] the NVIDIA Transformer Engine
Python API (`te.Linear`, `te.fp8_autocast`, `DelayedScaling`),[^te-api]
and the NVIDIA FP8 training white paper (which defines the E4M3 /
E5M2 formats and the delayed-scaling recipe).[^fp8-wp][^fp8-hopper]
Numbers in the report are not invented — they are templates the
learner fills in from their own run.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-03-bf16-and-fp8-mixed-precision/
├── precision/
│   ├── __init__.py
│   ├── modes.py          # the mode switch
│   ├── wrap.py           # swap nn.Linear → te.Linear for fp8
│   └── guards.py         # NaN / loss-divergence / amax drift guards
├── trainer.py
├── bench/
│   ├── loss_curve.sh     # 500-step divergence check across modes
│   └── step_time.sh      # per-mode step-time bench
├── rollout_plan.md
├── precision_report.md
└── README.md
```

### 2.2 The three precision modes

```python
# precision/modes.py
from contextlib import contextmanager
from enum import Enum

import torch


class Precision(str, Enum):
    FP32 = "fp32"      # reference
    BF16 = "bf16"      # autocast, FP32 master weights, FP32 optimizer state
    FP8  = "fp8"       # Transformer Engine, FP8 TC matmul, FP32 master weights


@contextmanager
def autocast_for(mode: Precision):
    if mode is Precision.FP32:
        yield
    elif mode is Precision.BF16:
        # torch.autocast picks bf16 for the matmul set; allowlist is in docs.[^amp]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yield
    elif mode is Precision.FP8:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format
        # Delayed scaling is the stable recipe[^fp8-wp]. E4M3 for fwd, E5M2 for bwd[^fp8-hopper].
        recipe = DelayedScaling(
            fp8_format=Format.HYBRID,   # E4M3 forward, E5M2 backward
            amax_history_len=1024,       # track 1024 recent amaxes
            amax_compute_algo="max",     # the stable default[^te-api]
        )
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            yield
    else:
        raise ValueError(f"unknown precision: {mode}")
```

### 2.3 Why BF16 and not FP16

BF16 and FP16 share the same bit-width but very different dynamic
range. BF16 has an 8-bit exponent (same as FP32) and a 7-bit mantissa;
FP16 has a 5-bit exponent and a 10-bit mantissa.[^amp] Consequences:

| Property | BF16 | FP16 |
|---|---|---|
| Dynamic range | same as FP32 | much smaller |
| Needs loss scaling? | **No** | **Yes** |
| Overflow risk on gradient spikes | ~none | high |
| Precision on small weights | lower than FP16 | higher |

Rule of thumb[^amp]:
- On hardware with BF16 Tensor Cores (A100+, Hopper), use BF16: no
  loss-scaler state, no NaN-on-spike risk, strictly simpler trainer.
- FP16 is kept for backward compatibility; on hardware that supports
  BF16 there is no reason to introduce the GradScaler state machine.

The solution uses BF16 autocast. There is no GradScaler to maintain,
which eliminates the two most common FP16 trainer bugs (scaler state
not checkpointed; scaler overshooting on resume).

### 2.4 FP8 — the Transformer Engine wrapper

FP8 training on Hopper requires TC matmuls in FP8 while keeping master
weights and most non-matmul ops in FP32 or BF16. Rather than writing
the custom kernels, the solution uses NVIDIA Transformer Engine,
which ships the `te.Linear` module and the `te.fp8_autocast` context
manager with delayed scaling built in.[^te-api][^fp8-wp]

```python
# precision/wrap.py
import torch.nn as nn


def swap_linears_to_te(model: nn.Module) -> nn.Module:
    """Replace each nn.Linear with te.Linear in-place, preserving weights.

    Only Linear and LayerNorm go to the TE variants — attention stays
    SDPA/FlashAttention (ex-2), activation stays torch.nn.*. This mirrors
    the TE recommended integration pattern[^te-api]: convert the two
    modules that TE accelerates, leave everything else alone.
    """
    import transformer_engine.pytorch as te

    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            te_lin = te.Linear(
                child.in_features, child.out_features,
                bias=child.bias is not None,
                params_dtype=child.weight.dtype,
            )
            with torch.no_grad():
                te_lin.weight.copy_(child.weight)
                if child.bias is not None:
                    te_lin.bias.copy_(child.bias)
            setattr(model, name, te_lin)
        elif isinstance(child, nn.LayerNorm):
            te_ln = te.LayerNorm(
                child.normalized_shape[0], eps=child.eps,
                params_dtype=child.weight.dtype,
            )
            with torch.no_grad():
                te_ln.weight.copy_(child.weight)
                te_ln.bias.copy_(child.bias)
            setattr(model, name, te_ln)
        else:
            swap_linears_to_te(child)
    return model
```

Delayed scaling notes[^fp8-wp]:

- **E4M3** is used for forward activations (narrow range, high
  precision).
- **E5M2** is used for backward gradients (wider range, lower
  precision — tolerates gradient spikes).
- `amax_history_len=1024` means the scale for the next step is chosen
  from the max observed activation magnitude over the last 1024 steps.
- Delayed scaling avoids the per-step all-reduce of amax that would be
  required for current scaling — it is the regime that actually runs
  without hurting throughput.[^fp8-wp]

### 2.5 Guards — NaN, loss-divergence, amax drift

A precision rollout needs automatic rollback, not visual inspection.

```python
# precision/guards.py
import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class DivergenceGuard:
    """Rollback trigger: baseline-vs-candidate loss gap.

    `tol` is the per-step tolerated multiplicative gap. If the
    candidate loss consistently exceeds `(1 + tol)` times the baseline
    loss over `window_steps`, we trip.
    """
    window_steps: int = 50
    tol: float = 0.01                 # 1pp relative over the window
    _base: deque = field(default_factory=lambda: deque(maxlen=50))
    _cand: deque = field(default_factory=lambda: deque(maxlen=50))

    def observe(self, step: int, base_loss: float, cand_loss: float) -> None:
        self._base.append(base_loss)
        self._cand.append(cand_loss)

    def tripped(self) -> bool:
        if len(self._base) < self.window_steps:
            return False
        b = sum(self._base) / len(self._base)
        c = sum(self._cand) / len(self._cand)
        return (c - b) / max(b, 1e-6) > self.tol


@dataclass
class NanGuard:
    """Trip immediately on first NaN / Inf in loss or grads."""
    def observe(self, loss: float, grads_finite: bool) -> bool:
        if not math.isfinite(loss) or not grads_finite:
            return True
        return False


def all_grads_finite(model) -> bool:
    for p in model.parameters():
        if p.grad is None:
            continue
        if not p.grad.isfinite().all().item():
            return False
    return True
```

### 2.6 Trainer skeleton

```python
# trainer.py (excerpt)
import argparse

import torch
import torch.nn as nn

from precision.guards import DivergenceGuard, NanGuard, all_grads_finite
from precision.modes import Precision, autocast_for
from precision.wrap import swap_linears_to_te


def build_model(d_model=1024, n_heads=16, n_layers=12) -> nn.Module:
    return nn.Sequential(*[
        nn.Sequential(nn.LayerNorm(d_model),
                      nn.Linear(d_model, d_model * 4),
                      nn.GELU(),
                      nn.Linear(d_model * 4, d_model))
        for _ in range(n_layers)
    ])


def train(mode: Precision, steps: int, lr: float = 1e-4):
    model = build_model().cuda()
    if mode is Precision.FP8:
        model = swap_linears_to_te(model)
    # Master weights are FP32 even in bf16/fp8 modes — autocast only
    # changes the compute dtype, not the stored dtype.[^amp][^fp8-wp]
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    nan_guard = NanGuard()
    losses = []
    for step in range(steps):
        x = torch.randn(2, 512, 1024, device="cuda")
        with autocast_for(mode):
            out = model(x)
            loss = out.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        tripped = nan_guard.observe(loss.item(), all_grads_finite(model))
        if tripped:
            raise RuntimeError(f"NaN/Inf tripped at step {step} in {mode.value}")
        optim.step()
        losses.append(loss.item())
    return losses
```

### 2.7 `rollout_plan.md`

```markdown
# Precision rollout plan

Progression: **fp32 → bf16 → fp8**. Each step has validation gates;
failing a gate rolls back to the prior step.

## Stage 0 — fp32 baseline (1 week on canary)
- Trainer at fp32 produces a known-good loss curve at the reference
  config. This curve is the baseline every later stage is compared to.
- Checkpoint-write succeeds; resume reproduces last-N-step loss.

## Stage 1 — bf16 autocast
Enabling steps:
1. `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` wraps
   the forward (+ loss) scope.[^amp]
2. Master weights stay FP32; optimizer state stays FP32.
3. No GradScaler — bf16 has fp32 dynamic range.[^amp]
4. Keep the loss computation in fp32 by casting back inside the
   autocast scope only if the loss itself is numerically sensitive
   (cross-entropy over long-tail logits in particular).

Gates — all must pass before promotion:
- G1. Loss at step 500 is within `1pp relative` of the fp32 baseline.
- G2. No NaN/Inf in loss or grads over 500 steps.
- G3. Step time at bf16 ≤ step time at fp32 (should drop ~1.5–2× on
  Tensor Core hardware; number sourced from the lift report §1).
- G4. Resume from a bf16-trained checkpoint produces the same next-50
  steps, bitwise-equivalent at the step-boundary (NOT bitwise within
  a step; TC non-determinism is expected).
- G5. MFU reported per the ex-1 calculator at the bf16 TC peak.[^amp]

Rollback triggers (any → revert to fp32):
- Loss divergence > 1pp over the 500-step window.
- Any NaN in loss or grads.
- Step time regression vs fp32.

## Stage 2 — fp8 (Hopper+ only)
Prerequisites:
- SM90+ hardware (H100 / H200).
- `transformer_engine` package installed and importable.
- Stage-1 bf16 model trains clean.
- All `nn.Linear` and `nn.LayerNorm` modules fed through
  `swap_linears_to_te()`; attention stays SDPA/FlashAttention.

Enabling steps:
1. Wrap forward in `te.fp8_autocast` with
   `DelayedScaling(amax_history_len=1024, amax_compute_algo="max",
   fp8_format=HYBRID)`.[^te-api][^fp8-wp]
2. Weights remain FP32; `te.Linear` holds internal FP8 "working"
   copies and amax history.
3. Checkpoints must include the amax history (TE handles this via
   `te.Linear`'s own `state_dict` — verify the amax tensors are
   present).

Gates — all must pass:
- G1. Loss at step 500 is within `1pp relative` of the bf16 baseline
  (NOT the fp32 baseline — fp8 is a drop-from-bf16).
- G2. No NaN/Inf over 500 steps.
- G3. amax history reaches a steady-state before step 2048
  (i.e., saturated the 1024-step window once). Monitor via
  `te.Linear`'s exposed amax tensors.[^te-api]
- G4. Step time at fp8 strictly less than bf16 — if it is not, the
  overhead of amax tracking outweighs the kernel speedup for this
  model size; abort.
- G5. Resume from an fp8-trained checkpoint reproduces the next step's
  loss within bf16-roundoff bounds.

Rollback triggers (any → revert to bf16):
- Loss gap exceeds 1pp relative to bf16 over a 100-step window.
- Any NaN in loss or grads.
- amax tensor stays at its initial value across > 128 steps for any
  layer — indicates the layer was never visited or amax tracking is
  broken.
- Step time regression vs bf16.

## Stage 3 — scale (16+ GPUs, FSDP2)
Only after Stage-2 gates all pass on a small-rank bf16 or fp8 run:
- Promote to FSDP2.
- Re-run the divergence guard with the bf16 full-run as the baseline.
- Monitor `te.fp8_autocast` behavior under sharded weights — some TE
  versions have known issues with specific FSDP interactions; pin the
  TE version and note known-good combinations in the report.
```

### 2.8 `precision_report.md` template

```markdown
# Precision rollout report — <run id>

## 1. Environment
- Hardware: <e.g. 8 × H100 SXM5 80GB>
- PyTorch: <pin>  Transformer Engine: <pin>  CUDA: <pin>
- Model: <params>, <layers>, <hidden>
- Dataset: <id or synthetic seed>

## 2. Loss-curve divergence (first 500 steps)
| step | fp32 loss | bf16 loss | fp8 loss | bf16−fp32 rel | fp8−bf16 rel |
|---|---|---|---|---|---|
| 50  | ... | ... | ... | ... | ... |
| 100 | ... | ... | ... | ... | ... |
| ... | ... | ... | ... | ... | ... |
| 500 | ... | ... | ... | ... | ... |

Pass bar: final-row `bf16−fp32 rel` and `fp8−bf16 rel` both ≤ 1pp.

## 3. Step time and MFU
| mode | step ms | tokens/s | TFLOPs/s/GPU | MFU | peak used |
|---|---|---|---|---|---|
| fp32 | ... | ... | ... | ... | <peak_fp32_tf32> |
| bf16 | ... | ... | ... | ... | <peak_bf16> |
| fp8  | ... | ... | ... | ... | <peak_fp8>  |

Peaks come from the ex-1 datasheet-pinned table. MFU is computed per
dtype against the dtype's peak.

## 4. FP8 recipe pinned
- Format: HYBRID (E4M3 fwd, E5M2 bwd)[^fp8-hopper]
- `amax_history_len`: 1024
- `amax_compute_algo`: "max"
- Stabilization step (amax saturation): step <N>

## 5. Known failure modes seen
| Symptom | Diagnosis | Fix |
|---|---|---|
| NaN at step <N> in fp16 run | fp16 overflow in attention logits | Use bf16; drop GradScaler[^amp] |
| fp8 step slower than bf16 at small d_model | amax tracking overhead dominant | Keep bf16 for layers below threshold or raise model size |
| Resume from fp8 ckpt diverges | amax history not in state_dict | Confirm TE `te.Linear.state_dict()` includes amax tensors[^te-api] |
```

## 3. Validation steps

1. **Three modes all run clean on the same model.** `trainer.py` runs
   500 steps at fp32, bf16, fp8 with no NaN/Inf. On non-Hopper, the
   fp8 mode raises in `swap_linears_to_te` or at the first autocast
   invocation (expected).
2. **BF16 autocast is correct.** A trainer invocation under
   `torch.autocast` runs Linear and matmul in bf16 while LayerNorm and
   softmax stay in fp32 (per the AMP allowlist).[^amp] Verified by
   inspecting the dtype of a representative layer's output.
3. **Loss divergence gate.** Run `bench/loss_curve.sh` which runs
   fp32 and bf16 trainers from the same seed and emits the §2 table.
   Final gap ≤ 1pp.
4. **FP8 amax saturation.** On Hopper, after 2048 steps of fp8
   training, every `te.Linear`'s amax history tensor has at least one
   non-initial value. If any layer's amax stays at the initial fill,
   that layer never produced a gradient — rollback.[^te-api]
5. **Resume parity.** Train 500 steps bf16, checkpoint, kill,
   resume, train 50 more; compare to a reference 550-step run — gap
   ≤ bf16 roundoff per step.
6. **Rollback drill.** Inject a NaN at step 100 via a hooked backward
   pass; confirm `NanGuard` trips and the trainer exits with a message
   naming the step. (A rollout plan without a rehearsed rollback is
   not a rollout plan.)

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Three modes | fp32 / bf16 / fp8 all selectable through one flag | 1 |
| BF16 not FP16 | BF16 is chosen for the "mixed precision" step; FP16 only if hardware forces it; rationale cited[^amp] | 1 |
| Master weights FP32 | Weights and optimizer state remain fp32; autocast changes compute dtype only[^amp] | 2 |
| FP8 recipe pinned | DelayedScaling with HYBRID format, amax history len cited, delayed vs current scaling discussed[^fp8-wp] | 2 |
| TE integration | `nn.Linear` and `nn.LayerNorm` swapped to `te.Linear` / `te.LayerNorm`; attention untouched[^te-api] | 1 |
| Guards | NaN guard + divergence guard present with explicit tolerances; rollback is automatic, not visual | 2 |
| Rollback triggers | Each stage has at least 3 explicit, measurable rollback conditions | 1 |
| Loss-curve evidence | §2 report filled from a real run with cells per step; gap is within bar OR the failure is reported | 2 |
| MFU per dtype | §3 report uses the dtype's peak, not fp32 peak, for each row (ex-1 calculator reused) | 1 |
| amax-saturation check | §4 covers amax saturation step; stale amax triggers rollback | 1 |
| Versions pinned | PyTorch, TE, CUDA pinned at top of report | 1 |

Pass ≥ 11/15. Auto-fail if any loss number is fabricated, if the
MFU denominator uses fp32 peak for the bf16/fp8 row, or if rollback
is "the eng will notice" rather than a guard.

## 5. Common mistakes

- **Choosing FP16 on hardware that supports BF16.** FP16's narrow
  exponent forces a GradScaler state machine; checkpointing / resume
  both become more fragile. BF16 is a strict upgrade on Ampere and
  Hopper.[^amp]
- **Casting master weights to BF16.** Autocast changes compute dtype
  but master weights and optimizer state must stay FP32 — otherwise
  the optimizer rounds away the tiny per-step updates that make
  training progress. The standard mixed-precision recipe keeps master
  weights at FP32.[^amp]
- **FP16 without a GradScaler.** If FP16 is unavoidable (older
  hardware), skipping GradScaler guarantees overflow-driven NaNs
  within the first ~1000 steps.[^amp]
- **FP8 current scaling instead of delayed scaling.** Current scaling
  requires an all-reduce of the per-tensor amax on every step, which
  wipes out the FP8 speedup. Delayed scaling is the stable production
  recipe.[^fp8-wp]
- **E4M3 for backward.** The E4M3 format has narrower exponent range
  than E5M2 and overflows on gradient spikes. Use HYBRID: E4M3 fwd,
  E5M2 bwd.[^fp8-hopper]
- **Converting every module to TE.** The attention module ran through
  SDPA / FlashAttention already (ex-2); pushing it through
  `te.Linear` instead loses the FlashAttention path. Convert only the
  modules TE accelerates: Linear and LayerNorm.[^te-api]
- **Not checkpointing amax history.** `te.Linear` keeps a per-tensor
  amax history. If the checkpoint strips it, the resumed run starts
  from amax = init and loss spikes for the first ~1024 steps. Confirm
  `state_dict` includes it.[^te-api]
- **Treating stages 1 and 2 as "try fp8 and see".** BF16 → FP8 is a
  separate hop with a separate baseline (bf16, not fp32). Running the
  fp8 gate against the fp32 baseline is a near-certain fail even when
  the fp8 run is healthy.
- **Visual rollback.** "An engineer watches the dashboard" is not a
  rollback trigger — it is a fourth-shift dependency. The guards
  encode the actual rollback conditions.

## 6. References

- PyTorch `torch.amp` — Automatic Mixed Precision package (BF16/FP16
  recipes, autocast allowlist, loss scaling).[^amp]
- NVIDIA Transformer Engine Python API — `te.Linear`,
  `te.fp8_autocast`, `DelayedScaling`.[^te-api]
- NVIDIA white paper, "FP8 Formats for Deep Learning" — E4M3 / E5M2
  definitions and the delayed-scaling recipe.[^fp8-wp]
- NVIDIA Hopper FP8 announcement / developer blog — HYBRID format
  usage on H100.[^fp8-hopper]

[^amp]: PyTorch, `torch.amp` — https://pytorch.org/docs/stable/amp.html
[^te-api]: NVIDIA, Transformer Engine Python API documentation — http://web.archive.org/web/20260904071659/http://web.archive.org/web/20260904071659/https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/api/pytorch.html
[^fp8-wp]: Micikevicius et al. (NVIDIA / Arm / Intel), "FP8 Formats for Deep Learning", arXiv:2209.05433 — https://arxiv.org/abs/2209.05433
[^fp8-hopper]: NVIDIA, "Using FP8 with Transformer Engine" tutorial — http://web.archive.org/web/20260808025915/http://web.archive.org/web/20260808025915/https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html
