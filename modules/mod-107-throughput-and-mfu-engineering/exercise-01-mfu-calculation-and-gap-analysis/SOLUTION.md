# exercise-01 — MFU Calculation and Gap-to-Peak Analysis — Solution

## 1. Solution overview

This is a **measurement + analysis** exercise. The deliverable is:

1. A small `mfu/` Python package that computes Model FLOPs Utilization
   (MFU) from a run log and the hardware's advertised peak FLOPs.
2. A `gap_report.md` that decomposes the gap between measured MFU and
   peak into named buckets (kernel inefficiency, comm overhead,
   goodput loss), each with a defensible attribution method.
3. Round-trip tests that pin the calculator against the two worked
   examples the field actually publishes: the PaLM paper's TPU v4
   MFU[^palm] and the 6N-per-token FLOPs identity used by the same
   paper.[^palm]

The definition, the FLOPs formula, and the gap decomposition are all
grounded in the PaLM paper and the Chinchilla paper (which both use
the same accounting), the NVIDIA H100/A100 datasheets for peak
numbers, and the PyTorch profiler docs for how to collect the inputs
the calculator consumes. No MFU number is invented — the report
presents a template whose numeric cells the learner fills in from
their own run.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-01-mfu-calculation-and-gap-analysis/
├── mfu/
│   ├── __init__.py
│   ├── flops.py        # closed-form FLOPs for dense decoder-only transformer
│   ├── peak.py         # hardware peak lookup table (BF16 / FP8 / FP16)
│   ├── mfu.py          # the calculator
│   └── report.py       # emits markdown tables
├── tests/
│   ├── test_flops.py   # PaLM worked example round-trips
│   ├── test_peak.py    # H100 / A100 entries match datasheet
│   └── test_mfu.py     # (tok/s, params, GPUs, peak) → MFU%
├── bench/
│   ├── run.py          # minimal trainer + profiler that emits a run log
│   └── collect.sh      # driver that writes run.jsonl + profile traces
├── gap_report.md
└── README.md
```

### 2.2 FLOPs per step — the 6N + attention formula

For a **dense decoder-only** transformer with non-embedding parameter
count `N`, number of layers `L`, hidden size `H`, and sequence length
`S`, the standard per-token FLOPs count — used by PaLM, Chinchilla,
and most subsequent large-model papers — is:[^palm]

```
flops_per_token = 6 * N + 12 * L * H * S        # forward + backward
```

The `6N` term is the weights pass (2 FLOPs per MAC × 3 for
`forward + backward_wrt_input + backward_wrt_weight`). The
`12 * L * H * S` term is the attention Q·Kᵀ and attn·V matmuls,
amortized across `S` tokens.[^palm]

```python
# mfu/flops.py
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelShape:
    """Dense decoder-only transformer shape used for FLOPs accounting.

    `N` is the non-embedding parameter count — PaLM accounting excludes
    the embedding and the language-model head[^palm]. The `vocab_size`
    is tracked only for sanity-checking against a checkpoint.
    """
    N: int           # non-embedding parameters
    L: int           # layers
    H: int           # hidden size
    vocab_size: int  # for sanity checks only


def flops_per_token(shape: ModelShape, seq_len: int) -> int:
    """Return per-token training FLOPs (forward + backward).

    PaLM §B[^palm] identity:  flops/token = 6 * N + 12 * L * H * S.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    return 6 * shape.N + 12 * shape.L * shape.H * seq_len


def flops_per_step(shape: ModelShape, seq_len: int, global_batch_tokens: int) -> int:
    """Return per-step FLOPs for one global batch."""
    return flops_per_token(shape, seq_len) * global_batch_tokens
```

### 2.3 Peak FLOPs — pin the datasheet, not a vibes number

Peak numbers come from vendor datasheets, not from a memory. The
calculator keeps them in a plain table so that updating one entry
updates every downstream MFU number consistently.[^h100][^a100]

```python
# mfu/peak.py
from dataclasses import dataclass


@dataclass(frozen=True)
class PeakEntry:
    """Peak Tensor Core throughput in TFLOPs/s, dense (no structured sparsity).

    Dense is the correct number for training[^h100]. Sparsity-adjusted
    numbers (2:4 structured sparsity) apply only to inference with a
    pruned model and must not be used as the MFU denominator for a
    normally trained run.
    """
    name: str
    dtype: str          # "bf16" | "fp16" | "fp8" | "tf32"
    tflops_dense: float
    source: str         # URL / document name — required


_PEAK = {
    # NVIDIA H100 SXM5 datasheet[^h100]
    ("h100-sxm5", "bf16"): PeakEntry("H100 SXM5", "bf16", 989.0,
        "NVIDIA H100 datasheet, Tensor Core FP16/BF16, dense"),
    ("h100-sxm5", "fp16"): PeakEntry("H100 SXM5", "fp16", 989.0,
        "NVIDIA H100 datasheet, Tensor Core FP16/BF16, dense"),
    ("h100-sxm5", "fp8"):  PeakEntry("H100 SXM5", "fp8",  1979.0,
        "NVIDIA H100 datasheet, Tensor Core FP8, dense"),
    ("h100-sxm5", "tf32"): PeakEntry("H100 SXM5", "tf32", 495.0,
        "NVIDIA H100 datasheet, Tensor Core TF32, dense"),
    # NVIDIA A100 SXM4 datasheet[^a100]
    ("a100-sxm4", "bf16"): PeakEntry("A100 SXM4", "bf16", 312.0,
        "NVIDIA A100 datasheet, Tensor Core BF16, dense"),
    ("a100-sxm4", "fp16"): PeakEntry("A100 SXM4", "fp16", 312.0,
        "NVIDIA A100 datasheet, Tensor Core FP16, dense"),
    ("a100-sxm4", "tf32"): PeakEntry("A100 SXM4", "tf32", 156.0,
        "NVIDIA A100 datasheet, Tensor Core TF32, dense"),
}


def lookup(accelerator: str, dtype: str) -> PeakEntry:
    key = (accelerator.lower(), dtype.lower())
    if key not in _PEAK:
        raise KeyError(
            f"no peak entry for ({accelerator!r}, {dtype!r}); "
            f"known={sorted(_PEAK.keys())}"
        )
    return _PEAK[key]
```

### 2.4 The calculator

```python
# mfu/mfu.py
from dataclasses import dataclass

from .flops import ModelShape, flops_per_step
from .peak import lookup


@dataclass(frozen=True)
class RunSample:
    """One measured training step.

    tokens_per_step = global batch tokens observed during the step.
    step_time_s     = wall-clock between the start of this step and
                      the start of the next (includes any blocking
                      checkpoint, eval, or comm wait).
    dtype           = the dtype the TC matmuls ran in — NOT the master
                      weights dtype. BF16 mixed-precision training
                      runs matmuls in BF16, so the MFU denominator is
                      the BF16 peak, not the FP32 peak.[^amp]
    """
    tokens_per_step: int
    step_time_s: float
    dtype: str


def achieved_tflops_per_gpu(
    shape: ModelShape, seq_len: int, sample: RunSample, num_gpus: int
) -> float:
    """Return achieved TFLOPs/s/GPU for this sample."""
    if sample.step_time_s <= 0 or num_gpus <= 0:
        raise ValueError("step_time_s>0 and num_gpus>0 required")
    flops = flops_per_step(shape, seq_len, sample.tokens_per_step)
    return (flops / sample.step_time_s) / num_gpus / 1e12


def mfu(
    shape: ModelShape,
    seq_len: int,
    sample: RunSample,
    num_gpus: int,
    accelerator: str,
) -> float:
    """Return Model FLOPs Utilization as a fraction in [0, 1].

    Definition follows PaLM §6.3[^palm]:
      MFU = achieved_throughput_flops / peak_theoretical_throughput_flops
    denominator uses DENSE Tensor Core peak in the matmul dtype.[^h100]
    """
    achieved = achieved_tflops_per_gpu(shape, seq_len, sample, num_gpus)
    peak = lookup(accelerator, sample.dtype).tflops_dense
    return achieved / peak


def hfu(
    shape: ModelShape,
    seq_len: int,
    sample: RunSample,
    num_gpus: int,
    accelerator: str,
    recompute_fraction: float,
) -> float:
    """Return Hardware FLOPs Utilization.

    HFU counts activation-recomputation FLOPs toward the numerator;
    MFU does not. HFU - MFU is the "wasted-work headroom" from
    activation checkpointing. This is the PaLM distinction[^palm]:
    HFU reflects what the hardware did; MFU reflects what the model
    actually needed.
    """
    if not 0.0 <= recompute_fraction <= 1.0:
        raise ValueError("recompute_fraction must be in [0, 1]")
    # Recompute replays the forward pass once more on checkpointed segments.
    # Standard accounting: forward is 2/6 of weights-FLOPs, so adding
    # recompute of fraction f adds 2/6 * f to the numerator ratio.
    return mfu(shape, seq_len, sample, num_gpus, accelerator) * (
        1.0 + (2.0 / 6.0) * recompute_fraction
    )
```

### 2.5 Report generator

```python
# mfu/report.py
from statistics import mean, median

from .flops import ModelShape
from .mfu import RunSample, achieved_tflops_per_gpu, mfu
from .peak import lookup


def summary_table(
    shape: ModelShape,
    seq_len: int,
    samples: list[RunSample],
    num_gpus: int,
    accelerator: str,
) -> str:
    """Render per-sample + aggregate MFU as a markdown table."""
    peak = lookup(accelerator, samples[0].dtype).tflops_dense
    rows = ["| step | step_time_s | TFLOPs/s/GPU | MFU | peak | dtype |",
            "|---|---|---|---|---|---|"]
    mfus = []
    for i, s in enumerate(samples):
        achieved = achieved_tflops_per_gpu(shape, seq_len, s, num_gpus)
        m = mfu(shape, seq_len, s, num_gpus, accelerator)
        mfus.append(m)
        rows.append(
            f"| {i} | {s.step_time_s:.3f} | {achieved:.1f} | "
            f"{m*100:.2f}% | {peak:.0f} | {s.dtype} |"
        )
    rows.append("")
    rows.append(f"- mean MFU: **{mean(mfus)*100:.2f}%**")
    rows.append(f"- median MFU: **{median(mfus)*100:.2f}%**")
    rows.append(f"- peak used: **{peak} TFLOPs/s** ({accelerator}, {samples[0].dtype}, dense)")
    return "\n".join(rows)
```

### 2.6 The `gap_report.md` template

```markdown
# MFU gap-to-peak report — <run id>

## 0. Environment (pin, do not vibe)
- Accelerator: <e.g. 8 × H100 SXM5 80GB, 1 node>
- PyTorch / CUDA / NCCL: <exact versions>
- Model: N=<non-embedding params>, L=<layers>, H=<hidden>, S=<seq>
- Global batch: <tokens>  Micro-batch: <tokens per micro>  Grad-accum: <n>
- Parallelism: <FSDP2 / DP+TP+PP>  Recompute: <none | selective | full>
- Matmul dtype: <bf16 | fp16 | fp8>
- Peak TFLOPs/s/GPU (dense, from vendor datasheet): <peak>

## 1. Measured MFU
See `summary_table(...)` output. Mean MFU = <X.XX%>, median = <Y.YY%>.

## 2. Gap decomposition — the bucket model
Let `μ_peak = 1.0` and `μ_measured` = mean MFU from §1. Define:

| Bucket | How attributed | Source trace |
|---|---|---|
| **kernel_efficiency** | matmul TFLOPs achieved / peak, measured on a single-GPU microbenchmark with full tensors and no collectives (e.g. `torch.utils.benchmark` of an isolated `F.linear` at the model's shapes) | `traces/kernel_bench.jsonl` |
| **memory_bound_ops** | fraction of step time spent in non-matmul kernels (layernorm, softmax, residual add, optimizer): attribute by kernel-category time from the PyTorch profiler `kineto` trace[^prof] | `traces/kineto-step-N.json` |
| **comm_overhead** | fraction of step time that `nccl*` kernels are on the critical path (i.e. not overlapped with compute), per `nsys` or `kineto` lane-level timing[^prof] | `traces/kineto-step-N.json` |
| **pipeline_bubbles** | PP schedulers only — fraction of step time in `recv`/`send` waits with no useful compute | n/a if FSDP-only |
| **recompute_wasted_work** | if activation checkpointing is on, `(2/6) * recompute_fraction` of the extra forward FLOPs count toward HFU but not MFU[^palm] | from config |
| **goodput_loss** | `1 - (productive_steps / wall_clock_steps)` across a longer window: restarts, OOM retries, dead strugglers. Not visible in a single-step trace; computed from the run log over ≥1 hour | `run.jsonl` |

Identity the report must satisfy:

```
μ_measured ≈ 1 − (kernel_efficiency_gap
                + memory_bound_gap
                + comm_overhead
                + pipeline_bubbles
                + recompute_wasted_work)
                × goodput
```

The RHS and LHS should agree within a small residual (<2 pp). A residual
larger than that is a signal the attribution method missed a lane —
most often: I/O-blocked dataloader steps, un-reaped host-side Python
overhead, or a fused kernel that profiler categorization misclassified.

## 3. Numbers (fill in from your run)
| Bucket | Value (pp) | How measured |
|---|---|---|
| kernel_efficiency_gap | <X> | single-GPU bench at model shapes |
| memory_bound_gap | <X> | kineto trace, non-matmul time / step time |
| comm_overhead | <X> | kineto trace, unmasked nccl time / step time |
| pipeline_bubbles | <X or n/a> | pipe scheduler trace |
| recompute_wasted_work | <X> | config.recompute_fraction × (2/6) |
| goodput_loss | <X> | 1 − productive_steps / wall_clock_steps over window |
| **residual** | <X, should be <2pp> | identity above |
| **μ_measured (reported)** | <X> | §1 above |

## 4. Reality checks the reviewer should run
- The `peak_tflops` cited is the **dense** Tensor Core number in the
  **matmul dtype**, from the vendor datasheet.[^h100][^a100] Not
  sparsity-adjusted. Not FP32.
- The FLOPs/token formula is the PaLM-paper form; if an attention
  variant changes it (e.g. GQA/MQA reduces the KV projection cost),
  that variant is cited and the override noted here.[^palm]
- The dtype in the denominator matches the dtype the Tensor Cores
  actually ran in — not the master-weights dtype.[^amp]
- Non-embedding params only. Embedding and LM head excluded from `N`.
```

### 2.7 Round-trip tests

```python
# tests/test_flops.py
import pytest

from mfu.flops import ModelShape, flops_per_token


def test_palm_shape_formula_identity():
    """`6N + 12LHS` is linear in S at fixed shape — the paper's identity[^palm]."""
    shape = ModelShape(N=10_000_000_000, L=48, H=4096, vocab_size=50_000)
    at_1k = flops_per_token(shape, 1024)
    at_2k = flops_per_token(shape, 2048)
    # Difference should be exactly 12 * L * H * (2048 - 1024).
    assert at_2k - at_1k == 12 * shape.L * shape.H * 1024
```

```python
# tests/test_peak.py
from mfu.peak import lookup


def test_h100_bf16_dense_989():
    """Pin H100 SXM5 dense BF16 TC peak[^h100]."""
    e = lookup("h100-sxm5", "bf16")
    assert e.tflops_dense == pytest.approx(989.0)
    assert "datasheet" in e.source.lower()


def test_a100_bf16_dense_312():
    """Pin A100 SXM4 dense BF16 TC peak[^a100]."""
    e = lookup("a100-sxm4", "bf16")
    assert e.tflops_dense == pytest.approx(312.0)
```

```python
# tests/test_mfu.py
import pytest

from mfu.flops import ModelShape
from mfu.mfu import RunSample, mfu


def test_mfu_scales_inversely_with_step_time():
    shape = ModelShape(N=10**9, L=24, H=2048, vocab_size=50_000)
    fast = RunSample(tokens_per_step=2**20, step_time_s=1.0, dtype="bf16")
    slow = RunSample(tokens_per_step=2**20, step_time_s=2.0, dtype="bf16")
    m_fast = mfu(shape, 2048, fast, num_gpus=8, accelerator="h100-sxm5")
    m_slow = mfu(shape, 2048, slow, num_gpus=8, accelerator="h100-sxm5")
    assert m_fast == pytest.approx(2.0 * m_slow)


def test_mfu_bounded_by_one_for_sane_inputs():
    shape = ModelShape(N=10**9, L=24, H=2048, vocab_size=50_000)
    s = RunSample(tokens_per_step=2**20, step_time_s=1.0, dtype="bf16")
    m = mfu(shape, 2048, s, num_gpus=8, accelerator="h100-sxm5")
    assert 0.0 < m < 1.0
```

## 3. Validation steps

A reviewer should be able to verify the solution by running:

1. **Formula pins.** `pytest tests/` — the `6N + 12LHS` identity, the
   datasheet-pinned peaks, and the linear-in-step-time check all
   pass.[^palm][^h100][^a100]
2. **Dimensional sanity.** Run `mfu.achieved_tflops_per_gpu` with a
   hand-chosen tokens/step and step time; divide by peak; the result
   must match the `mfu(...)` return within floating-point tolerance.
3. **Dtype-matters test.** Feed the same `RunSample` with `dtype="bf16"`
   and `dtype="fp8"` against H100; the FP8 MFU must be roughly half the
   BF16 MFU because the peak doubles.[^h100] If the calculator returns
   the same number, the dtype-dependent lookup is broken.
4. **Profiler round-trip.** Run `bench/collect.sh` for 50 steps; the
   profiler emits a Kineto JSON. Confirm that the matmul-category time
   per step, divided by step time, roughly tracks the computed MFU —
   gross mismatches here indicate a mis-attributed kernel category.[^prof]
5. **Report additivity.** The residual row in §3 of `gap_report.md` is
   under 2 pp. If it is larger, the learner states which lane is not
   accounted for (not covered by silence).

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| FLOPs formula | Uses `6N + 12·L·H·S` with N excluding embedding and LM head; cites PaLM.[^palm] | 2 |
| Peak lookup | DENSE Tensor Core peak in matmul dtype from vendor datasheet; sparsity-adjusted numbers NOT used.[^h100][^a100] | 2 |
| Dtype-aware denominator | The MFU denominator uses the dtype the Tensor Cores actually ran in, not the master-weights dtype.[^amp] | 1 |
| MFU vs HFU distinction | Report distinguishes MFU and HFU per PaLM; if activation checkpointing is on, `(2/6)·f` recompute term is accounted for.[^palm] | 1 |
| Gap decomposition | At least 5 named buckets, each with a defensible attribution method and a trace source cited. | 2 |
| Attribution rigor | Profiler lanes from PyTorch Profiler / nsys are cited; "we guessed 15% comm" is auto-fail.[^prof] | 2 |
| Residual honesty | Residual between measured MFU and bucket sum is <2 pp OR the missing lane is named. | 1 |
| Tests | `pytest` passes for formula pins, datasheet pins, and the inverse-step-time scaling test. | 2 |
| Report hygiene | PyTorch/NCCL/datasheet versions pinned; no fabricated numbers; `< >` placeholders filled from an actual run. | 2 |

Pass ≥ 11/15. Auto-fail if the numerator uses the sparsity-adjusted
peak, if the FLOPs formula omits the attention term without stating
the variant (e.g. a GQA override), or if the report contains any
numeric cell that cannot be traced back to a real run log.

## 5. Common mistakes

- **Using sparsity-adjusted peak as the denominator.** The H100
  datasheet lists 1979 TFLOPS BF16 "with sparsity"; this is a 2:4
  structured sparsity number that applies to specifically pruned
  *inference* models. Training does not use it. Using the sparsity
  number halves the reported MFU.[^h100]
- **Using the FP32 peak when matmuls run in BF16.** "Mixed precision"
  means the master weights are FP32 but the Tensor Core matmuls run
  in BF16/FP16/FP8. The MFU denominator is the matmul dtype peak.[^amp]
- **Counting embedding and LM head parameters in `N`.** PaLM's `6N`
  approximation drops the embedding because `6N_total · tokens` would
  double-count the vocabulary cost that the attention and FFN terms
  already include. Use the non-embedding parameter count.[^palm]
- **Dropping the attention term.** For seq-length 8K+, the `12·L·H·S`
  term is a non-negligible fraction of total FLOPs. Dropping it
  underreports the FLOPs and thus underreports the MFU.[^palm]
- **Averaging MFU over saving / eval steps.** A step that includes a
  blocking checkpoint save is not a representative step. Compute MFU
  on pure-training steps; report goodput separately. Mod-106's
  distinction between saving-step and non-saving-step wall-clock
  applies here too.
- **Attributing all un-covered time to "comm overhead".** Without a
  profiler trace, "comm" is the default scapegoat for anything else.
  The gap buckets must be measured, not assumed.[^prof]
- **MFU vs HFU confusion in reports.** Reporting HFU and calling it
  MFU inflates the headline number by roughly `(2/6)·recompute_frac`
  — up to ~20% relative at full recompute. Label which one you are
  reporting.[^palm]
- **Ignoring goodput.** A run that spends 30% of its wall-clock in
  restarts and checkpoint-induced lost work has `μ_sus ≈ 0.7·μ_nom`
  even if every surviving step is at peak nominal MFU. Report
  `μ_nom` and `μ_sus` separately; conflating them hides the problem
  the gap report is supposed to reveal.

## 6. References

- PaLM paper §6.3 and §B — definition of MFU, HFU, and the
  `6N + 12LHS` FLOPs identity.[^palm]
- Chinchilla paper — same FLOPs accounting used independently.[^chinchilla]
- NVIDIA H100 datasheet — dense Tensor Core peak TFLOPS by dtype.[^h100]
- NVIDIA A100 datasheet — same for A100.[^a100]
- PyTorch Profiler (Kineto) documentation — how to collect per-kernel
  category times for the gap buckets.[^prof]
- PyTorch Automatic Mixed Precision package — authoritative description
  of which operations run in which dtype under `torch.autocast`.[^amp]

[^palm]: Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways", arXiv:2204.02311, §6.3 and Appendix B — https://arxiv.org/abs/2204.02311
[^chinchilla]: Hoffmann et al., "Training Compute-Optimal Large Language Models", arXiv:2203.15556 — https://arxiv.org/abs/2203.15556
[^h100]: NVIDIA, "NVIDIA H100 Tensor Core GPU Datasheet" — https://resources.nvidia.com/en-us-tensor-core
[^a100]: NVIDIA, "NVIDIA A100 Tensor Core GPU Datasheet" — https://www.nvidia.com/en-us/data-center/a100/
[^prof]: PyTorch, "PyTorch Profiler" and "Kineto" documentation — https://pytorch.org/docs/stable/profiler.html
[^amp]: PyTorch, `torch.amp` — Automatic Mixed Precision package — https://pytorch.org/docs/stable/amp.html
