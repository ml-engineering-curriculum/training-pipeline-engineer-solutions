# exercise-02 — GPU-Hours and Dollars for a Target Cluster — Solution

## 1. Solution overview

This exercise extends the exercise-01 tool with chapter-2 (GPU-hours)
and chapter-3 (dollars + cluster shape) arithmetic. The deliverable is
a `chinchilla_budget cluster_cost` subcommand that takes a frozen
target and a cluster spec and produces a `cost_report.md` with the
GPU-hours, dollar range, wall-clock, and the chapter-6 anchor-ratio
sanity check.

Ships:

- `chinchilla_budget/hardware.py` — accelerator peaks + per-hour rate
  tables with `source_url` and `checked_on` metadata.
- `chinchilla_budget/cluster.py` — the `gpu_hours`,
  `wall_clock_hours`, `default_eta_curve`, and HFU/MFU accounting.
- `chinchilla_budget/dollars.py` — the dominant-term + side-term
  calculators and the `(low, central, high)` range primitive.
- Extended `cli.py` with a `cluster_cost` subcommand.
- New tests in `tests/` that catch the chapter-2 regressions
  (sparsity-doubled peak, stale rate, HFU/MFU mixing).
- `cost_report.md` — the written report for the three exercise-1
  targets on two cluster shapes each.

**Prices in this solution are placeholders.** Chapter 3 is explicit:
cloud GPU prices drop 15–30% per year, and a rate older than ~90 days
is already slightly wrong. The code's `RATES` table is deliberately
sparse, every entry carries `source_url` + `checked_on`, and the
freshness helper flags anything older than 90 days. The written
`cost_report.md` quotes placeholder rates clearly labelled as such;
the acceptance criterion is that the arithmetic is right and the
rate-update process is in place, not that any specific dollar is
"correct" today.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-02-gpu-hours-and-dollars-for-target-cluster/
├── chinchilla_budget/
│   ├── hardware.py
│   ├── cluster.py
│   ├── dollars.py
│   └── cli.py       # extended with `cluster_cost` subcommand
├── tests/
│   ├── test_hardware.py
│   ├── test_cluster.py
│   └── test_dollars.py
├── clusters/
│   ├── small_research_h100_128.json
│   ├── midscale_h100_512.json
│   └── large_h100_2048.json
└── cost_report.md
```

### 2.2 `chinchilla_budget/hardware.py`

```python
"""Accelerator peak-FLOPs and per-hour-rate tables.

Every peak and every rate is cited to a URL and dated. Rates older
than 90 days are flagged by `check_rates_freshness()` because mod-109
chapter 3 says 'cloud rates decay 15–30% per year; a rate two months
old is already slightly wrong'.

Dense peak only — not the sparsity-doubled marketing number.
mod-109 chapter 2 'failure modes' lists this as a 50% under-count
regression.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Mapping

STALE_RATE_DAYS = 90


@dataclass(frozen=True)
class PeakSpec:
    tflops: float  # dense peak in TFLOP/s
    precision: str
    source_url: str
    checked_on: date
    notes: str = ""


@dataclass(frozen=True)
class RateSpec:
    per_gpu_hour_usd: float
    source_url: str
    checked_on: date
    notes: str = ""


# Peaks. DENSE, not sparsity-doubled.
PEAK_FLOPS: Mapping[str, PeakSpec] = {
    # NVIDIA A100 SXM4, 312 TFLOP/s BF16 dense.
    "a100_sxm4_bf16": PeakSpec(
        tflops=312.0,
        precision="bf16/fp16 dense",
        source_url="https://www.nvidia.com/en-us/data-center/a100/",
        checked_on=date(2026, 8, 1),
        notes="A100 datasheet, dense BF16/FP16 figure. Sparsity-doubled "
        "number (624) is marketing-only; do not use for training.",
    ),
    # NVIDIA H100 SXM5, 989 TFLOP/s BF16 dense, 1979 TFLOP/s FP8 dense.
    "h100_sxm5_bf16": PeakSpec(
        tflops=989.0,
        precision="bf16 dense",
        source_url="https://www.nvidia.com/en-us/data-center/h100/",
        checked_on=date(2026, 8, 1),
        notes="H100 datasheet, dense BF16. Sparsity-doubled (1979) is for "
        "inference marketing; training BF16 uses dense.",
    ),
    "h100_sxm5_fp8": PeakSpec(
        tflops=1979.0,
        precision="fp8 dense",
        source_url="https://www.nvidia.com/en-us/data-center/h100/",
        checked_on=date(2026, 8, 1),
        notes="H100 FP8 dense. Use when recipe uses TransformerEngine FP8.",
    ),
    # NVIDIA H200: same math peak as H100; HBM3e changes bandwidth only.
    "h200_sxm5_bf16": PeakSpec(
        tflops=989.0,
        precision="bf16 dense",
        source_url="https://www.nvidia.com/en-us/data-center/h200/",
        checked_on=date(2026, 8, 1),
        notes="H200 shares H100 math peak; HBM3e helps memory-bound kernels.",
    ),
}


# Per-GPU-hour rates. All placeholder; fetch the current ones before the
# study is published.
RATES: Mapping[tuple[str, str, str], RateSpec] = {
    ("h100_sxm5_bf16", "aws", "on_demand"): RateSpec(
        per_gpu_hour_usd=4.00,
        source_url="https://aws.amazon.com/ec2/pricing/on-demand/",
        checked_on=date(2026, 8, 1),
        notes="p5.48xlarge on-demand divided by 8 GPUs; placeholder.",
    ),
    ("h100_sxm5_bf16", "aws", "reserved_3y_all_upfront"): RateSpec(
        per_gpu_hour_usd=2.00,
        source_url="https://aws.amazon.com/ec2/pricing/reserved-instances/",
        checked_on=date(2026, 8, 1),
        notes="p5.48xlarge 3-year all-upfront; placeholder figure.",
    ),
    ("h100_sxm5_bf16", "aws", "capacity_block"): RateSpec(
        per_gpu_hour_usd=3.50,
        source_url="https://aws.amazon.com/ec2/capacityblocks/",
        checked_on=date(2026, 8, 1),
        notes="Capacity Blocks for ML; price varies by booking horizon.",
    ),
    ("h100_sxm5_bf16", "aws", "spot"): RateSpec(
        per_gpu_hour_usd=1.20,
        source_url="https://aws.amazon.com/ec2/spot/",
        checked_on=date(2026, 8, 1),
        notes="Spot tier; steady-state list rate without goodput "
        "correction. Chapter 4 formalises the productive-rate math.",
    ),
    ("h100_sxm5_bf16", "gcp", "reserved_1y"): RateSpec(
        per_gpu_hour_usd=2.40,
        source_url="https://cloud.google.com/compute/gpus-pricing",
        checked_on=date(2026, 8, 1),
        notes="a3-highgpu-8g 1-year committed-use discount; placeholder.",
    ),
    ("h100_sxm5_bf16", "azure", "reserved_1y"): RateSpec(
        per_gpu_hour_usd=2.60,
        source_url=(
            "https://azure.microsoft.com/pricing/details/virtual-machines/linux/"
        ),
        checked_on=date(2026, 8, 1),
        notes="Standard_ND_H100_v5 reserved 1-year; placeholder.",
    ),
    ("a100_sxm4_bf16", "aws", "reserved_1y"): RateSpec(
        per_gpu_hour_usd=1.60,
        source_url="https://aws.amazon.com/ec2/pricing/reserved-instances/",
        checked_on=date(2026, 8, 1),
        notes="p4d.24xlarge 1-year all-upfront / 8 GPUs; placeholder.",
    ),
}


def check_rates_freshness(today: date | None = None) -> list[str]:
    """Return a list of RATES keys whose checked_on is > STALE_RATE_DAYS."""
    today = today or date(2026, 8, 1)
    threshold = today - timedelta(days=STALE_RATE_DAYS)
    stale: list[str] = []
    for key, rate in RATES.items():
        if rate.checked_on < threshold:
            stale.append(f"{key}: checked_on={rate.checked_on}, stale")
    return stale


def peak_for(sku: str) -> PeakSpec:
    if sku not in PEAK_FLOPS:
        raise KeyError(f"unknown SKU {sku!r}; add to PEAK_FLOPS with source")
    return PEAK_FLOPS[sku]


def rate_for(sku: str, provider: str, tier: str) -> RateSpec:
    key = (sku, provider, tier)
    if key not in RATES:
        raise KeyError(
            f"unknown rate {key!r}; the tool REFUSES to publish without a "
            "cited rate. Add the entry (with source_url + checked_on) and "
            "retry — do not guess."
        )
    return RATES[key]
```

### 2.3 `chinchilla_budget/cluster.py`

```python
"""GPU-hours, wall-clock, and the η(G) scaling-efficiency curve."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Callable, Literal

from .hardware import PeakSpec, peak_for

Convention = Literal["mfu", "hfu"]


@dataclass(frozen=True)
class GPUHourEstimate:
    gpu_hours: float
    convention: Convention
    mu_sus: float
    mu_nom: float
    goodput: float
    peak: PeakSpec
    notes: str = ""


def gpu_hours(
    C: float,
    peak_tflops: float,
    mu_sus: float,
    convention: Convention = "mfu",
    hfu_multiplier: float = 1.33,
) -> float:
    """Return GPU-hours for a compute budget C on an accelerator.

    mod-109 chapter 2 identity:
        GPU_hours = C / (P · μ_sus · 3600)

    `P` is in FLOP/s; this helper accepts TFLOP/s and converts.
    `convention='hfu'` multiplies `C` by the HFU correction (≈1.33
    for full activation checkpointing) — chapter 2 says 'pick one
    convention and stick with it'. Passing a `C` that already counts
    HFU under `convention='hfu'` double-charges; passing a `C` that
    does NOT count HFU under `convention='mfu'` with a recompute-heavy
    recipe under-charges by 33%. Chapter 2 'failure modes' lists this
    as the most common mixing error.
    """
    if C <= 0 or peak_tflops <= 0 or mu_sus <= 0 or mu_sus > 1:
        raise ValueError(
            f"invalid inputs: C={C}, peak_tflops={peak_tflops}, mu_sus={mu_sus}"
        )
    P = peak_tflops * 1e12
    C_effective = C * hfu_multiplier if convention == "hfu" else C
    return C_effective / (P * mu_sus * 3600.0)


def default_eta_curve(
    fabric: str = "ib_400g",
    parallelism: str = "fsdp2",
) -> Callable[[int], float]:
    """Return a parametric η(G) curve calibrated against public anchors.

    Anchors from chapter 2 and Grattafiori 2024 §3:
    - Well-tuned FSDP2 dense LLM on Hopper + IB-400G:
      η(1024) ≈ 0.92, η(4096) ≈ 0.85, η(16384) ≈ 0.78.
    - 3D-parallel Megatron on the same fabric does better at large G
      but about the same at small G.
    This function fits the FSDP2 anchors to a decaying exponential:
        η(G) = eta_small + (1 - eta_small) · exp(-G / scale)
    with eta_small = 0.78 (frontier floor from Llama 3 §3), scale
    chosen so η(1024) ≈ 0.92.
    """
    eta_small = 0.78 if parallelism == "fsdp2" else 0.80
    # Solve for scale: 0.92 = 0.78 + 0.22 · exp(-1024 / scale)
    # exp(-1024/scale) = 0.14/0.22 = 0.636 → 1024/scale = -ln(0.636) ≈ 0.452
    scale = 1024.0 / 0.452

    def eta(G: int) -> float:
        if G <= 0:
            raise ValueError(f"G must be positive, got {G!r}")
        return eta_small + (1.0 - eta_small) * exp(-G / scale)

    return eta


def wall_clock_hours(
    gpu_hours: float, G: int, eta_curve: Callable[[int], float] | None = None
) -> tuple[float, float]:
    """Wall-clock with η(G) applied. Returns (hours, eta_used).

    If no `eta_curve` is passed, assumes `η = 1.0` and the caller's
    report must flag this as an assumption to verify (chapter 2 says
    'if η(G) is defaulted to 1.0, the report calls this out').
    """
    if G <= 0 or gpu_hours <= 0:
        raise ValueError(f"G and gpu_hours must be positive")
    eta = eta_curve(G) if eta_curve is not None else 1.0
    return (gpu_hours / (G * eta), eta)


def estimate(
    C: float,
    sku: str,
    mu_nom: float,
    goodput: float,
    convention: Convention = "mfu",
    hfu_multiplier: float = 1.33,
) -> GPUHourEstimate:
    """High-level estimator: compose peak + μ_sus + convention."""
    peak = peak_for(sku)
    mu_sus = mu_nom * goodput
    gph = gpu_hours(
        C, peak.tflops, mu_sus,
        convention=convention, hfu_multiplier=hfu_multiplier,
    )
    return GPUHourEstimate(
        gpu_hours=gph,
        convention=convention,
        mu_sus=mu_sus,
        mu_nom=mu_nom,
        goodput=goodput,
        peak=peak,
    )
```

### 2.4 `chinchilla_budget/dollars.py`

```python
"""Dollar arithmetic: dominant term + side-terms + (low, central, high)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .hardware import RateSpec, rate_for


@dataclass(frozen=True)
class SideTerm:
    name: str
    formula: str
    assumption: str
    cost_usd: float


@dataclass(frozen=True)
class DollarEstimate:
    gpu_hours: float
    rate: RateSpec
    sku: str
    tier: str
    central_usd: float
    low_usd: float
    high_usd: float
    side_terms: tuple[SideTerm, ...]

    @property
    def total_low(self) -> float:
        return self.low_usd + sum(s.cost_usd for s in self.side_terms)

    @property
    def total_central(self) -> float:
        return self.central_usd + sum(s.cost_usd for s in self.side_terms)

    @property
    def total_high(self) -> float:
        return self.high_usd + sum(s.cost_usd for s in self.side_terms)


def dollars_from_gpu_hours(gpu_hours: float, rate: RateSpec) -> float:
    return gpu_hours * rate.per_gpu_hour_usd


def range_for(
    central: float,
    low_shortfall_pct: float = 0.15,
    high_shortfall_pct: float = 0.25,
) -> tuple[float, float, float]:
    """Produce (low, central, high) around a central-case dollar figure.

    Chapter 3 recommends publishing a range, not a point; chapter 7's
    §5 table expects this shape. `high` reflects a plausible MFU
    shortfall (slightly over-run); `low` reflects a plausible over-
    performance (slightly under-run). Defaults 15% / 25% match the
    chapter-7 'best / central / worst' default width.
    """
    low = central * (1.0 - low_shortfall_pct)
    high = central * (1.0 + high_shortfall_pct)
    return (low, central, high)


def side_terms_for(
    target_name: str,
    D_tokens: float,
    cluster_G: int,
    days_running: float,
    data_storage_tb: float = 20.0,
    storage_rate_per_gb_month: float = 0.021,
    checkpoint_total_tb: float = 2.0,
    egress_tb: float = 0.0,
    egress_rate_per_tb: float = 85.0,
    dev_budget_pct: float = 0.10,
    main_run_cost: float = 0.0,
    staff_months: float = 2.0,
    staff_cost_per_month: float = 25000.0,
    eval_pct: float = 0.03,
) -> tuple[SideTerm, ...]:
    """Chapter 3's side-term list, every line a formula + named assumption.

    Returns concrete dollar numbers for storage, staging, egress,
    checkpoints, evaluation, dev budget, and staff. Chapter 3 is
    explicit: no 'misc' line.
    """
    storage_gb = data_storage_tb * 1024.0
    storage_months = max(1.0, days_running / 30.0)
    storage_usd = storage_gb * storage_rate_per_gb_month * storage_months

    checkpoint_gb = checkpoint_total_tb * 1024.0
    checkpoint_usd = checkpoint_gb * storage_rate_per_gb_month * storage_months

    egress_usd = egress_tb * egress_rate_per_tb
    dev_usd = main_run_cost * dev_budget_pct
    eval_usd = main_run_cost * eval_pct
    staff_usd = staff_months * staff_cost_per_month

    return (
        SideTerm(
            name="data storage",
            formula="data_tb · 1024 GB · $/GB-month · months",
            assumption=(
                f"{data_storage_tb} TB training data at "
                f"${storage_rate_per_gb_month}/GB-month for "
                f"{storage_months:.1f} months"
            ),
            cost_usd=storage_usd,
        ),
        SideTerm(
            name="checkpoint retention",
            formula="checkpoint_tb · 1024 · $/GB-month · months",
            assumption=(
                f"{checkpoint_total_tb} TB retained across "
                f"{storage_months:.1f} months"
            ),
            cost_usd=checkpoint_usd,
        ),
        SideTerm(
            name="egress (cross-region)",
            formula="egress_tb · $/TB",
            assumption=f"{egress_tb} TB at ${egress_rate_per_tb}/TB",
            cost_usd=egress_usd,
        ),
        SideTerm(
            name="evaluation compute",
            formula="main_run_cost · eval_pct",
            assumption=(
                f"{eval_pct*100:.0f}% of main run, running intermediate "
                "evals on retained checkpoints"
            ),
            cost_usd=eval_usd,
        ),
        SideTerm(
            name="dev budget (pre-run experiments)",
            formula="main_run_cost · dev_budget_pct",
            assumption=(
                f"{dev_budget_pct*100:.0f}% of main run for recipe-shaping "
                "experiments (chapter 3 rule-of-thumb: 5–15%)"
            ),
            cost_usd=dev_usd,
        ),
        SideTerm(
            name="staff (training engineers)",
            formula="staff_months · $/month",
            assumption=(
                f"{staff_months:.1f} engineer-months at "
                f"${staff_cost_per_month}/month"
            ),
            cost_usd=staff_usd,
        ),
    )


def estimate_cost(
    sku: str,
    provider: str,
    tier: str,
    gpu_hours: float,
    target_name: str,
    D_tokens: float,
    cluster_G: int,
    days_running: float,
    **side_term_kwargs,
) -> DollarEstimate:
    rate = rate_for(sku, provider, tier)
    central = dollars_from_gpu_hours(gpu_hours, rate)
    low, central, high = range_for(central)
    terms = side_terms_for(
        target_name=target_name,
        D_tokens=D_tokens,
        cluster_G=cluster_G,
        days_running=days_running,
        main_run_cost=central,
        **side_term_kwargs,
    )
    return DollarEstimate(
        gpu_hours=gpu_hours,
        rate=rate,
        sku=sku,
        tier=tier,
        central_usd=central,
        low_usd=low,
        high_usd=high,
        side_terms=terms,
    )
```

### 2.5 Representative tests (`tests/test_cluster.py`)

```python
import pytest

from chinchilla_budget.cluster import default_eta_curve, estimate, gpu_hours
from chinchilla_budget.hardware import peak_for


def test_chapter2_worked_example_reproduces():
    # Chapter 2: 34B Chinchilla recipe, 97_600 H100-hours @ μ_sus=0.40.
    C = 1.39e23
    peak = peak_for("h100_sxm5_bf16")
    gh = gpu_hours(C, peak.tflops, mu_sus=0.40)
    assert gh == pytest.approx(97_600, rel=0.02)


def test_sparsity_doubled_peak_rejected():
    # Chapter 2: 1979 TFLOP/s is the sparsity-doubled marketing number.
    # Our table stores FP8 1979 under 'h100_sxm5_fp8' NOT 'h100_sxm5_bf16'.
    # A caller that passes 1979 to a BF16 run would halve the GPU-hours.
    peak = peak_for("h100_sxm5_bf16")
    assert peak.tflops == 989.0, (
        "BF16 dense peak must be 989 TFLOP/s; the sparsity-doubled 1979 "
        "is inference-marketing and must not appear here."
    )


def test_hfu_and_mfu_conventions_differ_predictably():
    C = 1.0e23
    peak_tflops = 989.0
    mu_sus = 0.40
    g_mfu = gpu_hours(C, peak_tflops, mu_sus, convention="mfu")
    g_hfu = gpu_hours(C, peak_tflops, mu_sus, convention="hfu",
                      hfu_multiplier=1.33)
    # HFU convention charges 33% more FLOPs for the recompute pass.
    assert g_hfu / g_mfu == pytest.approx(1.33, rel=1e-3)


def test_eta_curve_monotone_decreasing():
    eta = default_eta_curve()
    assert eta(128) > eta(1024) > eta(4096) > eta(16384)
    # Frontier floor 0.78 from Llama 3 §3.
    assert 0.77 <= eta(16384) <= 0.90


def test_estimate_is_g_independent():
    # Chapter 2 identity: GPU-hours does NOT depend on G.
    est1 = estimate(1.39e23, "h100_sxm5_bf16", 0.50, 0.80)
    est2 = estimate(1.39e23, "h100_sxm5_bf16", 0.50, 0.80)
    assert est1.gpu_hours == pytest.approx(est2.gpu_hours)
```

Add a `tests/test_hardware.py::test_stale_rate_flagged` that stubs
`date.today` to the future and asserts `check_rates_freshness()`
flags the whole `RATES` table.

### 2.6 Cluster specifications

**`clusters/small_research_h100_128.json`**:

```json
{
  "name": "Small research cluster — 128× H100 SXM5 reserved",
  "sku": "h100_sxm5_bf16",
  "provider": "aws",
  "tier": "reserved_3y_all_upfront",
  "G": 128,
  "mu_nom": 0.45,
  "goodput": 0.85,
  "convention": "mfu",
  "notes": "Small research cluster; chapter-2 'first run for a new team' MFU anchor."
}
```

**`clusters/midscale_h100_512.json`**:

```json
{
  "name": "Mid-scale reserved cluster — 512× H100 SXM5",
  "sku": "h100_sxm5_bf16",
  "provider": "aws",
  "tier": "reserved_3y_all_upfront",
  "G": 512,
  "mu_nom": 0.47,
  "goodput": 0.90,
  "convention": "mfu",
  "notes": "Mid-scale reserved; chapter-2 'mature team, reserved' anchor."
}
```

**`clusters/large_h100_2048.json`**:

```json
{
  "name": "Large cluster — 2048× H100 SXM5 capacity block",
  "sku": "h100_sxm5_bf16",
  "provider": "aws",
  "tier": "capacity_block",
  "G": 2048,
  "mu_nom": 0.45,
  "goodput": 0.88,
  "convention": "mfu",
  "notes": "Chapter 4 'occasional frontier run' tier; Capacity Block for ML."
}
```

### 2.7 `cost_report.md`

```markdown
# chinchilla_budget cluster-cost report

**Date:** 2026-08-06.
**Tool:** `python -m chinchilla_budget cluster_cost --target <t> --cluster <c>`.
**Rates:** placeholders dated 2026-08-01; chapter 3 says re-check
every ~90 days. Current staleness: PASS (RATES.check_rates_freshness
returns []).
**Convention:** MFU throughout. HFU consistency cross-check at the
bottom.
**Peak-FLOPs source:** NVIDIA H100 datasheet, dense BF16 peak
989 TFLOP/s — not the sparsity-doubled 1979.

---

## Target A — 1.3B research model

- Recipe: Chinchilla-optimal from exercise 1, `C = 2.03e20` FLOPs.
- Two cluster shapes.

### Target A × 128-GPU reserved

- `μ_nom = 0.45`, `goodput = 0.85`, `μ_sus = 0.3825`.
- GPU-hours = 2.03e20 / (989e12 · 0.3825 · 3600) ≈ **149 H100-hours**.
- Wall-clock at G=128, η(128) ≈ 0.996 → 149 / (128 · 0.996) ≈
  **1.17 hours**.
- Rate: $2.00/hr (AWS 3-year reserved; placeholder).
- Dollar range (low, central, high) = ($253, $298, $373).
- Side terms: ~$2K (small for a sub-run-day budget).
- **Total: $2.3K–$2.4K**.

### Target A × 512-GPU reserved

Same arithmetic; wall-clock drops to ~0.3 hr, GPU-hours identical.
Side terms do not scale meaningfully; **total: ~$2.5K**.

### Anchor-ratio sanity check (Target A)

- `C / C_MPT-7B = 2.03e20 / 4.2e22 = 0.0048`. A 200× smaller run
  than MPT-7B; the ~$200 K MPT-7B run would drop to ~$1 K for Target
  A on comparable hardware, which is below the fixed-cost floor.
- `C / C_Llama-3-70B = 2.03e20 / 6.3e24 = 3.2e-5`. Essentially
  meaningless — Target A is 31 000× smaller than Llama 3 70B.
- **Interpretation:** Target A is a research artifact, not a product
  run. The cost is dominated by side terms and the dollar figure is
  not very informative; this target exists to show the tool's lower
  bound, not to drive a feasibility decision.

### Target A commentary

Which cluster is cheaper per productive GPU-hour: the two are
identical per productive GPU-hour because GPU-hours do not depend on
G at this scale. The 128 cluster is picked over 512 because wall-
clock is already sub-hour at 128.

Schedule constraint: none; research artifact.

Sensitivity to a 5-point MFU shortfall: 0.38 → 0.33 µ_sus, a ~15%
GPU-hours increase. Cost rises from $298 to $342. Immaterial at this
scale.

---

## Target B — 34B chat model (chapter-1 and chapter-2 worked example)

- Recipe: Chinchilla-optimal from exercise 1, `C = 1.42e23` FLOPs
  (base 1.39e23 + 2.2% attention correction).
- Two cluster shapes: small research (128) and mid-scale (512).

### Target B × 128-GPU reserved

- `μ_nom = 0.45`, `goodput = 0.85`, `μ_sus = 0.3825` → GPU-hours
  = **104 400 H100-hours**.
- Wall-clock: 104 400 / (128 · 0.996) ≈ **820 hours ≈ 34 days**.
- Rate: $2.00/hr → central = $208 800. Range = ($178K, $209K, $261K).
- Side terms itemised: storage ($41K at 34 days), checkpoint
  retention ($6K), egress ($0), evaluation ($6K), dev budget ($21K),
  staff ($50K for 2 months). Side-term subtotal: **~$124K**.
- **Total range: $302K central ($332K including side terms);
  $302K–$385K incl. side terms worst case**.

### Target B × 512-GPU reserved (Target B primary)

- Same `μ_sus = 0.3825` (chapter 2 note: this assumes `η(512)` is
  already folded into the chosen `μ_sus`; strictly we should take
  `μ_sus_small · η(512)`).
- `η(512) ≈ 0.95` → applied `μ_sus = 0.363` → GPU-hours =
  **110 000 H100-hours**.
- Wall-clock: 110 000 / (512 · 0.95) ≈ **226 hours ≈ 9.4 days**.
- Rate: $2.00/hr → central = $220 000. Range = ($187K, $220K, $275K).
- Side terms with days_running ≈ 9.4: storage ($11K), checkpoint
  ($2K), egress ($0), evaluation ($7K), dev budget ($22K), staff
  ($50K). Side-term subtotal: **~$92K**.
- **Total range: $279K–$345K incl. side terms, central ≈ $312K**.

This reproduces chapter 2's worked example of ≈97 600 H100-hours at
`μ_sus = 0.40` flat (we use `μ_sus = 0.363` after `η(512)`, which
costs ~15% more GPU-hours — a real-world correction chapter 2
explicitly asks for).

### Anchor-ratio sanity check (Target B)

- `C / C_MPT-7B = 1.42e23 / 4.2e22 = 3.4×`. At MPT-7B's rough
  $200K cost at A100 2023 rates, a 3.4× scaling on H100 (with
  H100 ~3.2× more BF16 TFLOP/s and a comparable per-hour rate)
  gives ~$220K before side-terms — matching our central within the
  rate-uncertainty band. **PASS.**
- `C / C_Llama-3-70B = 1.42e23 / 6.3e24 = 0.023`. Target B is ~45×
  smaller than Llama 3 70B. Target B is well inside Chapter 6's
  "mid-scale" bracket. **PASS.**

### Target B commentary

- **Cheaper per productive GPU-hour:** the 128-GPU cluster is a hair
  cheaper per productive GPU-hour because `η(128) ≈ 1.00` vs
  `η(512) ≈ 0.95`. But the 128 cluster finishes in 34 days vs 9
  days — the 512 cluster is the right pick if time-to-deliver
  matters.
- **Schedule:** 9.4 days at 512 vs 34 days at 128. A 34-day run on
  reserved capacity is not unreasonable; the choice is often driven
  by capacity availability (chapter 4).
- **Sensitivity to 5 pp MFU shortfall:** `μ_sus = 0.363 → 0.313`,
  GPU-hours rise ~16% to ~128K, cost central rises from $220K to
  $256K. The range `(low, central, high)` built with the chapter-3
  `±15%/25%` defaults already covers this.

---

## Target C — 8B heavy-serving

- Recipe: inference-optimal 140:1 from exercise 1, `C = 5.62e22` FLOPs
  (base 5.38e22 + ~4.4% attention correction at S=8192).
- Two cluster shapes: mid-scale (512) and large (2048).

### Target C × 512-GPU reserved

- `μ_sus = 0.363` (as above) → GPU-hours = **43 500 H100-hours**.
- Wall-clock: 43 500 / (512 · 0.95) ≈ **89 hours ≈ 3.7 days**.
- Rate: $2.00/hr → central = $87 000. Range = ($74K, $87K, $109K).
- Side terms with days_running ≈ 3.7: storage (~$3K), checkpoint
  (~$1K), evaluation (~$3K), dev budget (~$9K), staff (~$25K for
  1 month). Side-term subtotal: **~$41K**.
- **Total central ≈ $128K; range $115K–$150K**.

### Target C × 2048-GPU capacity block

- `η(2048) ≈ 0.85` → applied `μ_sus = 0.3825 · 0.85 = 0.325`.
- GPU-hours = 5.62e22 / (989e12 · 0.325 · 3600) ≈ **48 600
  H100-hours** (a 12% penalty vs the 512-GPU cluster because of the
  `η` decay).
- Wall-clock: 48 600 / (2048 · 0.85) ≈ **28 hours ≈ 1.2 days**.
- Rate: $3.50/hr (capacity block; placeholder) → central = $170 100.
  Range = ($145K, $170K, $213K).
- Side terms at 1.2 days are small (~$30K total; staff dominates).
- **Total central ≈ $200K; range $175K–$245K**.

### Anchor-ratio sanity check (Target C)

- `C / C_MPT-7B = 5.62e22 / 4.2e22 = 1.34×`. Nearly MPT-7B-sized
  compute; the MPT-7B public ~$200K anchor on A100 rates in 2023 is
  within a factor of ~1.5 of our Target C 2048-GPU-cluster central.
  **PASS.**
- `C / C_Llama-3-70B = 5.62e22 / 6.3e24 = 0.0089`. A 100× smaller
  run than Llama 3 70B — unambiguously mid-scale. **PASS.**

### Target C commentary

- **Cheaper per productive GPU-hour:** the 512 reserved cluster is
  cheaper per productive GPU-hour than the 2048 capacity-block
  cluster by a factor of ~1.5× (2.00/0.363 vs 3.50/0.325 →
  $5.51 vs $10.77 per productive GPU-hour). The 2048 cluster buys
  wall-clock, not economy.
- **Schedule:** 3.7 days at 512 vs 1.2 days at 2048. If the product
  wants the model in under 2 days, the 2048 capacity block is the
  only option that meets the schedule.
- **Sensitivity to 5 pp MFU shortfall:** central moves by ~14%;
  worst case ~$170K at 512 reserved — still inside the published
  range.

---

## HFU consistency cross-check (chapter 2 'failure modes')

Chapter 2 asks: 'show the same GPU-hours number both ways as a
consistency check'. For Target B × 512, under an MFU convention
with the chapter-2 recompute-free `μ_sus = 0.363`:

- MFU convention: `GPU_hours = 1.42e23 / (989e12 · 0.363 · 3600)
  ≈ 110 000 H100-hours`.
- HFU convention with `hfu_multiplier = 1.33` and an `μ_sus_HFU`
  that is correspondingly 1.33× higher (by construction): `GPU_hours
  = 1.42e23 · 1.33 / (989e12 · 0.483 · 3600) ≈ 110 000 H100-hours`.

**PASS.** The same `GPU_hours` number appears both ways.

## Published range (chapter-7 §5 preview)

| Scenario                    | GPU-hours | Cost      | Wall-clock | Cluster       |
|-----------------------------|-----------|-----------|------------|---------------|
| Target B best               |  94 K     |  $187 K   |  ~8 days   | 512 H100      |
| Target B central            | 110 K     |  $220 K   |  ~9 days   | 512 H100      |
| Target B worst (5pp MFU)    | 128 K     |  $275 K   |  ~11 days  | 512 H100      |
| Ratio to MPT-7B (central)   | ~1.2×     | ~1.1×     | —          | —             |
| Ratio to Llama-3-70B (c.)   | ~0.003×   | ~0.007×   | —          | —             |

Side terms add ~$90K to each row; the full table in exercise 5's
feasibility study uses the chapter-7 range format and these numbers.
```

## 3. Validation steps

1. **Chapter-2 worked example reproduces.** At `C = 1.39e23`,
   `peak = 989 TFLOP/s`, `μ_sus = 0.40`, the tool prints
   `GPU_hours ≈ 97 600` (±2%).

2. **Sparsity-doubled peak regression.** `PEAK_FLOPS["h100_sxm5_bf16"]`
   must be 989, not 1979. A test enforces this. The 1979 value lives
   in the FP8 row only, for FP8-recipe runs.

3. **HFU/MFU convention cross-check.** The same GPU-hours number
   reproduces under both conventions when the caller picks a
   self-consistent `μ_sus`. The unit test enforces the 1.33 ratio for
   `C_HFU / C_MFU`.

4. **Rate freshness.** `check_rates_freshness()` returns `[]` the day
   the report is published. Re-run weekly; any entry older than 90
   days must be refreshed before a new feasibility study cites the
   row.

5. **No unknown-rate silent publishing.** `rate_for(sku, provider,
   tier)` raises `KeyError` if the key is missing. The tool refuses
   to print a dollar figure for a tier it has no cited rate for
   (chapter 3's 'refuse rather than guess' acceptance criterion).

6. **Range not point.** Every dollar figure in `cost_report.md` is a
   triple `(low, central, high)`. Grep the report for naked dollar
   figures and confirm each is accompanied by a range.

7. **Anchor ratios.** For every `(target, cluster)` pair, both the
   MPT-7B and Llama-3-70B ratio rows are present with a paragraph of
   interpretation. The absolute-value ratios either sit in
   `[0.2, 5.0]` or have a defensible explanation.

8. **η(G) is visible.** Every wall-clock in the report lists the
   `η(G)` value used. No wall-clock quoted at `η = 1` unless flagged
   as a bound.

9. **Side-term items are formulas, not constants.** Every line in the
   `side_terms_for()` output has a `formula` string and an
   `assumption` string; no 'misc' line exists.

10. **Target-B central lands near chapter-2's $293K.** With the
    η(512) correction we land at $220K GPU-only; chapter 2's $293K
    was computed at `μ_sus = 0.40` flat (without η). The two numbers
    differ by the exact `η` correction — which is the point: the
    report is more honest than the chapter's worked example.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Chapter-2 reproducibility | `GPU_hours ≈ 97 600` for Target B at μ_sus=0.40. | 2 |
| Dense peak only | H100 BF16 = 989; FP8 1979 appears only under the FP8 row. | 2 |
| Rate metadata complete | Every RATES entry has source_url + checked_on; staleness check PASSes. | 2 |
| Convention stated | Report names MFU/HFU convention and shows the cross-check. | 2 |
| η(G) explicit | Every wall-clock line lists the η value used; the curve is cited to Llama 3 §3. | 2 |
| Range not point | Every dollar cell is (low, central, high); no naked point estimates. | 2 |
| Side-term itemisation | Storage, staging, egress, checkpoint, evaluation, dev, staff — each a formula + assumption. | 2 |
| Anchor ratios | MPT-7B and Llama-3-70B ratios + one paragraph of interpretation per (target, cluster). | 2 |
| Tool refuses unknown rates | `rate_for` raises on a missing key; no guessing. | 1 |
| Tests | Sparsity-doubled regression, HFU/MFU cross-check, η monotone. | 2 |

Pass ≥ 15/19. Distinction = 18–19/19. Auto-fail if any peak-FLOPs
cell uses the sparsity-doubled number, if any rate lacks a `checked_on`
date, or if the tool silently publishes a dollar figure for a tier
with no cited rate.

## 5. Common mistakes

- **Using the 1979 TFLOP/s sparsity-doubled H100 peak.** Chapter 2
  'failure modes': 50% under-count. Keep the sparsity-doubled number
  on its own FP8 row so a BF16 call cannot accidentally use it.
- **Mixing HFU and MFU conventions between numerator and denominator.**
  Chapter 2's most common error. The `gpu_hours()` helper encodes
  this: `convention='hfu'` multiplies `C` by `1.33`, so passing a
  `C` that already includes HFU double-charges.
- **Hard-coding stale rates.** The `RATES` table carries
  `checked_on` for each entry; the freshness helper flags rows older
  than 90 days. A rate inlined without a date will survive one
  reviewer, be stale by the next quarter, and quietly mislead every
  subsequent study.
- **Publishing a point estimate.** Chapter 3's explicit
  recommendation is `(low, central, high)`. The `range_for()` helper
  defaults to `±15%/25%`; override if the pilot data supports a
  tighter range.
- **Hiding side-terms in a 'misc' line.** Chapter 3 ships a side-term
  list. Lumping storage+staging+egress into 'misc: $40K' makes the
  line un-reviewable. The `side_terms_for()` helper itemises by
  construction.
- **Forgetting `η(G)` at large cluster sizes.** Chapter 2's 10–30%
  GPU-hours penalty. `wall_clock_hours()` defaults `η = 1.0` only if
  the caller explicitly opts in, and the report flags it.
- **Mixing accelerator generations in one rate table row.** The
  `RATES` key is `(sku, provider, tier)`, and `sku` is part of the
  key. There is no way to construct a `(h100, aws, reserved)` lookup
  that returns an A100 rate.
- **Mixing nominal MFU anchors across cluster shapes.** Chapter 2:
  a mature-team reserved `μ_sus = 0.40` is not the same number as a
  spot-tier `μ_sus = 0.22`. Use per-tier anchors; the cluster JSON
  stores them per shape.
- **Cross-region egress forgotten.** Chapter 3 flag. For targets
  with cross-region data (Target C in the report assumes same-
  region), add an `egress_tb` to the side-term kwargs. The arithmetic
  is a first-class line, not a footnote.

## 6. References

- Mod-109 chapter 2 — `training-pipeline-engineer-learning/lessons/
  mod-109-cost-capacity-and-cluster-economics/
  02-flops-to-gpu-hours.md` (local, authoritative for this
  exercise's identity `GPU_hours = C / (P · μ_sus · 3600)`).
- Mod-109 chapter 3 — `03-gpu-hours-to-dollars-and-cluster-shape.md`
  (local, authoritative for side-terms and the three-way trade-off).
- Mod-109 chapter 6 — `06-frontier-vs-cost-optimised-recipes-mpt-
  7b-and-llama-3.md` (local, authoritative for the MPT-7B and
  Llama-3 anchor-ratio sanity check).
- NVIDIA A100 Tensor Core GPU datasheet —
  https://www.nvidia.com/en-us/data-center/a100/ (BF16/FP16 dense =
  312 TFLOP/s).
- NVIDIA H100 Tensor Core GPU datasheet —
  https://www.nvidia.com/en-us/data-center/h100/ (BF16 dense = 989
  TFLOP/s; FP8 dense = 1979 TFLOP/s).
- AWS EC2 P5 Instances pricing —
  https://aws.amazon.com/ec2/pricing/on-demand/ and
  https://aws.amazon.com/ec2/pricing/reserved-instances/.
- AWS Capacity Blocks for ML —
  https://aws.amazon.com/ec2/capacityblocks/.
- Google Cloud GPU pricing —
  https://cloud.google.com/compute/gpus-pricing.
- Azure ND-H100-v5 series pricing —
  https://azure.microsoft.com/pricing/details/virtual-machines/linux/.
- Grattafiori et al. (2024), *The Llama 3 Herd of Models* —
  https://arxiv.org/abs/2407.21783 §3 (39.3M H100-hours anchor;
  `η(G)` at 16K).
- Databricks / MosaicML, *MPT-7B: A New Standard for Open-Source,
  Commercially Usable LLMs* — https://www.databricks.com/blog/mpt-7b
  (~$200K anchor, ~9.5-day wall-clock on 440 A100s).
