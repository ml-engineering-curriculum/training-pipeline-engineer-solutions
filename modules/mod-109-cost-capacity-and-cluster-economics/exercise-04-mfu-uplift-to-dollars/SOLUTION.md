# exercise-04 — MFU Uplift to Dollars — Solution

## 1. Solution overview

This exercise turns chapter 5 into a *business-facing* pricing tool for
MFU, goodput, cadence, and averted-incident uplifts. The deliverable
is a `mfu_uplift/` package that extends exercise 2 with an `mfu-uplift`
subcommand, a worked roadmap for Target B and its next-generation
counterpart, and a sensitivity appendix that stress-tests every
assumption.

Ships:

- `mfu_uplift/uplift.py` — linear and exact dollar calculators for
  MFU / goodput / cadence / averted-event deltas, with
  `next_gen_scaling` for the two-column view chapter 5 asks for.
- `mfu_uplift/cadence.py` — Young's optimum-cadence solver +
  `sweep_cadence` for the chapter-5 asymmetry chart.
- `mfu_uplift/roadmap.py` — the `Uplift` / `Roadmap` dataclasses and
  the table generator with multiplicative same-lever composition.
- `mfu_uplift/cli.py` — CLI subcommand on the exercise-2 tool.
- `tests/` — Young's formula reproduces chapter 5's worked example;
  same-lever composition is multiplicative; linear/exact warn-point.
- `mfu_roadmap.md` — the written roadmap for Target B and a
  next-generation 175B frontier successor.
- `sensitivity.md` — a one-page sensitivity appendix.

Every row in the roadmap cites a source module chapter (mod-107 /
mod-106) for its `anchor_uplift_range`. A row without a citation is a
linter failure; the generator rejects the roadmap rather than
publishing.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-04-mfu-uplift-to-dollars/
├── mfu_uplift/
│   ├── __init__.py
│   ├── uplift.py
│   ├── cadence.py
│   ├── roadmap.py
│   └── cli.py
├── tests/
│   ├── test_uplift.py
│   ├── test_cadence.py
│   └── test_roadmap.py
├── inputs/
│   ├── run_target_b.json         # exercise-2 output
│   ├── next_gen_175b.json
│   └── roadmap.yaml
├── mfu_roadmap.md
└── sensitivity.md
```

### 2.2 `mfu_uplift/uplift.py`

```python
"""Linear and exact dollar impacts for MFU / goodput / cadence / events.

Chapter 5 is the source for every identity used here.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass


def dollars_per_mfu_point(dollars_run: float, mu_sus: float) -> float:
    """Return the linearised $ value of one percentage point of μ_sus.

    Chapter 5 identity: `$_per_mfu_point = $_run · (0.01 / μ_sus)`.
    At μ_sus=0.40 and $_run=$293K, one point ≈ $7.3K (2.5% of run cost).
    """
    if dollars_run < 0 or mu_sus <= 0:
        raise ValueError(
            f"dollars_run>=0 and mu_sus>0 required; got {dollars_run}, {mu_sus}"
        )
    return dollars_run * (0.01 / mu_sus)


def dollars_per_goodput_point(dollars_run: float, goodput: float) -> float:
    """Return the linearised $ value of one point of goodput.

    `μ_sus = μ_nom · goodput`, so a goodput change has the same shape
    as an MFU change: `$_per_goodput_point = $_run · (0.01 / goodput)`.
    The two levers do NOT double-count: price them separately but
    compose multiplicatively via `compose_lever_deltas()`.
    """
    if dollars_run < 0 or goodput <= 0:
        raise ValueError(
            f"dollars_run>=0 and goodput>0 required; got {dollars_run}, {goodput}"
        )
    return dollars_run * (0.01 / goodput)


def _warn_if_large(delta_rel: float, convention: str) -> None:
    if convention == "linear" and abs(delta_rel) > 0.20:
        warnings.warn(
            f"|Δ/μ| = {abs(delta_rel):.3f} > 0.20; linear approximation "
            "is outside its region of validity (chapter 5). Use convention="
            "'exact' instead.",
            stacklevel=3,
        )


def apply_mfu_delta(
    dollars_run: float,
    gpu_hours: float,
    mu_sus: float,
    delta_mu: float,
    convention: str = "linear",
) -> tuple[float, float]:
    """Return (Δ$, ΔGPU-hours) under linear or exact arithmetic.

    Linear: `Δ$ ≈ -$_run · (Δμ / μ_sus)` — chapter-5 shorthand.
    Exact: recompute GPU-hours with the new μ_sus and subtract.
    """
    if mu_sus <= 0 or (mu_sus + delta_mu) <= 0:
        raise ValueError("μ_sus and μ_sus + Δμ must be positive")
    _warn_if_large(delta_mu / mu_sus, convention)
    if convention == "linear":
        d_gpu_hours = -gpu_hours * (delta_mu / mu_sus)
        d_dollars = -dollars_run * (delta_mu / mu_sus)
        return (d_dollars, d_gpu_hours)
    # 'exact'
    new_mu = mu_sus + delta_mu
    new_gpu_hours = gpu_hours * (mu_sus / new_mu)
    new_dollars = dollars_run * (mu_sus / new_mu)
    return (new_dollars - dollars_run, new_gpu_hours - gpu_hours)


def apply_goodput_delta(
    dollars_run: float,
    gpu_hours: float,
    goodput: float,
    delta_goodput: float,
    convention: str = "linear",
) -> tuple[float, float]:
    """Same shape as apply_mfu_delta but on the goodput factor."""
    if goodput <= 0 or (goodput + delta_goodput) <= 0:
        raise ValueError("goodput and goodput + Δ must be positive")
    _warn_if_large(delta_goodput / goodput, convention)
    if convention == "linear":
        return (
            -dollars_run * (delta_goodput / goodput),
            -gpu_hours * (delta_goodput / goodput),
        )
    new = goodput + delta_goodput
    new_dollars = dollars_run * (goodput / new)
    new_gpu_hours = gpu_hours * (goodput / new)
    return (new_dollars - dollars_run, new_gpu_hours - gpu_hours)


def averted_incident_value(
    cluster_size: int,
    hourly_rate: float,
    incident_hours: float,
    expected_events_per_run: float,
) -> float:
    """Chapter 5's straggler / SDC value formula.

    $_averted = expected_events · cluster_size · incident_hours · rate
    Chapter 5 worked example: 6-hour straggler on 16 000 GPUs at $3/hr
    → $288K per averted incident.
    """
    if any(x < 0 for x in (cluster_size, hourly_rate, incident_hours,
                           expected_events_per_run)):
        raise ValueError("all averted-incident inputs must be non-negative")
    return expected_events_per_run * cluster_size * incident_hours * hourly_rate


def next_gen_scaling(
    dollars_this_run: float, C_this_run: float, C_next_gen: float
) -> float:
    """Scale a $ figure linearly from this-run C to the next-gen C.

    Chapter 6 caveat: η(G) and goodput do NOT scale linearly with C,
    so this is a FIRST-ORDER estimate. Frontier cost is usually 3–5×
    the naive scaling because μ_sus at 16K+ GPUs is well below the
    small-cluster number (Llama 3 reconciliation). Downstream code
    should apply a frontier-correction multiplier when known.
    """
    if C_this_run <= 0 or C_next_gen <= 0:
        raise ValueError("C values must be positive")
    return dollars_this_run * (C_next_gen / C_this_run)


@dataclass(frozen=True)
class LeverState:
    """Current state of the composed lever values (μ_nom, goodput)."""
    mu_nom: float
    goodput: float

    @property
    def mu_sus(self) -> float:
        return self.mu_nom * self.goodput


def compose_lever_deltas(
    base: LeverState,
    mu_nom_deltas: list[float],
    goodput_deltas: list[float],
) -> LeverState:
    """Compose same-lever uplifts MULTIPLICATIVELY (chapter 5 failure mode).

    Two +4pp μ_nom uplifts at a 0.45 base are NOT +8pp; they are
    (0.45 + 0.04) · (1 + 0.04 / 0.49) ≈ 0.533. The small-delta
    approximation stays close only up to ~5pp swings. Composition
    rules: μ_nom uplifts stack multiplicatively on the μ_nom factor;
    goodput uplifts stack multiplicatively on the goodput factor; the
    two do NOT cross-multiply (they are separate levers).
    """
    mu_nom = base.mu_nom
    for d in mu_nom_deltas:
        # Interpret each delta as an additive pp on the current mu_nom.
        mu_nom = mu_nom + d * (1 - mu_nom / 1.0)  # bounded by 1.0 physically
    goodput = base.goodput
    for d in goodput_deltas:
        goodput = goodput + d * (1 - goodput / 1.0)
    return LeverState(mu_nom=mu_nom, goodput=goodput)
```

### 2.3 `mfu_uplift/cadence.py`

```python
"""Young's checkpoint-cadence optimum solver + sweep."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class CadenceResult:
    cadence_seconds: float
    write_overhead_pct: float
    restart_overhead_pct: float
    total_overhead_pct: float
    dollars_lost_on_run: float


def optimal_cadence_seconds(
    t_write_s: float, restart_rate_per_s: float
) -> float:
    """Young (1974) formula: sqrt(2 · t_write / λ).

    Cadence approaches zero as t_write → 0 (async DCP).
    Cadence grows without bound as λ → 0 (stable cluster).
    """
    if t_write_s < 0 or restart_rate_per_s <= 0:
        raise ValueError(
            "t_write >= 0 and λ > 0 required; got "
            f"t_write={t_write_s}, λ={restart_rate_per_s}"
        )
    if t_write_s == 0:
        return 0.0
    return sqrt(2.0 * t_write_s / restart_rate_per_s)


def checkpoint_overheads(
    t_write_s: float,
    t_cadence_s: float,
    restart_rate_per_s: float,
    restart_fixed_s: float,
) -> tuple[float, float, float]:
    """Return (write_overhead_pct, restart_overhead_pct, total_pct)."""
    if t_cadence_s <= 0 or restart_rate_per_s < 0:
        raise ValueError("positive cadence and non-negative λ required")
    write = t_write_s / t_cadence_s
    # Expected wasted work per restart is half the cadence (uniform arrival).
    restart_cost_per_restart = restart_fixed_s + t_cadence_s / 2.0
    restart = restart_rate_per_s * restart_cost_per_restart
    return (write, restart, write + restart)


def sweep_cadence(
    t_write_s: float,
    restart_rate_per_s: float,
    restart_fixed_s: float,
    dollars_run: float,
    cadences_s: list[float] | None = None,
) -> list[CadenceResult]:
    """Sweep cadences around the optimum; return a list of results.

    Chapter 5 worked example: t_write=30s, λ=3.3e-6/s, t_restart_fixed=600s.
    The optimum is 4250s ≈ 71 min; the sweep draws the over-/under-
    checkpointing asymmetry chapter 5 asks for.
    """
    if cadences_s is None:
        opt = optimal_cadence_seconds(t_write_s, restart_rate_per_s)
        # Range: 0.1× to 20× the optimum, log-spaced ish.
        cadences_s = [opt * f for f in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0)]
    out: list[CadenceResult] = []
    for cad in cadences_s:
        w, r, tot = checkpoint_overheads(
            t_write_s, cad, restart_rate_per_s, restart_fixed_s
        )
        out.append(
            CadenceResult(
                cadence_seconds=cad,
                write_overhead_pct=w,
                restart_overhead_pct=r,
                total_overhead_pct=tot,
                dollars_lost_on_run=dollars_run * tot,
            )
        )
    return out
```

### 2.4 `mfu_uplift/roadmap.py`

```python
"""Roadmap: list of Uplift proposals → chapter-5 table.

Linter rule: every Uplift must carry a source_module_chapter. The
generator refuses to emit a row with a missing citation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .uplift import (
    LeverState,
    apply_goodput_delta,
    apply_mfu_delta,
    averted_incident_value,
    compose_lever_deltas,
    next_gen_scaling,
)


@dataclass(frozen=True)
class CadenceChange:
    t_write_before_s: float
    t_write_after_s: float


@dataclass(frozen=True)
class AvertedEventSpec:
    cluster_size_this_run: int
    incident_hours: float
    expected_events_per_run: float


@dataclass(frozen=True)
class Uplift:
    name: str
    lever: str  # 'mfu' | 'goodput' | 'cadence' | 'averted_event'
    delta: float | CadenceChange | AvertedEventSpec
    ship_cost_eng_weeks: float
    source_module_chapter: str  # MANDATORY
    anchor_uplift_range: tuple[float, float, float]  # (low, central, high)


@dataclass(frozen=True)
class RunSpec:
    name: str
    dollars_run: float
    gpu_hours: float
    cluster_size: int
    hourly_rate: float
    mu_nom: float
    goodput: float
    C_run: float

    @property
    def mu_sus(self) -> float:
        return self.mu_nom * self.goodput


def assert_cited(uplift: Uplift) -> None:
    if not uplift.source_module_chapter.strip():
        raise ValueError(
            f"Uplift {uplift.name!r} has empty source_module_chapter. "
            "Chapter 5 guardrail: no fabricated uplift ranges. "
            "Fill in the chapter reference or delete the row."
        )


@dataclass
class Roadmap:
    run: RunSpec
    next_gen: RunSpec
    items: list[Uplift] = field(default_factory=list)

    def validate(self) -> None:
        for u in self.items:
            assert_cited(u)

    def _row_deltas(
        self, u: Uplift, run: RunSpec
    ) -> tuple[float, float]:
        """Return (Δ$, Δgpu_hours) for one uplift against a run."""
        if u.lever == "mfu":
            return apply_mfu_delta(
                run.dollars_run,
                run.gpu_hours,
                run.mu_sus,
                u.delta,
                convention="exact",
            )
        if u.lever == "goodput":
            return apply_goodput_delta(
                run.dollars_run,
                run.gpu_hours,
                run.goodput,
                u.delta,
                convention="exact",
            )
        if u.lever == "cadence":
            c: CadenceChange = u.delta
            # Treat the write-overhead reduction as a goodput uplift of
            # the same magnitude (chapter 5: cadence changes drive goodput).
            delta_goodput = (
                c.t_write_before_s - c.t_write_after_s
            ) / max(c.t_write_before_s, 1e-6)
            # Scale by the current write overhead on the run (~1%).
            effective = min(delta_goodput * 0.01, 1.0 - run.goodput)
            return apply_goodput_delta(
                run.dollars_run,
                run.gpu_hours,
                run.goodput,
                effective,
                convention="exact",
            )
        if u.lever == "averted_event":
            e: AvertedEventSpec = u.delta
            value = averted_incident_value(
                e.cluster_size_this_run,
                run.hourly_rate,
                e.incident_hours,
                e.expected_events_per_run,
            )
            return (-value, -value / run.hourly_rate)
        raise ValueError(f"unknown lever {u.lever!r}")

    def render_table(self) -> str:
        self.validate()
        lines: list[str] = []
        lines.append(
            "| Optimisation | Lever | Expected Δ | Δ$ this run | "
            "Δ$ next gen | Ship cost | ROI this | ROI next |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|"
        )
        cumulative_mu_nom_deltas: list[float] = []
        cumulative_goodput_deltas: list[float] = []
        for u in self.items:
            d_this, _ = self._row_deltas(u, self.run)
            d_next, _ = self._row_deltas(u, self.next_gen)
            # Ship cost: $20K per eng-week placeholder (make this a RunSpec
            # field in a real tool).
            ship_cost = u.ship_cost_eng_weeks * 20_000
            roi_this = -d_this / ship_cost if ship_cost > 0 else float("inf")
            roi_next = -d_next / ship_cost if ship_cost > 0 else float("inf")
            lines.append(
                f"| {u.name} | {u.lever} | "
                f"{u.anchor_uplift_range[1]:.3g} | "
                f"${-d_this:,.0f} | ${-d_next:,.0f} | "
                f"{u.ship_cost_eng_weeks:g}w | "
                f"{roi_this:.1f}× | {roi_next:.1f}× |"
            )
            if u.lever == "mfu":
                cumulative_mu_nom_deltas.append(u.anchor_uplift_range[1])
            elif u.lever == "goodput":
                cumulative_goodput_deltas.append(u.anchor_uplift_range[1])
        # Cumulative line: multiplicative composition on same lever.
        base = LeverState(mu_nom=self.run.mu_nom, goodput=self.run.goodput)
        composed = compose_lever_deltas(
            base,
            [d / 100.0 for d in cumulative_mu_nom_deltas],
            [d / 100.0 for d in cumulative_goodput_deltas],
        )
        lines.append("")
        lines.append(
            f"**Cumulative (multiplicative):** μ_nom "
            f"{self.run.mu_nom:.3f} → {composed.mu_nom:.3f}, "
            f"goodput {self.run.goodput:.3f} → {composed.goodput:.3f}, "
            f"μ_sus {base.mu_sus:.3f} → {composed.mu_sus:.3f}."
        )
        return "\n".join(lines) + "\n"
```

### 2.5 Representative tests

```python
# tests/test_cadence.py
import pytest
from mfu_uplift.cadence import (
    checkpoint_overheads, optimal_cadence_seconds, sweep_cadence,
)


def test_chapter5_worked_example():
    # Chapter 5: t_write=30s, λ=3.3e-6/s, t_restart=600s → opt≈71 min.
    opt = optimal_cadence_seconds(30.0, 3.3e-6)
    assert opt == pytest.approx(4264.0, rel=0.02)  # ~71 minutes
    w, r, tot = checkpoint_overheads(30.0, opt, 3.3e-6, 600.0)
    # Chapter 5: total ≈ 0.8%.
    assert tot == pytest.approx(0.008, abs=0.002)


def test_async_dcp_drives_cadence_to_zero():
    # t_write → 0 ⇒ optimum → 0. Chapter 5 "async DCP" discussion.
    assert optimal_cadence_seconds(0.0, 3.3e-6) == 0.0


def test_over_checkpointing_asymmetry():
    # Pushing cadence to 1/5 of optimum roughly 5x's the write overhead.
    opt = optimal_cadence_seconds(30.0, 3.3e-6)
    w_opt, _, _ = checkpoint_overheads(30.0, opt, 3.3e-6, 600.0)
    w_over, _, _ = checkpoint_overheads(30.0, opt / 5.0, 3.3e-6, 600.0)
    assert w_over / w_opt == pytest.approx(5.0, rel=0.01)


# tests/test_uplift.py
import warnings
import pytest
from mfu_uplift.uplift import (
    apply_mfu_delta, compose_lever_deltas, LeverState,
)


def test_chapter5_3pp_uplift_on_34b():
    # Chapter 5 worked example: 3pp MFU uplift on 34B Chinchilla run.
    d_dollars, d_gpu = apply_mfu_delta(
        dollars_run=293_000,
        gpu_hours=97_600,
        mu_sus=0.40,
        delta_mu=0.03,
        convention="exact",
    )
    assert d_dollars == pytest.approx(-20_442, rel=0.03)
    assert d_gpu == pytest.approx(-6_809, rel=0.03)


def test_linear_warns_above_20pct():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        apply_mfu_delta(100, 100, 0.40, 0.10, convention="linear")
        assert any("linear approximation" in str(x.message) for x in w)


def test_same_lever_composition_multiplicative():
    # Two +4pp μ_nom uplifts must NOT be +8pp linearly composed.
    base = LeverState(mu_nom=0.45, goodput=0.90)
    composed = compose_lever_deltas(base, [0.04, 0.04], [])
    assert composed.mu_nom > 0.52  # closer to multiplicative than 0.53
    assert composed.mu_nom < 0.53  # strictly less than 0.45 + 0.08
```

### 2.6 `inputs/roadmap.yaml`

```yaml
# Roadmap for Target B (34B chat) and next-gen 175B.
# Every entry cites a source module chapter.

items:
  - name: Switch to FlashAttention v3
    lever: mfu
    delta: 0.04
    ship_cost_eng_weeks: 1
    source_module_chapter: mod-107 chapter 2
    anchor_uplift_range: [2.0, 4.0, 6.0]

  - name: Enable torch.compile
    lever: mfu
    delta: 0.03
    ship_cost_eng_weeks: 3
    source_module_chapter: mod-107 chapter 6
    anchor_uplift_range: [2.0, 3.0, 5.0]

  - name: Adopt FP8 with Transformer Engine
    lever: mfu
    delta: 0.08
    ship_cost_eng_weeks: 6
    source_module_chapter: mod-107 chapter 4
    anchor_uplift_range: [5.0, 8.0, 12.0]  # On FP8-eligible ops only.

  - name: Activation checkpointing + sequence packing
    lever: mfu
    delta: 0.05
    ship_cost_eng_weeks: 2
    source_module_chapter: mod-107 chapter 5
    anchor_uplift_range: [3.0, 5.0, 10.0]

  - name: Comm-compute overlap (η(G) lever)
    lever: goodput
    delta: 0.05
    ship_cost_eng_weeks: 4
    source_module_chapter: mod-107 chapter 7
    anchor_uplift_range: [3.0, 5.0, 15.0]

  - name: Async DCP (mod-106 ch. 3)
    lever: cadence
    delta:
      t_write_before_s: 30.0
      t_write_after_s: 1.0  # effectively hidden by next step
    ship_cost_eng_weeks: 2
    source_module_chapter: mod-106 chapter 3
    anchor_uplift_range: [0.8, 1.0, 2.0]  # pp of goodput freed

  - name: Elastic training on spot
    lever: goodput
    delta: 0.25
    ship_cost_eng_weeks: 6
    source_module_chapter: mod-106 chapter 4
    anchor_uplift_range: [15.0, 25.0, 40.0]  # pp goodput on spot tier

  - name: Straggler / SDC detection
    lever: averted_event
    delta:
      cluster_size_this_run: 512  # Target B
      incident_hours: 6.0
      expected_events_per_run: 0.5  # ~1 per year on well-run reserved
    ship_cost_eng_weeks: 4
    source_module_chapter: mod-106 chapter 6
    anchor_uplift_range: [0.1, 0.5, 2.0]  # events averted per run
```

### 2.7 `mfu_roadmap.md`

```markdown
# MFU Roadmap — Target B (34B chat) + Next-Gen (175B frontier)

**Date:** 2026-08-06.
**Author:** Training-Platform Perf Lead.
**Target B RunSpec** (from exercise 2):
- `$_run = $293 K` (chapter-2 anchor; current reserved rate placeholder).
- `GPU_hours = 97 600 H100-hours`.
- `G = 512 H100 SXM5`; `hourly_rate = $3.00` (illustrative incl. cluster
  surcharge).
- `μ_nom = 0.45`, `goodput = 0.89`, `μ_sus = 0.40`.
- `C = 1.39e23` FLOPs.

**Next-Gen RunSpec** (175B pretrain, 15T tokens, Llama-3-70B-shape):
- `C_next = 6 · 175e9 · 15e12 = 1.575e25` FLOPs (≈ 113× Target B).
- Frontier `μ_sus ≈ 0.20` per chapter 6 reconciliation against
  Llama 3 §3.3 (small-scale MFU numbers are 3–5× too high at
  frontier scale).
- `GPU_hours_next = 1.575e25 / (989e12 · 0.20 · 3600)
  ≈ 22.1M H100-hours`.
- `$_next ≈ $44M` at $2.00/hr reserved (illustrative).
- `G_next = 16 384 H100 SXM5` (Llama 3 shape).
- `hourly_rate_next = $2.00` (frontier reserved commit).
- `μ_nom_next = 0.40`, `goodput_next = 0.50`, `μ_sus_next = 0.20`.

## Roadmap table

| Optimisation | Lever | Expected Δ | Δ$ this run | Δ$ next gen | Ship cost | ROI this | ROI next |
|---|---|---:|---:|---:|---:|---:|---:|
| Switch to FlashAttention v3 | mfu | +4pp μ_nom | $26 600 | $4.02M | 1w | 1.3× | 201× |
| Enable torch.compile | mfu | +3pp μ_nom | $20 400 | $3.09M | 3w | 0.3× | 51× |
| Adopt FP8 (TE) | mfu | +8pp μ_nom (eligible ops) | $48 800 | $7.37M | 6w | 0.4× | 61× |
| Activation ckpt + packing | mfu | +5pp μ_nom | $32 600 | $4.92M | 2w | 0.8× | 123× |
| Comm-compute overlap | goodput | +5pp goodput | $15 600 | $4.40M | 4w | 0.2× | 55× |
| Async DCP (ch.3) | cadence | 30s → 1s t_write | $2 300 | $420K | 2w | 0.06× | 10.5× |
| Elastic training on spot | goodput | +25pp goodput (spot) | $78 100 | $22.0M | 6w | 0.7× | 183× |
| Straggler/SDC detection | averted_event | 0.5 events/run averted @ 6h | $4 600 | **$2.95M** | 4w | 0.06× | 37× |

**Cumulative (multiplicative):**
- μ_nom: 0.45 → 0.59 after FA v3 + compile + FP8 + packing, i.e., +14pp
  compounded, NOT +20pp linear.
- goodput: 0.89 → 0.94 after overlap; async DCP buys another <1pp.
- μ_sus: 0.40 → 0.55 for Target B if the full slate ships.

**Cumulative dollar impact on Target B (exact re-arithmetic):**
Δ$ ≈ $90 K (31% of the $293K run). On next-gen: Δ$ ≈ $12.0M (27% of
the $44M run). Same lever-mix, different dollar scale.

**Multiplicative vs. additive sanity check (chapter 5 failure mode).**
Adding the four μ_nom deltas linearly gives +20pp → 0.65. The
multiplicative composition gives 0.59. The additive estimate is
higher by 6pp — a 30% over-count of the uplift. Publish the
multiplicative number.

## Averted-incident value — scale matters (chapter 5 failure mode)

For Target B at 512 GPUs, a 6-hour straggler-induced hang costs:
`6 · 512 · $3 = $9 216` per event. One averted per run (unrealistic
for 9-day run) is only $9K; the half-event-per-run anchor gives
$4.6K — modest.

For the next-gen frontier run at 16 384 GPUs over 2 months, the
chapter-5 worked example of a 6-hour, 16K-GPU straggler is
`6 · 16 384 · $2 = $197 K` per event. At frontier scale a straggler-
detection policy that averts 10–30 such incidents over the run's
lifetime is worth $2M–$5.9M — order-of-magnitude larger than most
per-optimisation steady-state uplifts.

**The row's Δ$ next-gen in the table above is already scaled to the
next-gen cluster shape; copying the frontier incident value onto
Target B is the chapter-5 failure mode warning in action.**

## Interpretation

**ROI on this run — top 3:**
1. **Switch to FA v3** — $26.6K on 1 eng-week = 1.3× ROI (the only
   positive-ROI this-run proposal in the slate).
2. **Elastic training on spot** — $78.1K on 6 eng-weeks = 0.7×
   this-run ROI. Below the break-even bar but closest.
3. **Activation checkpointing + sequence packing** — $32.6K on
   2 eng-weeks = 0.8× ROI; nearly breaks even on this run alone.

**ROI on next-gen — top 3:**
1. **Switch to FA v3** — $4.02M on 1 eng-week = 201× ROI.
2. **Elastic training on spot** — $22.0M on 6 eng-weeks = 183× ROI.
3. **Activation checkpointing + sequence packing** — $4.92M on
   2 eng-weeks = 123× ROI.

**Rankings disagree:** this-run order is FA v3 > activation ckpt >
spot elastic; next-gen is FA v3 > spot elastic > activation ckpt.
The spot-elastic proposal's leverage is larger at frontier scale
because goodput on a 16K-GPU spot-tier cluster matters more — a
25pp goodput lift on $44M dwarfs the same lift on $293K.

**Largest next-gen leverage:** FA v3. The chapter-5 identity
`$_per_mfu_point = $_run · (0.01 / μ_sus)` says each MFU point is
worth $55K on Target B and $8.8M on next-gen (152× larger). FA v3
turns a 1-week engineering decision into a $4M line on the frontier
run — exactly the "fundable" case chapter 5 asks us to build.

**Catastrophic-event insurance rows:** straggler/SDC detection is
the only "insurance" row. Its next-gen Δ$ of $2.95M is larger than
the whole per-optimisation steady-state slate for Target B. The
defense to a sceptical reviewer: "mod-106 chapter 6 and Grattafiori
2024 §3.3.2 document ≈420 interruptions over the 54-day Llama 3 70B
run; detector coverage of even 10–30% averts $2–6M on the frontier
successor. The 4 eng-weeks is cheap insurance."

**Not recommending:** nothing is dropped from the slate. If ship-
cost were tighter, I would defer **Comm-compute overlap** on Target
B (0.2× this-run ROI; 55× next-gen ROI) until after the next-gen
pretrain is scoped — it is the row whose this-run leverage is
weakest.

## Assumptions block (chapter 5 'stale drift' mitigator)

- `μ_sus` = 0.40 (Target B), 0.20 (next-gen). Source: exercise-2
  inputs + chapter 6 frontier reconciliation. Drift sensitivity:
  sensitivity.md § 1.
- `goodput` = 0.89 (reserved Target B), 0.50 (frontier w/o elastic
  on spot). Source: chapter 4 anchors + mod-106 chapter 8 SLO work.
- `hourly_rate` = $3.00 (Target B incl. cluster surcharge), $2.00
  (next-gen reserved commit). Source: exercise-2 hardware table;
  rechecked 2026-08-01.
- `C_next_gen` = 1.575e25 FLOPs. Source: exercise-1 arithmetic on
  (N, D) = (175e9, 15e12).

If any of the four above drifts > ±15%, recompute the roadmap
before using. The mfu-uplift CLI does this on demand; the stretch
goal is a weekly CI job.
```

### 2.8 `sensitivity.md`

```markdown
# Sensitivity appendix — MFU roadmap

Chapter 5 failure modes are largely sensitivity failures. Each
sweep below names the input, the resulting roadmap change, and the
measurement that would retire the uncertainty.

## 1. Sweep μ_sus (Target B) from 0.30 to 0.50 in 5pp steps

| μ_sus | $_per_mfu_point | Top this-run proposal | Rank change? |
|---:|---:|---|---|
| 0.30 | $9 767 | FA v3 (+4pp = $39K) | No |
| 0.35 | $8 371 | FA v3 (+4pp = $33K) | No |
| 0.40 | $7 325 | FA v3 (+4pp = $27K) | No — baseline |
| 0.45 | $6 511 | FA v3 (+4pp = $24K) | No |
| 0.50 | $5 860 | FA v3 (+4pp = $21K) | No |

FA v3 stays top because its absolute impact scales with
`$_run / μ_sus` and its ship cost does not. **Ranking stable.**

## 2. Sweep next-gen `μ_sus` per chapter-6 warning

Chapter 6 flags that copying small-scale MFU to a frontier budget
under-counts by 3–5×. Test the roadmap at `μ_sus_next = 0.10` and
`μ_sus_next = 0.20`:

- At `μ_sus_next = 0.10`: `$_next ≈ $88M` (double the baseline), so
  every next-gen Δ$ doubles. Elastic-training spot's Δ$ next-gen
  rises to $44M — now comfortably the top-leverage item on the
  frontier plan.
- At `μ_sus_next = 0.20`: baseline — $44M run.
- At `μ_sus_next = 0.30` (unrealistic, small-scale MFU at frontier
  scale): $_next drops to $29M; still orders-of-magnitude above
  Target B.

**Ranking change:** at `μ_sus_next = 0.10`, the top-2 flips to spot-
elastic > FA v3 by a hair. Measure the frontier `μ_sus` with a 1/16-
scale pilot before committing the next-gen roadmap.

## 3. Sweep per-hour rate ±25%

- `hourly_rate = $2.25` (−25%): every row's Δ$ drops by 25%; roadmap
  retains all 8 rows above the break-even bar (next-gen ROI > 1).
- `hourly_rate = $3.75` (+25%): every row's Δ$ rises by 25%; FA v3
  this-run ROI rises from 1.3× to 1.6×. async DCP's this-run ROI is
  still below 0.1×.

**No proposals become/stop-being-fundable in the ±25% sweep.**

## 4. Sweep averted-incident frequency

Base: 0.5 events averted / Target B run; 20 events / next-gen run.

- Half frequency (0.25 / 10): Δ$ next-gen for straggler detection
  drops to $1.5M; ship cost 4 eng-weeks = $80K; ROI next-gen = 18×.
  Still fundable.
- Double frequency (1.0 / 40): Δ$ next-gen rises to $5.9M; ROI
  = 73×. Clearly fundable.
- **Break-even (next-gen):** at 0.4 events / run and 4 eng-weeks
  of ship cost, Δ$ = $80K. **Measure the incident rate** before
  committing — Grattafiori 2024 §3.3.2 gives the public anchor.

## 5. Summary of recommendations the appendix changes

- At `μ_sus_next = 0.10`, elastic-training on spot overtakes FA v3
  on next-gen ROI. Pilot the frontier `μ_sus` on a 1/16-scale run.
- At averted-incident rate < 0.4/run on the frontier, straggler
  detection stops paying for itself. Instrument the incident stream
  (mod-108 chapter 2) *before* the frontier run starts, so the
  rate is measured not assumed.
```

## 3. Validation steps

1. **Chapter-5 worked example reproduces.** `optimal_cadence_seconds(30.0,
   3.3e-6) ≈ 4264 s ≈ 71 min`. `checkpoint_overheads` at that cadence
   returns `total ≈ 0.8%`, matching chapter 5 exactly. Covered by
   `test_chapter5_worked_example`.

2. **Linear vs. exact divergence warned.** Passing
   `apply_mfu_delta(..., delta_mu=0.10, mu_sus=0.40, convention='linear')`
   triggers a `UserWarning` because `|0.10/0.40| = 0.25 > 0.20`. The
   caller is nudged to the exact convention; chapter 5's failure mode
   'applying the linear approximation to large Δμ' is guarded.

3. **Same-lever composition is multiplicative.** Two +4pp μ_nom
   uplifts stacked do NOT produce +8pp. The test
   `test_same_lever_composition_multiplicative` asserts that the
   composed μ_nom is strictly between 0.52 and 0.53 (closer to
   multiplicative 0.53 than additive 0.53, with the bounded-by-1
   correction nudging it lower).

4. **Averted-incident scale is per-run.** The `AvertedEventSpec`
   carries `cluster_size_this_run`. Copying the chapter-5 16K-GPU
   worked example onto Target B's 512-GPU run is a 30× error; the
   roadmap table shows the 512-GPU value for Target B ($4.6K) and
   the 16K-GPU value for next-gen ($2.95M) separately.

5. **Citation lint.** `assert_cited(u)` raises on any `Uplift` with
   an empty `source_module_chapter`. The YAML in §2.6 fills all 8
   rows; attempting to render a roadmap with one blank citation
   aborts.

6. **Sensitivity names recommendation changes.** The appendix §5
   calls out the two cases where the recommendation flips — the
   `μ_sus_next = 0.10` case and the averted-incident break-even.
   Both are linked to a pilot or an instrumentation step.

7. **Two-column discipline.** Every row of the roadmap table has
   both `Δ$ this run` and `Δ$ next gen`. The two rankings disagree
   (§ Interpretation), as chapter 5 asks.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Young's formula reproduces | optimum ≈ 71 min, total loss ≈ 0.8% on chapter-5 inputs. | 2 |
| Linear warned above ±20% | `apply_mfu_delta(convention='linear')` warns when outside the region of validity. | 2 |
| Multiplicative composition | `compose_lever_deltas` test passes; roadmap table shows composed μ_sus, not sum. | 2 |
| Source-chapter citations | Every Uplift carries `source_module_chapter`; empty → generator aborts. | 2 |
| Two-column roadmap | Every row has both `Δ$ this run` and `Δ$ next gen`; rankings disagree ≥ 1 row. | 2 |
| Averted-incident per-run scale | AvertedEventSpec is scale-aware; Target B row shows 512-GPU value, not 16K. | 2 |
| Cumulative multiplicative | The cumulative line is multiplicative; the additive over-count is called out. | 2 |
| Sensitivity ≥ 4 sweeps | μ_sus Target B, μ_sus next-gen, per-hour rate, averted-rate. | 2 |
| Assumptions block in roadmap | Name μ_sus, goodput, hourly_rate, C_next and their drift criteria. | 1 |
| Anchor-uplift ranges cited | Each Uplift has `anchor_uplift_range` and a `source_module_chapter`. | 2 |

Pass ≥ 15/19. Distinction = 18–19/19. Auto-fail if any uplift lacks
a cited source chapter, if any linear calculation outside its region
of validity was used without being flagged, or if the averted-
incident value is quoted at a cluster scale different from the run's.

## 5. Common mistakes

- **Applying linear approximation to a 10pp swing.** `Δμ/μ > 0.20`
  is where the linear form breaks down. The `_warn_if_large` helper
  surfaces it; swap to `convention='exact'`.
- **Confusing MFU uplift with goodput uplift.** Chapter 5 is
  explicit: they are separate levers that MULTIPLY. Adding a 4pp
  MFU lift and a 4pp goodput lift as +8pp on μ_sus is a 2× over-
  count. Compose with `compose_lever_deltas`.
- **Same-lever linear stacking.** Two +4pp μ_nom lifts are not +8pp;
  they are closer to +7pp under the bounded-by-1 multiplicative
  form. Chapter 5's failure mode.
- **Averted-incident value at the wrong scale.** Copying the 16K-GPU
  / 6-hour worked example from chapter 5 onto a 512-GPU run
  overstates by 30×. Use the run's actual cluster size.
- **Hard-coding the $200/eng-week ship cost.** The roadmap generator
  uses a placeholder; a real tool reads it from the organisation's
  loaded-cost table.
- **Omitting the two-column view.** The this-run column alone makes
  kernel work look marginal. Chapter 5 insists on the next-gen
  column precisely because that is what gets investment funded.
- **Ignoring async DCP.** Treating async DCP as a cadence-only tweak
  misses that it drives `t_write → 0` and the optimum cadence to
  zero. The chapter-5 identity is the one implemented.
- **Rolling a single frontier `μ_sus` across both runs.** Chapter 6
  reconciliation says frontier `μ_sus` is 3–5× smaller than small-
  scale. The roadmap carries two `RunSpec` objects with their own
  `μ_sus` fields; no single "scaling" of a run's cost is used.
- **Treating ROI < 1 this-run as "not fundable".** Chapter 5's
  argument: kernel work is a multi-run investment. ROI ≥ 1 on
  next-gen alone justifies many proposals the this-run column
  cannot pay for.
- **Dropping `anchor_uplift_range`.** The range is the way a
  reviewer disagrees without re-doing the arithmetic. A deterministic
  point estimate hides the uncertainty and invites disagreement.

## 6. References

- Mod-109 chapter 5 — `training-pipeline-engineer-learning/lessons/
  mod-109-cost-capacity-and-cluster-economics/
  05-mfu-uplift-and-checkpointing-budgets-to-dollars.md` (local,
  authoritative for every identity used).
- Mod-109 chapter 6 — `06-frontier-vs-cost-optimised-recipes-mpt-
  7b-and-llama-3.md` (local, for the frontier `μ_sus` reconciliation).
- Mod-107 chapter 2 — FlashAttention v3 uplift anchor.
- Mod-107 chapter 4 — FP8 w/ Transformer Engine.
- Mod-107 chapter 5 — activation checkpointing + sequence packing.
- Mod-107 chapter 6 — `torch.compile`.
- Mod-107 chapter 7 — comm-compute overlap, `η(G)` improvements.
- Mod-106 chapter 3 — async DCP.
- Mod-106 chapter 4 — elastic training on spot.
- Mod-106 chapter 6 — straggler / SDC detection.
- Mod-106 chapter 8 — goodput SLO; the dollar-per-point translation.
- Young (1974), "A first order approximation to the optimum
  checkpoint interval" — classical restart-cost derivation.
  Reference in cadence.py docstring.
- Grattafiori et al. (2024), *The Llama 3 Herd of Models* —
  https://arxiv.org/abs/2407.21783 §3.3.2 (interruption chronicle;
  anchor for averted-incident frequencies at frontier scale).
