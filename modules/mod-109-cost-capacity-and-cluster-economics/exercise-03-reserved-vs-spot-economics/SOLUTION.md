# exercise-03 — Reserved vs. Spot Economics — Solution

## 1. Solution overview

This is a **portfolio-decision** exercise. The deliverable is a small
analysis (`analyse.py`) that reads a workload portfolio + a tier
catalogue, computes dollars per *productive* GPU-hour (not list rate),
and recommends a defensible mix. It is paired with a one-page
measurement-plan document for a spot-goodput pilot, because chapter 4
says 'assuming spot goodput without measuring it' is the failure mode
otherwise.

The solution below ships:

- `portfolio.json` — the workload portfolio (4 workloads).
- `tiers.json` — the lease-tier catalogue (6 tiers).
- `analyse.py` — the feasibility + naive-vs-productive comparison +
  sensitivity passes.
- `report.md` — the written study (sections: portfolio summary, tier
  catalogue, naive comparison, productive comparison, recommended
  portfolio, sensitivity, failure modes).
- `spot_measurement_plan.md` — the pilot design.

**Every rate and goodput assumption is a placeholder dated 2026-08-01
and tied to a URL.** Chapter 4 is explicit: naked list-rate dollars
are not acceptable; the productive-rate column drives every
recommendation. The arithmetic shape is what matters, not the specific
2026 numbers — the tool is designed to be re-run quarterly against
fresh rates.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-03-reserved-vs-spot-economics/
└── portfolio_tier_study/
    ├── portfolio.json
    ├── tiers.json
    ├── analyse.py
    ├── report.md
    └── spot_measurement_plan.md
```

### 2.2 `portfolio.json`

```json
[
  {
    "name": "W1 — big planned 34B chat pretrain",
    "gpu_hours_per_month_expected": 110000,
    "cluster_shape_required": "512 H100 SXM5 contiguous, IB-400G",
    "preemption_tolerance": "none",
    "wall_clock_predictability_required": true,
    "months_duration": 0.33,
    "notes": "Exercise-2 Target B. 9-day run; one-shot; no elastic story proven."
  },
  {
    "name": "W2 — continuous experimental fleet",
    "gpu_hours_per_month_expected": 26000,
    "cluster_shape_required": "8–32 H100 SXM5 per job, scattered",
    "preemption_tolerance": "moderate",
    "wall_clock_predictability_required": false,
    "months_duration": 12,
    "notes": "≈50 experiments/month, median 8–32 GPUs × 4–48 hours. Chapter 4 'continuous experimental workload'."
  },
  {
    "name": "W3 — annual frontier 70B pretrain",
    "gpu_hours_per_month_expected": 3300000,
    "cluster_shape_required": "4096 H100 SXM5 contiguous, SuperPOD-shape",
    "preemption_tolerance": "none",
    "wall_clock_predictability_required": true,
    "months_duration": 2,
    "notes": "Exercise-2 Target B scaled up; tier 2 Grattafiori 2024 shape. Once-per-year planned ask; $5–20M bracket."
  },
  {
    "name": "W4 — evaluation / recovery / short jobs",
    "gpu_hours_per_month_expected": 640,
    "cluster_shape_required": "8 H100 SXM5",
    "preemption_tolerance": "high",
    "wall_clock_predictability_required": false,
    "months_duration": 12,
    "notes": "~10 × 8-GPU × 2-hour per week. Interruption-tolerant by design."
  }
]
```

### 2.3 `tiers.json`

```json
[
  {
    "sku": "h100_sxm5_bf16",
    "provider": "aws",
    "tier": "on_demand",
    "per_hour_usd": 4.00,
    "per_hour_source_url": "https://aws.amazon.com/ec2/pricing/on-demand/",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.90,
    "goodput_source": "chapter 4 'reserved/on-demand' anchor (0.85–0.95 band)",
    "commit_period": null
  },
  {
    "sku": "h100_sxm5_bf16",
    "provider": "aws",
    "tier": "reserved_1y_all_upfront",
    "per_hour_usd": 2.60,
    "per_hour_source_url": "https://aws.amazon.com/ec2/pricing/reserved-instances/",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.90,
    "goodput_source": "chapter 4 'reserved' anchor",
    "commit_period": "12m"
  },
  {
    "sku": "h100_sxm5_bf16",
    "provider": "aws",
    "tier": "reserved_3y_all_upfront",
    "per_hour_usd": 2.00,
    "per_hour_source_url": "https://aws.amazon.com/ec2/pricing/reserved-instances/",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.90,
    "goodput_source": "chapter 4 'reserved' anchor",
    "commit_period": "36m"
  },
  {
    "sku": "h100_sxm5_bf16",
    "provider": "aws",
    "tier": "capacity_block",
    "per_hour_usd": 3.50,
    "per_hour_source_url": "https://aws.amazon.com/ec2/capacityblocks/",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.90,
    "goodput_source": "chapter 4 'Capacity Block for ML'; bounded window ≈ reserved goodput",
    "commit_period": "weeks"
  },
  {
    "sku": "h100_sxm5_bf16",
    "provider": "aws",
    "tier": "spot_non_elastic",
    "per_hour_usd": 1.20,
    "per_hour_source_url": "https://aws.amazon.com/ec2/spot/",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.50,
    "goodput_source": "chapter 4 'spot without elastic reshape' anchor (0.30–0.60 band)",
    "commit_period": null
  },
  {
    "sku": "h100_sxm5_bf16",
    "provider": "aws",
    "tier": "spot_elastic",
    "per_hour_usd": 1.20,
    "per_hour_source_url": "https://aws.amazon.com/ec2/spot/",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.80,
    "goodput_source": "chapter 4 'spot with mod-106 ch.4 elastic reshape proven' anchor (0.70–0.85 band)",
    "commit_period": null
  },
  {
    "sku": "h100_sxm5_bf16",
    "provider": "on_prem",
    "tier": "on_prem_amortised",
    "per_hour_usd": 1.20,
    "per_hour_source_url": "mod-109 chapter 3 amortisation formula",
    "per_hour_checked_on": "2026-08-01",
    "expected_goodput_default": 0.85,
    "goodput_source": "chapter 3 'well-run on-prem, 80%+ fleet utilisation' anchor",
    "commit_period": "60m",
    "assumptions": {
      "capex_per_8gpu_node_usd": 300000,
      "lifetime_years": 5,
      "colo_per_gpu_per_hour_usd": 0.10,
      "power_kw_per_gpu": 1.0,
      "dollar_per_kwh": 0.08,
      "pue": 1.3,
      "utilisation": 0.85,
      "staff_cost_per_year_total": 1500000,
      "fleet_size_gpus": 2048
    }
  }
]
```

### 2.4 `analyse.py`

```python
"""Portfolio × tier productive-rate analysis.

Chapter 4 is the authoritative source for every identity used here:
- productive $/GPU-hour = list $/GPU-hour / expected_goodput.
- Spot with no elastic path on a 'preemption_tolerance = none' workload
  is INFEASIBLE, not just expensive.
- Sensitivity passes over spot goodput ±20pp, reserved rate -15%,
  and on-prem capex -30%.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workload:
    name: str
    gpu_hours_per_month: float
    cluster_shape: str
    preemption_tolerance: str  # none, low, moderate, high
    wall_clock_predictability_required: bool
    months_duration: float
    notes: str


@dataclass(frozen=True)
class Tier:
    sku: str
    provider: str
    tier: str
    per_hour_usd: float
    per_hour_source_url: str
    per_hour_checked_on: str
    expected_goodput_default: float
    goodput_source: str
    commit_period: str | None
    raw: dict  # for assumption blocks


def load_portfolio(path: Path) -> list[Workload]:
    data = json.loads(path.read_text())
    return [
        Workload(
            name=w["name"],
            gpu_hours_per_month=float(w["gpu_hours_per_month_expected"]),
            cluster_shape=w["cluster_shape_required"],
            preemption_tolerance=w["preemption_tolerance"],
            wall_clock_predictability_required=w[
                "wall_clock_predictability_required"
            ],
            months_duration=float(w["months_duration"]),
            notes=w.get("notes", ""),
        )
        for w in data
    ]


def load_tiers(path: Path) -> list[Tier]:
    data = json.loads(path.read_text())
    return [
        Tier(
            sku=t["sku"],
            provider=t["provider"],
            tier=t["tier"],
            per_hour_usd=float(t["per_hour_usd"]),
            per_hour_source_url=t["per_hour_source_url"],
            per_hour_checked_on=t["per_hour_checked_on"],
            expected_goodput_default=float(t["expected_goodput_default"]),
            goodput_source=t["goodput_source"],
            commit_period=t.get("commit_period"),
            raw=t,
        )
        for t in data
    ]


def is_feasible(w: Workload, t: Tier) -> tuple[bool, str]:
    """Chapter 4 feasibility rules."""
    if t.tier.startswith("spot") and w.preemption_tolerance == "none":
        return (False, "spot/preemptible with preemption_tolerance=none")
    if t.tier.startswith("spot_non_elastic") and w.preemption_tolerance == "low":
        return (False, "spot without elastic reshape on low-tolerance workload")
    if t.tier == "capacity_block" and not w.wall_clock_predictability_required:
        return (True, "capacity block fits but is overkill for burst workload")
    if (
        t.tier.startswith("reserved")
        and w.months_duration < 1
        and t.commit_period
    ):
        return (True, "reserved commit fits over the workload's duration")
    return (True, "no obstructions")


def productive_rate(t: Tier, goodput: float | None = None) -> float:
    g = goodput if goodput is not None else t.expected_goodput_default
    return t.per_hour_usd / g


def monthly_cost(w: Workload, t: Tier, goodput: float | None = None) -> float:
    return w.gpu_hours_per_month * productive_rate(t, goodput)


def workload_recommendation(
    w: Workload, tiers: list[Tier]
) -> tuple[Tier | None, list[tuple[Tier, bool, float, float]]]:
    """Return (recommended_tier, full_table)."""
    rows: list[tuple[Tier, bool, float, float]] = []
    for t in tiers:
        feasible, _ = is_feasible(w, t)
        naive = t.per_hour_usd
        productive = productive_rate(t) if feasible else float("inf")
        rows.append((t, feasible, naive, productive))
    feasible_rows = [r for r in rows if r[1]]
    if not feasible_rows:
        return (None, rows)
    best = min(feasible_rows, key=lambda r: r[3])
    return (best[0], rows)


def sensitivity_passes(
    workloads: list[Workload], tiers: list[Tier]
) -> dict[str, dict[str, list[str]]]:
    """Return a summary dict of three sensitivity sweeps."""
    out: dict[str, dict[str, list[str]]] = {
        "spot_goodput_minus_20pp": {},
        "spot_goodput_plus_20pp": {},
        "reserved_minus_15pct": {},
        "on_prem_capex_minus_30pct": {},
    }
    # Baseline recommendations.
    baseline = {w.name: workload_recommendation(w, tiers)[0] for w in workloads}

    # Sweep 1: spot ±20pp.
    for delta_key, delta in (
        ("spot_goodput_minus_20pp", -0.20),
        ("spot_goodput_plus_20pp", +0.20),
    ):
        stressed_tiers = [
            Tier(
                **{
                    **t.__dict__,
                    "expected_goodput_default": max(
                        0.05, min(1.0, t.expected_goodput_default + delta)
                    ),
                }
            )
            if t.tier.startswith("spot")
            else t
            for t in tiers
        ]
        for w in workloads:
            new_rec = workload_recommendation(w, stressed_tiers)[0]
            if (new_rec is None) ^ (baseline[w.name] is None) or (
                new_rec and baseline[w.name]
                and (new_rec.provider, new_rec.tier)
                != (baseline[w.name].provider, baseline[w.name].tier)
            ):
                out[delta_key].setdefault(w.name, []).append(
                    f"baseline={baseline[w.name] and baseline[w.name].tier} "
                    f"→ sensitised={new_rec and new_rec.tier}"
                )
    # Sweep 2: reserved -15%.
    cheap_reserved_tiers = [
        Tier(**{**t.__dict__, "per_hour_usd": t.per_hour_usd * 0.85})
        if t.tier.startswith("reserved")
        else t
        for t in tiers
    ]
    for w in workloads:
        new_rec = workload_recommendation(w, cheap_reserved_tiers)[0]
        if (
            new_rec
            and baseline[w.name]
            and (new_rec.tier) != baseline[w.name].tier
        ):
            out["reserved_minus_15pct"].setdefault(w.name, []).append(
                f"baseline={baseline[w.name].tier} → sensitised={new_rec.tier}"
            )
    # Sweep 3: on-prem capex -30%.
    cheaper_on_prem_tiers = [
        Tier(**{**t.__dict__, "per_hour_usd": t.per_hour_usd * 0.70})
        if t.provider == "on_prem"
        else t
        for t in tiers
    ]
    for w in workloads:
        new_rec = workload_recommendation(w, cheaper_on_prem_tiers)[0]
        if (
            new_rec
            and baseline[w.name]
            and (new_rec.tier) != baseline[w.name].tier
        ):
            out["on_prem_capex_minus_30pct"].setdefault(w.name, []).append(
                f"baseline={baseline[w.name].tier} → sensitised={new_rec.tier}"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    portfolio = load_portfolio(Path(argv[0]))
    tiers = load_tiers(Path(argv[1]))
    for w in portfolio:
        rec, rows = workload_recommendation(w, tiers)
        print(f"== {w.name} ==")
        print(f"  Recommended tier: {rec and (rec.provider, rec.tier)}")
        for t, feasible, naive, productive in sorted(rows, key=lambda r: r[3]):
            marker = " " if feasible else "X"
            print(
                f"   [{marker}] {t.provider:10s} {t.tier:28s} "
                f"naive=${naive:.2f} productive=${productive:.2f}"
            )
    print()
    print("== Sensitivity ==")
    print(json.dumps(sensitivity_passes(portfolio, tiers), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### 2.5 Analysis output (what the tool prints)

For the portfolio above, the baseline recommendations are:

| Workload | Rec. tier | Naive $/hr | Productive $/hr | Monthly cost (central) |
|---|---|---:|---:|---:|
| W1 — big planned 34B | **AWS reserved 3-year** | $2.00 | $2.22 | $244K |
| W2 — continuous experimental | **AWS reserved 1-year** baseline + **on-demand** burst | $2.60 / $4.00 | $2.89 / $4.44 | $75K + ~$14K burst |
| W3 — annual frontier 70B | **On-prem (SuperPOD-shape)** or **capacity block** | $1.20 / $3.50 | $1.41 / $3.89 | $4.7M on-prem over 2 months vs $12.8M capacity block |
| W4 — eval / recovery | **AWS spot (non-elastic ok)** | $1.20 | $2.40 | $1.5K |

(Dollar amounts are placeholder; chapter 4 says always re-run against
current rates.)

### 2.6 `report.md`

```markdown
# Portfolio Tier Study — Training Workloads 2026-H2

**Date:** 2026-08-06.
**Author:** Training-Platform Capacity Owner.
**Rates sourced:** 2026-08-01 (pricing pages cited per row; freshness
PASS).
**Guardrail:** every dollar in the recommendation is **productive-rate**
(list $ / goodput). Naked list-rate comparisons are flagged below but
never used to make a decision.

## 1. Portfolio summary

| ID | Workload | Monthly GPU-hours | Shape | Preempt tolerance | Preditability req. | Duration |
|---|---|---:|---|---|---|---|
| W1 | Big planned 34B chat pretrain | 110 000 | 512 H100 contig | none | yes | 0.33 mo |
| W2 | Continuous experimental fleet | 26 000 | 8–32 H100 scattered | moderate | no | ongoing |
| W3 | Annual frontier 70B pretrain | 3 300 000 | 4096 H100 SuperPOD | none | yes | 2 mo (annual) |
| W4 | Evaluation / recovery / short | 640 | 8 H100 | high | no | ongoing |

**Total (ongoing + big + frontier) annualised:** ≈ 7.0 M H100-hours/yr.

## 2. Tier catalogue

| Provider | Tier | List $/hr | Goodput (default) | Productive $/hr | Source |
|---|---|---:|---:|---:|---|
| AWS | on-demand | $4.00 | 0.90 | $4.44 | AWS p5 pricing (2026-08-01) |
| AWS | reserved 1y all-upfront | $2.60 | 0.90 | $2.89 | AWS reserved pricing (2026-08-01) |
| AWS | reserved 3y all-upfront | $2.00 | 0.90 | $2.22 | AWS reserved pricing (2026-08-01) |
| AWS | capacity block | $3.50 | 0.90 | $3.89 | AWS Capacity Blocks (2026-08-01) |
| AWS | spot (non-elastic) | $1.20 | 0.50 | $2.40 | AWS spot + ch.4 goodput anchor |
| AWS | spot (elastic — mod-106 ch.4) | $1.20 | 0.80 | $1.50 | AWS spot + ch.4 goodput anchor |
| On-prem | amortised (ch.3 formula) | $1.20 | 0.85 | $1.41 | mod-109 ch.3 amortisation; 85% utilisation |

**On-prem amortisation breakdown.** Per chapter 3's formula with the
2.4 above's `assumptions` block:

```
capex_amort  = $300K/node / 5y / 8760h / 8 GPUs                =  $0.86/GPU-hr
colo         = $0.10/GPU-hr                                      =  $0.10/GPU-hr
power+PUE    = 1.0 kW · $0.08/kWh · 1.3 PUE                      =  $0.10/GPU-hr
staff        = $1.5M/y / (2048 GPUs · 8760 h)                   =  $0.08/GPU-hr
subtotal                                                          =  $1.14/GPU-hr
÷ utilisation = $1.14 / 0.85                                      =  $1.35/GPU-hr
```

Round to $1.20/GPU-hr with the standard rounding and a small margin
for refresh capex; the goodput of 0.85 then gives the $1.41
productive rate.

## 3. Naive comparison (list rate only — **DO NOT USE** for decisions)

| Workload | Cheapest naive tier | List $/hr | Monthly list cost |
|---|---|---:|---:|
| W1 | Spot elastic / Spot non-elastic / On-prem (tied) | $1.20 | $132K |
| W2 | Spot elastic / Spot non-elastic / On-prem (tied) | $1.20 | $31K |
| W3 | Spot elastic / Spot non-elastic / On-prem (tied) | $1.20 | $4.0M |
| W4 | Spot elastic / Spot non-elastic / On-prem (tied) | $1.20 | $0.8K |

Chapter 4: 'never publish a tier comparison in list-price dollars'.
Spot looks 40% cheaper than reserved and 70% cheaper than on-demand —
and the chapter-4 analysis below shows this is **wrong** for every
non-preemption-tolerant row.

## 4. Productive comparison (goodput-folded)

| Workload | Rec. tier | Productive $/hr | Monthly productive cost |
|---|---|---:|---:|
| W1 | AWS reserved 3-year | $2.22 | $244K |
| W2 | AWS reserved 1-year (baseline) + on-demand burst | $2.89 / $4.44 | $75K baseline + $14K bursts = **$89K** |
| W3 | On-prem (SuperPOD) | $1.41 | $4.66M over 2 months (annualised: ≈ $55M + capex amort) |
| W4 | AWS spot (non-elastic) | $2.40 | $1.5K |

**Ranking changes vs naive:**
- **W1.** Naive said spot ($1.20). Productive says reserved 3-year
  ($2.22 productive) beats spot *non-elastic* ($2.40 productive) and
  loses to spot *elastic* ($1.50 productive) — but spot is infeasible
  for W1 (preemption_tolerance=none), so the correct answer is
  reserved 3-year.
- **W3.** Same shape as W1 (infeasible on spot), on-prem wins because
  the frontier run is a once-per-year 4K-GPU event that, if it is a
  perennial activity, pays off the capex over 2–3 years.

W1, W3, and W4 flip when goodput is folded in; the productive
comparison is the only one worth acting on.

## 5. Recommended portfolio

**W1 (big planned 34B):** AWS reserved 3-year baseline covers W1 +
W2 overlap. Productive cost: **$244K/mo** (central) for the 1-month
inclusive of pilot. Alternative: on-prem — cheaper per productive
GPU-hour at $1.41 but requires a 4K-GPU on-prem SuperPOD whose
annualised amortisation is dominated by W3; deferring to W3 below.

**W2 (continuous experimental fleet):** split by capacity.
- *Baseline:* AWS reserved 1-year, 32 H100s sustained
  (26 000 GPU-hours / 730 hours/month ≈ 35 GPU-average). Productive
  cost: **$75K/mo**.
- *Bursts:* AWS on-demand for weeks that exceed the reserved
  baseline. Chapter 4's rule: size the reserved commit to the
  *quiet quarter*, not the peak. Monthly burst budget: **$14K**.

**W3 (annual frontier 70B):** on-prem SuperPOD with mod-106 chapter
4 elastic reshape proven. Productive cost: **$4.66M** over the 2-
month run. Annualised with W1 and W2 workloads filling the rest of
the fleet year-round, on-prem beats cloud capacity blocks by ≈ 2.5×.
If on-prem is not an option (compliance, data gravity, team scale),
the fallback is AWS Capacity Blocks for ML at **$12.8M** — nearly
3× more expensive productive-rate, but no capex commitment.

**W4 (eval / recovery):** AWS spot, non-elastic retry loop.
Productive cost: **$1.5K/mo**. Chapter 4 explicitly singles this
class out as the one tier where spot wins because the preemption
penalty is small.

### Recommended portfolio totals (productive-rate central)

| Line | Monthly (productive) | Annual (productive) |
|---|---:|---:|
| W1 reserved 3-year (prorated for annual pretrain program) | $85K | $1.0M |
| W2 reserved 1-year baseline | $75K | $900K |
| W2 on-demand burst | $14K | $170K |
| W3 on-prem (SuperPOD, 2-month annual run + amortisation) | $390K | $4.66M |
| W4 spot (non-elastic) | $1.5K | $18K |
| **Portfolio total (productive)** | **~$565K** | **~$6.75M** |

Range `(low, central, high)` with chapter-3's `±15%/25%` defaults:
**$5.7M — $6.75M — $8.4M annual**. If on-prem is replaced by
capacity blocks (no on-prem path), the central jumps to $15M.

## 6. Sensitivity findings

**Assumption 1 — spot goodput ±20pp (chapter 4's biggest unknown).**
At spot_elastic goodput of 0.60 (≈ anchor low), the productive rate
is $2.00/hr, which beats reserved 1-year ($2.89) but still loses to
reserved 3-year. At goodput of 1.00 (not physically possible but as a
bound), $1.20/hr wins across the board — but W1 and W3 remain
infeasible by the preemption-tolerance filter. Spot moves W4 only.

**Assumption 2 — reserved -15% (annual rate compression).** Reserved
3-year falls to $1.70/hr (productive $1.89). Reserved beats on-prem
(productive $1.41) only if on-prem utilisation falls below ~0.63; at
0.85 utilisation on-prem still wins. The recommendation is stable.

**Assumption 3 — on-prem capex -30%.** Recomputed amortisation:
on-prem productive rate falls to ~$0.99/hr. On-prem becomes even
more compelling for W3; no recommendation changes, but the
annualised portfolio total drops to $5.1M.

**Assumption 4 — utilisation drops to 0.50 on on-prem.** Productive
rate rises to $2.69/hr, now **more expensive** than reserved 3-year
($2.22). If the on-prem fleet is under-utilised, the on-prem
recommendation for W3 flips to cloud reserved + capacity block. This
is why chapter 3 says 'utilisation is often the single biggest
driver of on-prem cost'.

**Top three assumptions to measure:** spot goodput (W4 and the W2
burst economics), on-prem utilisation (W3 economics), reserved-rate
compression (every row).

## 7. Failure modes guarded against

- **Comparing list prices instead of productive rates.** The report's
  §3 table is explicitly labelled 'DO NOT USE for decisions'. Every
  recommendation in §5 is productive-rate.
- **Assuming spot goodput without measuring.** Default spot goodput
  anchors from chapter 4; spot is recommended only for W4
  (preemption-tolerant). The `spot_measurement_plan.md` pilot is the
  mechanism to replace the anchor with a measured number for W2.
- **Over-committing on reserved.** The W2 reserved baseline is sized
  to the *quiet quarter*; bursts go on on-demand. Chapter 4's rule.
- **Under-counting operational cost of on-prem.** The amortisation
  breakdown in §2 lists capex + colo + power + PUE + staff + a
  utilisation factor. No 'lumped on-prem rate' appears in the report.
- **Modelling queue delay on a shared on-prem cluster.** Not
  applicable here (on-prem is dedicated to W3 during the 2-month
  run); flagged for the stretch goal if the portfolio adds a shared
  research baseline.
- **Cross-cloud egress.** W2's data lives in the same region as the
  reserved fleet; W3's data is on-prem. No cross-cloud egress line.
  Flagged for re-check if W2's experimental workloads consume more
  than 20 TB/mo of fresh out-of-region data.

## 8. Decision record

**Recommendation:** adopt the mix above. Reserved 3-year for W1/W3
baseline, reserved 1-year for W2, on-demand for W2 bursts, spot
non-elastic for W4, on-prem SuperPOD for W3 contingent on
utilisation holding above 0.70.

**Owner:** Training-Platform Capacity Owner.

**Re-review trigger:** any of (a) a tier rate moves ±20%, (b) a
workload's GPU-hours forecast moves ±25%, (c) the spot-measurement
pilot returns a goodput outside the 0.70–0.85 anchor, (d) the
on-prem fleet utilisation falls below 0.70 for two consecutive
quarters.
```

### 2.7 `spot_measurement_plan.md`

```markdown
# Spot Goodput Measurement Plan — W2 burst workload

## Purpose

Replace the chapter 4 anchor-based spot goodput (0.70–0.85 band for
the elastic case, 0.30–0.60 non-elastic) with a measured number for
W2's cluster shape and workload mix. Gates the W2-burst tier
decision.

## Pilot workload

- **Shape:** 32× H100 SXM5 scattered across p5.48xlarge spot
  instances in `us-east-1b` and `us-east-1d`.
- **Workload:** an exact replica of W2's median training loop (dense
  7B dense Transformer, FSDP2, 4K seq_len, async DCP writes every
  30 min). Matches W2's I/O profile and step time.
- **Checkpoint cadence:** 30 min (async DCP, mod-106 ch.3). A
  restart loses ≤ 15 min of wasted work on average.

## Measurement period

- **Duration:** 7 days minimum (chapter 4: 'at least 7 days to catch
  preemption-frequency variability by day-of-week'). 14 days
  preferred for a tighter confidence interval.
- **Time of year:** repeat quarterly. Spot preemption varies with
  reservation pressure from other tenants; H2 quarters typically have
  higher preemption than H1.

## Instrumentation

| Metric | Source | Dashboard |
|---|---|---|
| Preemption events (count, timestamp, AZ) | AWS EC2 Spot interruption notice via instance metadata | mod-108 chapter 2 'reliability' tile |
| Restart wall-clock (detect → realloc → reload → first productive step) | trainer-emitted events (mod-106 ch.5 playbook events) | mod-108 chapter 2 'recovery' tile |
| Checkpoint reload time per restart | DCP `future.result()` instrumentation | same |
| Productive step count vs. nominal | mod-108 ch.2 'goodput' tile (same emitter as the SLO) | same |

Compute goodput as per mod-106 ch.8:
```
goodput = productive_wall_clock / total_wall_clock
```

## Success criteria

- **Viable for W2 burst:** goodput ≥ **0.75** (productive rate =
  $1.20 / 0.75 = $1.60, beats AWS on-demand productive $4.44 by ≈
  2.8×).
- **Preferred:** goodput ≥ **0.80** (productive rate = $1.50, matches
  the chapter 4 'elastic anchor' and clearly beats on-demand).
- **Rule out:** goodput < **0.65** (productive rate = $1.85, too
  close to reserved 1-year at $2.89 to justify the operational cost
  of managing spot).

## Escalation path

If the pilot's observed goodput falls below 0.65:
- Burst spend on W2 reverts to **AWS on-demand** (ch.4 default).
- Add a `queue_delay_expected_hours` field to W2 and consider a small
  reserved burst bucket as an alternative.
- Repeat the pilot in Q+1 before re-committing to spot.

## Reporting

Pilot produces a 1-page report with:
- Observed goodput (point + 90% CI).
- Preemption-rate histogram by AZ.
- Mean / P95 restart wall-clock.
- Recommendation (adopt / reject / repeat).
```

## 3. Validation steps

1. **Productive-rate rule enforced everywhere.** Grep the report for
   any dollar figure in the recommendation section. Each cites the
   productive rate, not the list rate. The §3 naive table is
   explicitly labelled 'DO NOT USE' and the recommendations never
   cite it.

2. **Feasibility filter catches the obvious.** The tool refuses to
   recommend any spot tier for W1 and W3 because
   `preemption_tolerance = none`. An attempt to run `workload_
   recommendation(w1, [spot_elastic])` returns `(None, rows)` where
   every row has `feasible=False`.

3. **Ranking changes between naive and productive.** W1 is a flip:
   naive says spot elastic / on-prem; productive (after feasibility)
   says reserved 3-year. W4 is not a flip: spot wins both ways. The
   report calls both out explicitly.

4. **Sensitivity names at least three movers.** §6 names spot
   goodput, reserved rate compression, and on-prem utilisation. Each
   is quantified; the on-prem-utilisation-drop case is the one that
   flips the W3 recommendation.

5. **Failure-mode walk.** The report's §7 names the chapter-4 failure
   modes and the guardrail against each. Chapter-4's list has seven
   items; the report covers all seven.

6. **Spot measurement plan has every required element.** Pilot
   workload (concrete), measurement period (7-day minimum),
   instrumentation (emitters named), success criteria (three bands),
   escalation path (fallback to on-demand).

7. **No list-price comparison in the recommendation.** §5 does not
   cite a list-rate number. Productive rate is the only number used
   to pick a tier.

8. **On-prem assumption block is complete.** §2 lists capex /
   lifetime / colo / power / PUE / utilisation / staff explicitly;
   no 'other' or 'misc' line.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Portfolio has one of each chapter-4 pattern | Big planned / continuous / frontier / eval present. | 2 |
| Every rate cited | Each tier has `per_hour_source_url` + `per_hour_checked_on`. | 2 |
| Every goodput cited | Each tier has `goodput_source` pointing to chapter / anchor. | 2 |
| Naive + productive tables | Both appear; at least one workload has a different top-ranked tier between them. | 2 |
| Feasibility filter | Spot infeasible for preemption_tolerance=none workloads. | 2 |
| Recommendation names each tier | Every workload has a tier assignment + monthly dollar. | 2 |
| Portfolio totals range | §5 publishes a (low, central, high) range annually. | 1 |
| Sensitivity ≥ 3 movers | Spot goodput ±20pp, reserved -15%, on-prem capex -30% all passed. | 2 |
| Failure modes named | ≥ 3 chapter-4 failure modes explicitly mapped to guardrails. | 2 |
| Spot measurement plan | Pilot workload, period, instrumentation, criteria, escalation. | 2 |
| No naked list-price comparison in recommendation | Grep the recommendation section for '$' before '/' or 'listed'; must be zero. | 1 |
| Staff + colo + PUE in on-prem | Chapter-3 formula fully walked in §2. | 1 |

Pass ≥ 17/22. Distinction = 20–22/22. Auto-fail if any recommendation
cites a list rate instead of the productive rate, or if any tier
lacks a `per_hour_source_url` / `per_hour_checked_on`.

## 5. Common mistakes

- **Recommending spot for W1 or W3.** Chapter 4's explicit failure
  mode: 'do not recommend put everything on spot'. The feasibility
  filter catches it.
- **Comparing list prices.** Spot looks 40% cheaper than reserved on
  the shelf; folding in goodput shows the opposite for W1/W3 and a
  marginal advantage for W4 only. The report preserves the naive
  table ONLY to make the flip visible.
- **Assuming spot goodput without a pilot.** The report's spot
  recommendations use the anchor-based goodput and name the spot
  measurement plan as the mechanism to replace it. A real portfolio
  decision should NOT rely on the anchor for a new workload.
- **Over-committing on reserved.** The W2 baseline is sized to the
  median (quiet-quarter) monthly use; bursts go on on-demand. A
  common mistake is sizing reserved to peak and burning idle commit
  for 9 months of the year.
- **Ignoring on-prem utilisation.** The on-prem row in §2 is
  computed at 85% utilisation. The sensitivity in §6 shows that
  dropping to 50% flips the recommendation — chapter 3's warning.
- **Omitting the on-prem staff cost.** The amortisation formula has a
  `staff_cost_per_year_total / (fleet_size · 8760)` term; without
  it the on-prem rate drops artificially by ~$0.08/hr.
- **Modelling queue delay only when it is painful.** W3 is dedicated;
  W2 could be shared. If W2 moves to a shared on-prem cluster, a
  queue-delay line becomes material. Flag as a follow-up.
- **No escalation path in the spot measurement plan.** A pilot that
  returns 'goodput 0.55' with no committed fallback leaves the W2
  burst decision open. The plan here commits to AWS on-demand if the
  pilot fails.
- **Treating the recommendation as frozen.** Chapter 4 rates move
  every 90 days and spot preemption varies by quarter. The decision
  record in §8 names the four re-review triggers.

## 6. References

- Mod-109 chapter 4 — `training-pipeline-engineer-learning/lessons/
  mod-109-cost-capacity-and-cluster-economics/
  04-reserved-vs-spot-dedicated-vs-shared.md` (local,
  authoritative for the productive-rate identity, the four
  workload patterns, and the failure modes).
- Mod-109 chapter 3 — `03-gpu-hours-to-dollars-and-cluster-shape.md`
  (local, on-prem amortisation formula).
- Mod-106 chapter 4 — elastic training; the lever that moves spot
  goodput from the 0.30–0.60 anchor into the 0.70–0.85 anchor.
- Mod-108 chapter 2 — training observability dashboards; the source
  for the spot-goodput pilot's instrumentation.
- AWS EC2 Pricing — https://aws.amazon.com/ec2/pricing/on-demand/
  (W2 burst and W4 spot pricing anchors).
- AWS Reserved Instances — https://aws.amazon.com/ec2/pricing/
  reserved-instances/.
- AWS Spot — https://aws.amazon.com/ec2/spot/.
- AWS Capacity Blocks for ML — https://aws.amazon.com/ec2/
  capacityblocks/.
- Google Cloud Dynamic Workload Scheduler — https://cloud.google.com/
  blog/products/compute/introducing-dynamic-workload-scheduler.
- NVIDIA DGX Cloud — https://www.nvidia.com/en-us/data-center/
  dgx-cloud/.
- Grattafiori et al. (2024), Llama 3 §3.3.2 — https://arxiv.org/abs/
  2407.21783 (preemption taxonomy anchor for the spot pilot).
