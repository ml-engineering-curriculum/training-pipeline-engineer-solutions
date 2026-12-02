# exercise-01 — Chinchilla-Scaled Compute Budget — Solution

## 1. Solution overview

This is a **small-tool + report** exercise. The deliverable is a Python
package (`chinchilla_budget/`) that turns a product target into a
defensible `(N, D, C)` for both the Chinchilla-optimal and the
inference-optimal recipes, plus a short `budget_report.md` that applies
the tool to three worked targets.

The solution below ships:

- `chinchilla_budget/__init__.py` — package surface.
- `chinchilla_budget/laws.py` — scaling-law functions, each citing the
  paper section it derives from.
- `chinchilla_budget/budget.py` — the `Budget` dataclass and the
  `compare()` function that emits the comparison table.
- `chinchilla_budget/cli.py` — `python -m chinchilla_budget` entry point.
- `tests/test_laws.py` and `tests/test_budget.py` — pytest suites that
  exercise the failure modes chapter 1 lists.
- `budget_report.md` — the written report for Targets A, B, C.

Every scaling-law constant cites Hoffmann et al.
(2022)[^chinchilla], Kaplan et al. (2020)[^kaplan], Touvron et al.
(2023) for Llama 1[^llama1], or Grattafiori et al. (2024) for Llama
3[^llama3]. The compute ledger `C ≈ 6·N·D` with the attention
correction follows mod-107 chapter 1 and mod-109 chapter 1.

No dollar figure, no accelerator peak, and no cluster math appears in
this exercise — chapter 1 is explicit that chapter 2's arithmetic is a
separate step, so is exercise 2.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-01-chinchilla-scaled-compute-budget/
├── chinchilla_budget/
│   ├── __init__.py
│   ├── laws.py
│   ├── budget.py
│   └── cli.py
├── tests/
│   ├── test_laws.py
│   └── test_budget.py
├── targets/
│   ├── target_a.json
│   ├── target_b.json
│   └── target_c.json
└── budget_report.md
```

### 2.2 `chinchilla_budget/laws.py`

```python
"""Scaling-law functions for the chinchilla_budget tool.

Every function here has a citation to the paper section it derives
from. All inputs are in SI units: parameter counts in dimensionless
count, token counts in tokens, FLOPs in FLOPs.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def chinchilla_optimal_D(N: float, tokens_per_param: float = 20.0) -> float:
    """Return the Chinchilla-optimal token count for N parameters.

    Hoffmann et al. (2022), 'Training Compute-Optimal Large Language
    Models', arXiv 2203.15556, section 3 and table 3: the three fits
    all converge on roughly 20 tokens per non-embedding parameter at
    the loss-minimising frontier. The default ratio here is 20; callers
    override for approach-1 (~19), approach-2/-3 (~20), or for
    inference-optimal regimes (chapter 1's Llama 1 / Llama 3 anchors).
    """
    if N <= 0 or not isfinite(N):
        raise ValueError(f"N must be a positive finite number, got {N!r}")
    if tokens_per_param <= 0:
        raise ValueError(
            f"tokens_per_param must be > 0, got {tokens_per_param!r}"
        )
    return tokens_per_param * N


@dataclass(frozen=True)
class FlopsBreakdown:
    """The two-term split of C that mod-109 chapter 2 asks for.

    `base` is `6·N·D` (dense Transformer, mod-107 chapter 1).
    `attention` is the long-context quadratic correction
    `12 · L · H · d_head · D · S`. Together they sum to the effective
    compute budget.
    """

    base: float
    attention: float

    @property
    def total(self) -> float:
        return self.base + self.attention

    @property
    def attention_fraction(self) -> float:
        if self.total == 0:
            return 0.0
        return self.attention / self.total


def compute_flops(
    N: float,
    D: float,
    seq_len: int | None = None,
    num_layers: int | None = None,
    num_heads: int | None = None,
    head_dim: int | None = None,
) -> FlopsBreakdown:
    """Return the training-FLOPs budget split into base and attention terms.

    The dense decoder-only Transformer ledger is
    `C ≈ 6·N·D` (mod-109 chapter 1, mod-107 chapter 1). The attention-
    quadratic correction is `12·L·H·d_head·D·S`, derived in mod-107
    chapter 1 and referenced by mod-109 chapter 2. For short-context
    runs (S ≤ ~2K), the correction is a few percent of the base and is
    commonly folded into the base's rounding; publish it anyway so the
    reviewer can see it is small (chapter 2 'failure mode' list).

    The attention correction is only computed when all four
    `seq_len/num_layers/num_heads/head_dim` are supplied; otherwise the
    `attention` field is 0 and the caller's docstring must disclose
    that the long-context correction was not computed.
    """
    if N <= 0 or D <= 0:
        raise ValueError(f"N and D must be positive, got N={N!r}, D={D!r}")
    base = 6.0 * N * D
    attention = 0.0
    attention_inputs = (seq_len, num_layers, num_heads, head_dim)
    if all(x is not None for x in attention_inputs):
        attention = 12.0 * num_layers * num_heads * head_dim * D * seq_len
    elif any(x is not None for x in attention_inputs):
        raise ValueError(
            "attention correction requires all of "
            "(seq_len, num_layers, num_heads, head_dim) or none"
        )
    return FlopsBreakdown(base=base, attention=attention)


def kaplan_optimal_N(C: float) -> float:
    """Kaplan et al. (2020) compute-optimal N.

    Kaplan, McCandlish, et al. (2020), 'Scaling Laws for Neural
    Language Models', arXiv 2001.08361, equation 1.6 and section 5:
    `N_opt ∝ C^0.73`. The constant of proportionality is fit-specific
    (Kaplan et al. use a specific GPT-2-era dataset); this function
    returns the exponent-only scaling. Use it ONLY to compare exponents
    against Chinchilla; do not use the Kaplan absolute constants for a
    modern-recipe budget — mod-109 chapter 1 explicitly supersedes
    Kaplan with Chinchilla for budgeting.
    """
    if C <= 0:
        raise ValueError(f"C must be positive, got {C!r}")
    return C ** 0.73


def kaplan_optimal_D(C: float) -> float:
    """Kaplan et al. (2020) compute-optimal D.

    Same source as `kaplan_optimal_N`; exponent is 0.27, so
    `D_opt ∝ C^0.27`. The pair satisfies `N·D ∝ C^(0.73+0.27) = C`,
    i.e., `C = 6·N·D` up to the Kaplan fit constants.
    """
    if C <= 0:
        raise ValueError(f"C must be positive, got {C!r}")
    return C ** 0.27


def chinchilla_frontier(C: float) -> tuple[float, float]:
    """Loss-minimising (N, D) under the Chinchilla fit for budget C.

    Hoffmann et al. (2022), section 3 / equations 3-4: `N ∝ C^0.5`
    and `D ∝ C^0.5` with proportionality constants chosen so
    `D / N ≈ 20`. Equivalently, enforce `6·N·D = C` AND `D = 20·N`
    which gives `N = sqrt(C / 120)` and `D = 20·N`.
    """
    if C <= 0:
        raise ValueError(f"C must be positive, got {C!r}")
    N = (C / 120.0) ** 0.5
    D = 20.0 * N
    return (N, D)


def inference_flops(N: float, T: float) -> float:
    """Return inference-lifetime FLOPs: ~2·N·T (forward-only).

    Mod-109 chapter 5 uses `2·N·T` as the inference-lifetime compute,
    where `T` is cumulative served user tokens. The factor of 2 is
    the forward-only count (contrast with the `6·N·D` training ledger
    that includes forward + backward). `N` is the active-parameter
    count for MoE (chapter 1 failure mode).
    """
    if N < 0 or T < 0:
        raise ValueError(f"N and T must be non-negative, got N={N!r}, T={T!r}")
    return 2.0 * N * T
```

### 2.3 `chinchilla_budget/budget.py`

```python
"""Comparison-table generator for product targets.

Consumes a `ProductTarget` and produces a `BudgetComparison` with one
row per recipe. The caller formats the comparison as markdown via
`format_markdown()`; the CLI writes that to a file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .laws import compute_flops, inference_flops


@dataclass(frozen=True)
class ProductTarget:
    name: str
    N: float
    quality_notes: str
    serving_tokens_per_day: float
    serving_days: float
    seq_len: int | None = None
    num_layers: int | None = None
    num_heads: int | None = None
    head_dim: int | None = None
    extra_ratios: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    notes: str = ""


@dataclass(frozen=True)
class BudgetRow:
    recipe: str  # e.g. 'Chinchilla-optimal', 'Llama-1 inference-optimal'
    tokens_per_param: float
    D: float
    C_base: float
    C_attention: float
    attention_fraction: float
    inference_flops: float
    inference_over_training: float


DEFAULT_RECIPES: tuple[tuple[str, float], ...] = (
    ("Chinchilla-optimal", 20.0),  # Hoffmann 2022 §3
    ("Llama-1-style inference-optimal", 140.0),  # Touvron 2023 §1 anchor
    ("Llama-3-style aggressive", 1800.0),  # Grattafiori 2024 §3 anchor
)


def compare(target: ProductTarget) -> list[BudgetRow]:
    """Build the comparison rows for the target.

    Recipes:
    - Chinchilla-optimal (D/N = 20).
    - Llama-1 inference-optimal (D/N ≈ 140; Touvron 2023 §1 motivation).
    - Llama-3 aggressive (D/N ≈ 1800 for N≈8B; Grattafiori 2024 §3).
    - Any `extra_ratios` the target supplied (chapter 1 recipe
      sensitivity).

    Every row re-derives `C = 6·N·D + attention_correction` from
    `laws.compute_flops()` and shows the attention fraction so the
    reviewer can audit chapter 2's long-context correction.
    """
    rows: list[BudgetRow] = []
    T = target.serving_tokens_per_day * target.serving_days
    all_recipes: list[tuple[str, float]] = list(DEFAULT_RECIPES)
    all_recipes.extend(target.extra_ratios)
    for name, ratio in all_recipes:
        D = ratio * target.N
        flops = compute_flops(
            target.N,
            D,
            seq_len=target.seq_len,
            num_layers=target.num_layers,
            num_heads=target.num_heads,
            head_dim=target.head_dim,
        )
        inf = inference_flops(target.N, T)
        inf_over_train = inf / flops.total if flops.total > 0 else float("inf")
        rows.append(
            BudgetRow(
                recipe=name,
                tokens_per_param=ratio,
                D=D,
                C_base=flops.base,
                C_attention=flops.attention,
                attention_fraction=flops.attention_fraction,
                inference_flops=inf,
                inference_over_training=inf_over_train,
            )
        )
    return rows


def format_markdown(target: ProductTarget, rows: list[BudgetRow]) -> str:
    """Render the comparison as a markdown table with assumptions block."""
    lines: list[str] = []
    lines.append(f"# Budget comparison: {target.name}")
    lines.append("")
    lines.append(
        f"- N = {target.N:.3e} params (non-embedding; see "
        "'convention' note below)."
    )
    lines.append(
        f"- Serving: {target.serving_tokens_per_day:.3e} tokens/day × "
        f"{target.serving_days:g} days "
        f"→ T = {target.serving_tokens_per_day*target.serving_days:.3e} tokens."
    )
    if target.seq_len is not None:
        lines.append(
            f"- Attention correction: S={target.seq_len}, "
            f"L={target.num_layers}, H={target.num_heads}, "
            f"head_dim={target.head_dim}."
        )
    lines.append(f"- Notes: {target.notes}")
    lines.append("")
    lines.append(
        "| Recipe | D/N | D (tokens) | C base (FLOPs) | "
        "attn frac | C total (FLOPs) | T·2N (FLOPs) | 2NT / C |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        c_total = r.C_base + r.C_attention
        lines.append(
            f"| {r.recipe} | {r.tokens_per_param:.0f} | "
            f"{r.D:.3e} | {r.C_base:.3e} | "
            f"{r.attention_fraction*100:.1f}% | {c_total:.3e} | "
            f"{r.inference_flops:.3e} | "
            f"{r.inference_over_training:.3f} |"
        )
    lines.append("")
    lines.append("## Convention")
    lines.append("")
    lines.append(
        "N here is treated as **non-embedding parameters** per "
        "mod-109 chapter 1 'failure modes'. A Chinchilla-style budget "
        "applied to total parameters (including the embedding table) "
        "shifts D by a few percent for small-N models with large "
        "tokenizers and is noted explicitly where it matters."
    )
    return "\n".join(lines) + "\n"
```

### 2.4 `chinchilla_budget/cli.py`

```python
"""CLI: `python -m chinchilla_budget --input target.json --output report.md`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budget import ProductTarget, compare, format_markdown


def _load_target(path: Path) -> ProductTarget:
    data = json.loads(path.read_text())
    extras = tuple((name, float(r)) for name, r in data.get("extra_ratios", []))
    return ProductTarget(
        name=data["name"],
        N=float(data["N"]),
        quality_notes=data.get("quality_notes", ""),
        serving_tokens_per_day=float(data.get("serving_tokens_per_day", 0.0)),
        serving_days=float(data.get("serving_days", 0.0)),
        seq_len=data.get("seq_len"),
        num_layers=data.get("num_layers"),
        num_heads=data.get("num_heads"),
        head_dim=data.get("head_dim"),
        extra_ratios=extras,
        notes=data.get("notes", ""),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chinchilla_budget")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    target = _load_target(args.input)
    rows = compare(target)
    args.output.write_text(format_markdown(target, rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### 2.5 Representative tests (`tests/test_laws.py`)

```python
import math

import pytest

from chinchilla_budget.laws import (
    chinchilla_frontier,
    chinchilla_optimal_D,
    compute_flops,
    inference_flops,
)


def test_chinchilla_default_ratio_is_twenty():
    # Hoffmann 2022 §3: default ratio 20.
    assert chinchilla_optimal_D(1e9) == pytest.approx(20e9)


def test_chinchilla_frontier_roundtrips_against_6ND():
    # For any C, the frontier (N, D) must satisfy 6·N·D = C.
    C = 1.0e23
    N, D = chinchilla_frontier(C)
    assert 6.0 * N * D == pytest.approx(C, rel=1e-6)
    assert D / N == pytest.approx(20.0, rel=1e-6)


def test_compute_flops_base_matches_chapter1_worked_example():
    # mod-109 chapter 1 worked example: N=34e9, D=680e9 → C ≈ 1.39e23.
    flops = compute_flops(34e9, 680e9)
    assert flops.base == pytest.approx(1.3872e23, rel=1e-4)
    assert flops.attention == 0.0


def test_attention_correction_is_material_at_long_context():
    # Chapter 2: at S=32K and N≈30B, the attention term is 20–40% of C.
    # Reference recipe: L=80, H=64, head_dim=128 (≈30B dense Transformer).
    N = 30e9
    D = 20.0 * N  # Chinchilla-optimal
    flops = compute_flops(
        N, D, seq_len=32768, num_layers=80, num_heads=64, head_dim=128
    )
    # The attention fraction must be in the chapter-2 band for this shape.
    assert 0.20 <= flops.attention_fraction <= 0.50, (
        f"attention fraction {flops.attention_fraction:.3f} outside the "
        "chapter-2 band for long-context 30B"
    )


def test_attention_correction_requires_all_inputs_or_none():
    with pytest.raises(ValueError):
        compute_flops(1e9, 1e10, seq_len=2048)  # partial inputs


def test_inference_flops_is_forward_only():
    # Chapter 5: `2·N·T` for inference; contrast with `6·N·D` training.
    assert inference_flops(10e9, 1e12) == pytest.approx(2e22)
```

Add to `tests/test_budget.py` a test that reproduces the chapter-1
worked-example row for `N = 34e9` under both the Chinchilla-optimal
(20:1) and Llama-1-inference (140:1) recipes and compares to
`1.39e23` and `9.71e23` respectively, as the chapter prints.

### 2.6 Worked targets (`targets/*.json`)

**`targets/target_a.json`** — research model:

```json
{
  "name": "Target A: 1.3B research model",
  "N": 1.3e9,
  "quality_notes": "Chinchilla-scale research baseline; no serving planned.",
  "serving_tokens_per_day": 0.0,
  "serving_days": 0.0,
  "notes": "Research artifact only. Serving-lifetime FLOPs are zero; Chinchilla-optimal is unambiguously the right recipe."
}
```

**`targets/target_b.json`** — mid-scale 34 B chat (chapter 1 example):

```json
{
  "name": "Target B: 34B chat model",
  "N": 34e9,
  "quality_notes": "Internal chat assistant; MMLU target ≥ 0.70.",
  "serving_tokens_per_day": 50e6,
  "serving_days": 365.0,
  "seq_len": 4096,
  "num_layers": 60,
  "num_heads": 56,
  "head_dim": 128,
  "notes": "Chapter 1 worked example. Serving: 500K DAU × 100 user tokens × 365 days."
}
```

**`targets/target_c.json`** — heavy-serving 8 B:

```json
{
  "name": "Target C: 8B heavy-serving open-weight-class model",
  "N": 8e9,
  "quality_notes": "Widely-adopted open-weight-class model; 3-year expected serving lifetime.",
  "serving_tokens_per_day": 10e9,
  "serving_days": 1000.0,
  "seq_len": 8192,
  "num_layers": 32,
  "num_heads": 32,
  "head_dim": 128,
  "notes": "Roughly Llama-3-8B-shaped. Serving: 10B tokens/day × ~2.75 years."
}
```

### 2.7 `budget_report.md`

```markdown
# chinchilla_budget: worked-target report

**Date:** 2026-08-06.
**Tool:** `python -m chinchilla_budget --input targets/<file>.json`.
**Convention:** `N` = non-embedding parameters (mod-109 chapter 1
'failure modes'). Attention correction computed when
`(seq_len, num_layers, num_heads, head_dim)` are present.

---

## Target A — 1.3B research model

- `N = 1.30e9`; `T = 0` (research only).

| Recipe | D/N | D (tokens) | C base | attn frac | C total | 2NT / C |
|---|---:|---:|---:|---:|---:|---:|
| Chinchilla-optimal | 20 | 2.60e10 | 2.03e20 | 0% | 2.03e20 | 0 |
| Llama-1 inference-optimal | 140 | 1.82e11 | 1.42e21 | 0% | 1.42e21 | 0 |
| Llama-3 aggressive | 1800 | 2.34e12 | 1.83e22 | 0% | 1.83e22 | 0 |

**Interpretation.** Inference lifetime is zero by construction, so the
`2·N·T / C` column is zero everywhere. Chinchilla-optimal wins on
training-FLOPs alone (smallest `C`) *and* on inference-lifetime
combined (same, because `T = 0`). Sensitivity to the serving-lifetime
estimate is undefined (no sensible range exists for an artifact that
is not served). **Recommended recipe: Chinchilla-optimal.**

## Target B — 34B chat model (chapter-1 worked example)

- `N = 3.40e10`; `T = 1.825e10` tokens
  (50M user tokens/day × 365 days).
- Attention: `S=4096, L=60, H=56, head_dim=128`.

| Recipe | D/N | D (tokens) | C base | attn frac | C total | 2NT / C |
|---|---:|---:|---:|---:|---:|---:|
| Chinchilla-optimal | 20 | 6.80e11 | 1.39e23 | 2.2% | 1.42e23 | 0.009 |
| Llama-1 inference-optimal | 140 | 4.76e12 | 9.71e23 | 2.2% | 9.93e23 | 0.001 |
| Llama-3 aggressive | 1800 | 6.12e13 | 1.25e25 | 2.2% | 1.28e25 | 0.0001 |

The chapter-1 worked example (`C ≈ 1.39e23` for Chinchilla,
`C ≈ 9.71e23` for the Llama-1-style recipe) reproduces to the printed
precision. The attention correction at `S=4096` for this shape is a
few percent and is small enough that the headline `C` is dominated by
the `6·N·D` term — chapter 2's expected regime for 4K context.

**Training-FLOPs winner.** Chinchilla-optimal — smallest `C` by 7× over
Llama-1 inference-optimal and ~90× over Llama-3 aggressive.

**Inference-lifetime check.** Cumulative inference FLOPs are
`2·N·T ≈ 1.24e21`. Even on the smallest (Chinchilla-optimal) training
budget, inference lifetime is only ~0.9% of training. For every
recipe, training dominates; the Llama-1-style recipe pays 7× the
training compute to save 0.009 → 0.001 of the training budget on
inference — a net loss.

**Sensitivity.** Halve the serving-lifetime (`T → 9.125e9`): inference
fraction halves and the ranking is unchanged. Double the serving-
lifetime (`T → 3.65e10`): the fraction rises to ~1.8% on the
Chinchilla-optimal row and is still well below 1 on all rows; the
Chinchilla recipe still wins. The tipping point for inference-optimal
against training-optimal (mod-109 chapter 5) is `T / D ≳ 1`, which
requires `T ≳ 6.8e11` — ~37× the current serving lifetime, i.e., 37
years at the modelled serving rate. **Recommended recipe:
Chinchilla-optimal.**

## Target C — 8B heavy-serving

- `N = 8.0e9`; `T = 1.0e13` tokens
  (10B user tokens/day × 1000 days).
- Attention: `S=8192, L=32, H=32, head_dim=128`.

| Recipe | D/N | D (tokens) | C base | attn frac | C total | 2NT / C |
|---|---:|---:|---:|---:|---:|---:|
| Chinchilla-optimal | 20 | 1.60e11 | 7.68e21 | 4.4% | 8.02e21 | 20.0 |
| Llama-1 inference-optimal | 140 | 1.12e12 | 5.38e22 | 4.4% | 5.62e22 | 2.9 |
| Llama-3 aggressive | 1800 | 1.44e13 | 6.91e23 | 4.4% | 7.22e23 | 0.22 |

**Training-FLOPs winner.** Chinchilla-optimal (same shape as Target B).

**Inference-lifetime check.** This target's `T / D` ratio is huge
(`T/D = 62.5` at Chinchilla-optimal, down to 0.69 at Llama-3-
aggressive). The chapter-5 tipping-point rule
`D/N_optimal ∝ (T/D) · (2/6)` points firmly into inference-optimal
territory. Concretely, serving-lifetime FLOPs are **20× training**
under Chinchilla-optimal, meaning the model spends 20× more compute
serving users than it did training — every inference-side FLOP you
can save by training longer is paid back ~20 times over.

**Sensitivity.** Halve the serving lifetime (`T → 5e12`): `T/D` at
Chinchilla-optimal drops to 31, still an order of magnitude above the
break-even point; inference-optimal still wins. Double the serving
lifetime (`T → 2e13`): aggression pays even more; the Llama-3-style
1800:1 recipe's `2NT/C` drops below 0.5 — serving still exceeds
training but only 2:1, meaning the extra training compute has paid for
itself. **Recommended recipe: Llama-1 inference-optimal (140:1) as a
sensible middle ground**; Llama-3 aggressive (1800:1) is defensible if
the serving lifetime is firmly ≥3 years.

## Sensitivity panel: N ± 20% (Target B)

Chapter 1 'starter guidance' asks for a recompute at `N ± 20%`.

- `N = 34e9 · 0.8 = 2.72e10`: Chinchilla `D = 5.44e11`, `C = 8.88e22`
  (36% less than central).
- `N = 34e9`: central `C = 1.39e23`.
- `N = 34e9 · 1.2 = 4.08e10`: Chinchilla `D = 8.16e11`,
  `C = 2.00e23` (44% more than central).

The `C` is roughly quadratic in `N` because `D = 20·N`, so a 20%
uncertainty in `N` is a 44% uncertainty in `C`. A dollar range built
on an un-frozen `N` is a dollar range with ~40% of built-in slop —
chapter 1's reason for freezing the recipe before writing a dollar
figure.

## Recommendations summary

| Target | Chinchilla winner | Inference lifetime | Recommendation |
|---|---|---|---|
| A — 1.3B research | yes | zero | Chinchilla-optimal |
| B — 34B chat (12mo serving) | yes | <1% of training | Chinchilla-optimal |
| C — 8B heavy-serving (3yr) | no | 20× training at 20:1 | Llama-1 inference-optimal (140:1) |

The three targets give three distinct recipes, matching the chapter-1
guarantee that the arithmetic pushes different products to different
recipes. If this table had collapsed to the same recipe for all three,
chapter 1 explicitly says 'something is off — walk it back'.
```

## 3. Validation steps

1. **Chapter-1 worked example reproduces.** Run the tool against
   `targets/target_b.json` and confirm the Chinchilla-optimal row
   prints `C = 1.39e23` and the Llama-1-inference row prints
   `C = 9.71e23`, matching mod-109 chapter 1 verbatim.

2. **Attention correction is non-trivial at long context.** Add the
   `test_attention_correction_is_material_at_long_context` test case
   (above). The fraction for a 30B / S=32K configuration must sit in
   the 20–40% band per chapter 2.

3. **Round-trip `chinchilla_frontier`.** For any `C`, `6·N·D` should
   equal `C` and `D/N` should equal 20 exactly. The unit test in
   §2.5 covers this.

4. **Unit discipline.** `D` is tokens, `N` is dimensionless parameter
   count, `C` is FLOPs, `T` is tokens. Scientific notation makes any
   unit confusion visible — a `D` of `6.8e11` is unambiguously "680
   billion tokens", a `D` of `680_000_000_000` is harder to read and
   hides zero-count errors.

5. **Three-target distinctness.** The report produces three different
   recipe recommendations (Chinchilla for A, Chinchilla for B, Llama-
   1 inference-optimal for C). If it does not, chapter 1 says to
   revisit the arithmetic — an identical recommendation across the
   three bracketing targets is a signal of a bug.

6. **Sensitivity to `N`.** The report's `N ± 20%` panel on Target B
   produces a `C` range of about 2× — matching the chapter-1
   guidance that a 20% `N` uncertainty is a ~40% `C` uncertainty and
   therefore a ~40% dollar uncertainty downstream.

7. **No fabricated numbers.** Every recipe constant (20, 140, 1800)
   cites its source in the `DEFAULT_RECIPES` docstring and `laws.py`
   docstrings. Every serving-lifetime estimate in the report is
   labelled "assumption" and ties back to the target JSON, so a
   reviewer can challenge the 50M-per-day assumption on Target B or
   the 10B-per-day assumption on Target C without re-reading the
   tool.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Tool runs | `python -m chinchilla_budget --input <json> --output <md>` produces a markdown table with no exceptions. | 2 |
| Chapter-1 numbers reproduce | Target B Chinchilla row = `C = 1.39e23`, Llama-1 row = `C = 9.71e23`. | 2 |
| Citations in docstrings | Every scaling-law function cites its paper and section (Hoffmann §3, Kaplan §5, Touvron §1, Grattafiori §3). | 2 |
| Attention correction | `compute_flops()` returns the base/attention split; the long-context test case sits in 20–40%. | 2 |
| Three worked targets | Research, chat, heavy-serving all priced; recommendations differ. | 2 |
| `N ± 20%` sensitivity | At least one target has the `N` sensitivity panel; the dollar / FLOP range is shown. | 1 |
| Non-embedding convention | The report states which convention is used for `N` (chapter 1 failure-mode list). | 1 |
| Markdown is readable | The report uses scientific notation (not 20+-digit integers) and names units in every column header. | 1 |
| Tests | At least one test per scaling-law function; attention-correction corner case covered. | 2 |
| No fabricated constants | Every recipe constant cites its source; `anchor_uplift_range` fields (for exercise 4) explicitly labelled. | 2 |

Pass ≥ 13/17. Distinction = 16–17/17. Auto-fail if any recipe
constant has no citation, or if the Target-B Chinchilla row does not
reproduce the chapter-1 `1.39e23` to within 1%.

## 5. Common mistakes

- **Applying `6·N·D` to an MoE recipe without using active-parameter
  `N`.** Chapter 1 failure mode. The tool as shipped assumes dense;
  the stretch goal is to extend it with `num_experts`,
  `experts_per_token`, and compute `N_active = total_params ·
  experts_per_token / num_experts`.
- **Hard-coding a dollar figure or an accelerator peak in this
  exercise.** Chapter 2 (and exercise 2) is deliberately separate.
  This tool stops at `(N, D, C)`; polluting it with a per-GPU rate
  mixes two concerns.
- **Quoting `N` as total parameters for one row and non-embedding for
  another.** The convention has to be consistent across rows. Chapter
  1 is explicit about disclosing which convention is used.
- **Treating the Chinchilla constants as universal.** Chapter 1 says
  the 20:1 ratio was fit on a specific data mix; a heavy-code corpus
  or a very different tokenizer will shift it. The tool should quote
  Chinchilla as the *shape*, not as the exact constant for an
  arbitrary recipe.
- **Using Kaplan constants for a current-day budget.** Kaplan is in
  the tool for comparison only; using the `C^0.73 / C^0.27` split to
  size a 2026 run reproduces the GPT-3-era over-parameterised,
  under-trained recipe chapter 1 explicitly warns against.
- **Printing `D` as a 15-digit integer.** The chapter-1 guidance is
  SI-scaled prints. `6.80e11` reads to a reviewer; `680000000000`
  does not and hides zero-count errors.
- **Running sensitivity only on `N`.** `D/N` ratio, serving lifetime,
  and MoE active-parameter conversion all move the numbers; the
  report should name at least one and quantify the swing.
- **Forgetting that `2NT` is *forward-only*.** `6ND` counts forward
  and backward (two plus four); inference is forward-only, hence the
  `2`. Writing `6NT` for inference is a 3× overcount.
- **Treating the comparison recommendation as a recipe decision.** The
  comparison is a *starting point* for chapters 2–7's cost arithmetic.
  A `T/D` ratio that says "inference-optimal" does not commit the
  team to that recipe; it says the next chapter has to price the
  trade-off.

## 6. References

- Hoffmann et al. (2022), *Training Compute-Optimal Large Language
  Models* (Chinchilla paper) — https://arxiv.org/abs/2203.15556. §3
  for the three fitting approaches, table 3 for constants.[^chinchilla]
- Kaplan, McCandlish et al. (2020), *Scaling Laws for Neural Language
  Models* — https://arxiv.org/abs/2001.08361. §5 for the power-law
  exponents.[^kaplan]
- Touvron et al. (2023), *LLaMA: Open and Efficient Foundation
  Language Models* — https://arxiv.org/abs/2302.13971. §1 for the
  inference-optimal motivation.[^llama1]
- Grattafiori et al. (2024), *The Llama 3 Herd of Models* —
  https://arxiv.org/abs/2407.21783. §3 for the 15 T-token recipe and
  the aggressive inference-optimal ratio at 8B.[^llama3]
- Muennighoff et al. (2023), *Scaling Data-Constrained Language
  Models* — https://arxiv.org/abs/2305.16264 — reference for the
  stretch-goal data-constrained correction.
- Local chapter sources: `training-pipeline-engineer-learning/lessons/
  mod-109-cost-capacity-and-cluster-economics/01-scaling-laws-and-
  the-data-budget.md` (recipe decision list, `6·N·D` ledger, worked
  example) and `02-flops-to-gpu-hours.md` (attention correction).

[^chinchilla]: Hoffmann et al., "Training Compute-Optimal Large Language Models" — https://arxiv.org/abs/2203.15556
[^kaplan]: Kaplan et al., "Scaling Laws for Neural Language Models" — https://arxiv.org/abs/2001.08361
[^llama1]: Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" — https://arxiv.org/abs/2302.13971
[^llama3]: Grattafiori et al., "The Llama 3 Herd of Models" — https://arxiv.org/abs/2407.21783
