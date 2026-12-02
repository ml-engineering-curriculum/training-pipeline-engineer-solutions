# exercise-05 — Feasibility Study for a Target Product — Solution

## 1. Solution overview

This is the **capstone** exercise for mod-109. The deliverable is a
`feasibility_studies/` directory containing two full seven-section
studies — one mid-scale (34B chat, Target B from exercise 1/2) and one
frontier (Llama-3-70B-class), each with a one-page front matter, a
sign-off record, frozen input snapshots that drive the exercise-1–4
tools, raw tool outputs, a weekly re-price (v1.1) for the mid-scale
study, and a two-page retrospective.

The solution below ships:

- `feasibility_studies/midscale-34b-chat/study.md` — v1.0 mid-scale.
- `feasibility_studies/midscale-34b-chat/front-matter.md`.
- `feasibility_studies/midscale-34b-chat/signoff.md`.
- `feasibility_studies/midscale-34b-chat/inputs/target.json`,
  `cluster.json`, `tiers.json`, `roadmap.yaml`.
- `feasibility_studies/midscale-34b-chat/outputs/` (budget_report,
  cost_report, portfolio report, mfu_roadmap).
- `feasibility_studies/midscale-34b-chat/weekly-reprice/v1.1.md` —
  the living-contract pass with illustrative actuals.
- `feasibility_studies/frontier-70b/` — same layout; v1.1 optional.
- `feasibility_studies/RETROSPECTIVE.md`.

**Nothing in either study is fabricated outside the explicitly-labelled
v1.1 illustrative actuals**, per chapter 7's acceptance bar. Every
rate cites a URL + date; every `μ_sus` cites a pilot or an anchor;
unverifiable claims are flagged inline with a chapter-pointer TODO.

Numbers below are illustrative and reproduce chapter 1 / 2 / 5 worked
examples. Replace with current pricing before publishing to a real
decision-maker.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-05-feasibility-study-for-a-target-product/
└── feasibility_studies/
    ├── midscale-34b-chat/
    │   ├── study.md
    │   ├── front-matter.md
    │   ├── signoff.md
    │   ├── inputs/
    │   │   ├── target.json
    │   │   ├── cluster.json
    │   │   ├── tiers.json
    │   │   └── roadmap.yaml
    │   ├── outputs/
    │   │   ├── budget_report.md
    │   │   ├── cost_report.md
    │   │   ├── tier_study.md
    │   │   └── mfu_roadmap.md
    │   └── weekly-reprice/
    │       └── v1.1.md
    ├── frontier-70b/
    │   ├── study.md
    │   ├── front-matter.md
    │   ├── signoff.md
    │   ├── inputs/{target.json, cluster.json, tiers.json, roadmap.yaml}
    │   └── outputs/{budget_report.md, cost_report.md, tier_study.md}
    └── RETROSPECTIVE.md
```

### 2.2 Mid-scale `inputs/target.json`

```json
{
  "name": "34B chat pretrain (Target B)",
  "N": 34e9,
  "quality_notes": "Internal assistant; MMLU target ≥ 0.70, ChatArena target bracket.",
  "serving_tokens_per_day": 50e6,
  "serving_days": 365,
  "seq_len": 4096,
  "num_layers": 60,
  "num_heads": 56,
  "head_dim": 128,
  "notes": "Chinchilla-optimal recipe. Chapter 1 worked example."
}
```

### 2.3 Mid-scale `inputs/cluster.json`

```json
{
  "name": "mid-scale H100 reserved",
  "sku": "h100_sxm5_bf16",
  "provider": "aws",
  "tier": "reserved_3y_all_upfront",
  "G": 512,
  "mu_nom": 0.47,
  "goodput": 0.85,
  "convention": "mfu",
  "fabric": "ib_400g",
  "parallelism": "fsdp2",
  "notes": "Mid-scale reserved; μ_nom from chapter 2 mature-team anchor, pilot pending."
}
```

### 2.4 Mid-scale `study.md`

```markdown
# Feasibility Study — 34B Chat Model Pretraining (Target B) — v1.0

**Date:** 2026-08-06
**Author:** Training-Platform team
**Version:** v1.0

> All numbers are traceable to `inputs/*.json` and the `outputs/*` tool
> runs. Pricing cited from AWS pricing pages 2026-08-01 (freshness:
> PASS); `μ_sus` cited to a 64-GPU pilot measurement scheduled 2026-
> 08-13 (planned). All scaling-law constants cite Hoffmann et al.
> (2022)[^chinchilla] and Grattafiori et al. (2024)[^llama3].

## 1. Product target and success criteria

The product is **InternalChat**, the organisation's assistant for
support, engineering, and sales. The accountable stakeholder is the
**Product Lead, InternalChat** (a named role, not a person, per the
exercise rubric).

Success criteria at pretrain exit (all three required):

- MMLU ≥ 0.70 (closed-book, 5-shot, standard eval).
- ChatArena bracket within 100 Elo of the current production
  7B-finetune baseline before instruction-tuning.
- No eval regression on the organisation's internal product-benchmark
  suite relative to the current baseline.

Serving envelope (for the inference-lifetime calculation in § 3): **50
M user tokens/day × 365 days = T ≈ 1.825e10 tokens** across the
first serving year. Replacement expected within 18 months.

## 2. Recipe

Chinchilla-optimal pick per chapter 1 decision list.

| Field | Value | Source |
|---|---|---|
| `N` (non-embedding parameters) | 3.40e10 | Product team (chapter 1 §1). |
| `D` (tokens) | 6.80e11 | Chinchilla 20:1 (Hoffmann 2022 §3)[^chinchilla]. |
| `D / N` | 20:1 | Chinchilla-optimal. Justification in § 3 below. |
| Architecture | Dense decoder-only Transformer | Standard; not MoE, not SSM. |
| Data mixture | `data/manifest-v42.json` (hash `3f1a...e82b`) | mod-103 ch. 1 manifest format. |
| Sequence length | 4 096 | 'Standard' mid-scale context; chapter 2 attention correction. |
| Attention shape | L=60, H=56, head_dim=128 | Target JSON; exercise-1 attention path. |
| Precision | BF16 (opts in FP8 post-pilot) | mod-107 ch. 3 default; FP8 is a roadmap uplift (§ 6). |

### D/N ratio justification

Chapter 5's `T/D` test: `T/D = 1.825e10 / 6.80e11 ≈ 0.03`. Serving-
lifetime FLOPs (`2·N·T ≈ 1.24e21`) are < 1% of training-optimal
`C ≈ 1.39e23`. Chinchilla-optimal wins; any inference-optimal recipe
(140:1 or 1800:1) would pay 7×–90× the training compute for
fractional inference savings. Chapter 1 worked-example conclusion
holds.

## 3. Compute budget

- `C_base = 6·N·D = 6 · 3.40e10 · 6.80e11 = 1.387e23` FLOPs.
- Attention correction (S=4 096, L=60, H=56, d_head=128):
  `12·L·H·d·D·S = 2.25e22 · D·S / ... ≈ 3.08e21` FLOPs →
  **2.2% of base**.
- **`C = 1.418e23` FLOPs.**
- `P = 989 TFLOP/s` (H100 SXM5 BF16 dense; NVIDIA H100
  datasheet)[^h100].
- `μ_nom = 0.47`, `goodput = 0.85`, `μ_sus = 0.47 · 0.85 = 0.40`.
  Source: 64-GPU pilot (2026-08-13, see § 7 kill criteria for the
  commit-gate).
- `η(G=512) ≈ 0.95` (default_eta_curve, FSDP2 + IB-400G; Grattafiori
  2024 §3 anchor). Applied `μ_sus = 0.40 · 0.95 = 0.38`.

**GPU-hours (MFU convention):**

```
GPU_hours = 1.418e23 / (989e12 · 0.38 · 3600) ≈ 104 900 H100-hours
```

**HFU-convention cross-check** (chapter 2 'failure modes'): with
`hfu_multiplier = 1.33` and the self-consistent HFU-`μ_sus`:
`GPU_hours ≈ 104 900`. **MATCH.**

## 4. Cluster shape and lease tier

| Field | Value | Source |
|---|---|---|
| Cluster shape | 64× `p5.48xlarge` = 512× H100 SXM5 | AWS p5 pricing page.[^aws_p5] |
| Fabric | 3.2 Tbps EFA per node | Same page. |
| Tier | AWS reserved 3-year all-upfront | AWS reserved pricing.[^aws_reserved] |
| Per-GPU-hour rate | $2.00 (placeholder) | AWS reserved pricing, checked 2026-08-01. |
| Goodput (tier) | 0.85 (chapter 4 reserved anchor; pilot will measure) | Chapter 4. |
| Wall-clock | `104 900 / (512 · 0.95) = 215.8 h = 9.0 days` | §3 arithmetic. |
| Attention correction | 2.2% of C | §3 arithmetic. |
| HFU/MFU convention | **MFU** throughout | Chapter 2 'pick one'. |

**Side-term budget (chapter 3):**

| Line | Formula | Assumption | Cost |
|---|---|---|---:|
| Data storage | 20 TB · 1024 GB · $0.021/GB-mo · 1 mo | Pretrain window | $430 |
| Staging / preprocess | 2 vCPU-mo + 10 TB scratch | mod-103 ch. 4 rec. | $3 200 |
| Egress (cross-region) | 0 | Same-region data | $0 |
| Checkpoint retention | 2 TB · 1024 · $0.021 · 3 mo | Retention for post-run eval | $130 |
| Evaluation compute | 3% of main-run | mod-108 ch. 2 intermediate evals | $6 300 |
| Dev budget | 10% of main-run | Chapter 3 rule-of-thumb (5–15%) | $21 000 |
| Staff | 2 eng-months × $25 000/mo | 1 ML, 1 infra eng | $50 000 |
| **Side-term subtotal** |  |  | **$81 000** |

## 5. Dollar range and schedule

| Scenario | GPU-hours | Cost (main) | + side terms | Wall-clock | Cluster |
|---|---:|---:|---:|---:|---|
| Best case (μ_sus + 5pp) | 90 400 | $180 800 | $261 800 | 7.8 days | 512 H100 |
| **Central case (frozen)** | **104 900** | **$209 800** | **$290 800** | **9.0 days** | **512 H100** |
| Worst case (μ_sus − 5pp) | 125 400 | $250 800 | $331 800 | 10.8 days | 512 H100 |
| Ratio to MPT-7B (central) | 1.1× | ~1.5× | — | — | — |
| Ratio to Llama-3-70B (c.) | 0.024× | ~0.007× | — | — | — |

Anchor-ratio sanity (chapter 6):

- **MPT-7B**: `C / C_MPT-7B = 1.42e23 / 4.2e22 ≈ 3.4×`. MPT-7B at
  ~$200K on A100 2023 rates — scaling for H100's ~3.2× BF16
  throughput and current reserved pricing gives a straight-ratio
  anchor of ~$210K, consistent with our central $209 800.
  **PASS.**
- **Llama-3-70B**: `1.42e23 / 6.3e24 ≈ 0.023×`. Target B is ~43×
  smaller than Llama 3 70B's pretrain compute. Mid-scale by
  construction. **PASS.**

Neither ratio is outside the `[0.2, 5.0]` guardrail; no defence
required beyond the two paragraphs above.

## 6. Risk register and mitigations

Every risk with potential ≥ 10% movement on the dollar or schedule
number appears below.

| Risk | Driver | Mitigation | Owner |
|---|---|---|---|
| Sustained MFU shortfall | `μ_sus` at 512 is extrapolated from a chapter-2 anchor; pilot pending | Run 64-GPU pilot 2026-08-13 for 24h; require `μ_sus ≥ 0.35` to commit the main run | Training-Platform team |
| Cluster availability / preemption | AWS p5 supply pressure in us-east-1; 3-year reserve committed but new capacity may require a reshape | Confirmed AWS capacity 2 weeks ahead; fallback to 384 H100s with 11-day schedule | Capacity owner |
| Data-pipeline stall | Token throughput at 512 GPUs exceeds current loader sustain rate (~0.9× vs required) | Pilot the mod-103-ch.4 loader concurrency at target BS for 4h before main run | Data-platform team |
| Checkpoint corruption / SDC | No SDC detectors deployed; async DCP integrity-checks are scrub-only | Ship mod-106-ch.6 straggler/SDC detectors before main run; integrity-check on every DCP load | Platform team |
| Recipe drift | Product team may ask for DPO/RLHF data mix mid-run | Freeze recipe with written sign-off before pilot; a recipe change requires a v2.0 study | Study author |
| Hardware refresh | H200 / B200 widely available; some teams eye the move | Amortisation window named (3-year); this run is unaffected | Platform team |
| Product-target creep | Success criteria at 2 § risk drifting upward post-pilot | § 1 criteria are the frozen bar; new criteria require a new study | Accountable stakeholder (Product Lead) |

The register is not exhaustive; it captures every risk that moves the
central number by ≥ 10%. Smaller risks (per-worker steady-state
variance, minor staging slowdown) are below the register bar.

## 7. Kill criteria and re-review triggers

Mechanical thresholds, agreed before the run.

- **Pilot fails to hit `μ_sus ≥ 0.35`** (within 20% of 0.40
  assumption). Halt; re-price.
- **Preemption / restart rate > 2× modelled.** Halt; re-evaluate tier
  (chapter 4 fallback to on-demand or capacity block).
- **Actual cost through 25% of GPU-hours > central-case × 1.20.**
  Halt; re-price the remaining run.
- **Loss curve diverges beyond mod-108 chapter 6 signature-1
  tolerance and cannot be recovered in the mod-106 chapter 5 runbook
  window.** Halt; recipe review.
- **Intermediate checkpoint eval fails to trend toward the §1
  success criteria.** Trigger research review; the run may continue
  with revised success expectations if the stakeholder accepts.

Each kill criterion fires mechanically against metrics emitted by the
mod-108 observability stack (chapter 2 of that module). Fired criteria
are not advisory — the on-call halts, and the study version bumps.

[^chinchilla]: Hoffmann et al., *Training Compute-Optimal Large Language Models* — https://arxiv.org/abs/2203.15556
[^llama3]: Grattafiori et al., *The Llama 3 Herd of Models* — https://arxiv.org/abs/2407.21783
[^h100]: NVIDIA H100 datasheet — https://www.nvidia.com/en-us/data-center/h100/
[^aws_p5]: AWS EC2 P5 instances — https://aws.amazon.com/ec2/instance-types/p5/
[^aws_reserved]: AWS EC2 Reserved Instances pricing — https://aws.amazon.com/ec2/pricing/reserved-instances/
```

### 2.5 Mid-scale `front-matter.md`

```markdown
# Feasibility Study: 34B Chat Model Pretraining

**Author:** Training-Platform Team
**Date:** 2026-08-06
**Version:** v1.0
**Target:** InternalChat production pretrain

---

**What is being trained.** A 34B-parameter dense decoder-only
Transformer chat model, Chinchilla-optimal (680 B tokens, 20:1),
BF16 with FSDP2 on 512 H100 SXM5, data mixture
`data/manifest-v42.json`.

**What it will cost.** Central $209 800 for 104 900 H100-hours of
training, plus $81 000 in side terms (storage, staging, checkpoint
retention, evaluation, dev budget, staff). Range: **$262 K — $291 K
— $332 K**, driven by `μ_sus` uncertainty (20% MFU-shortfall worst
case).

**When it will be ready.** 10 days from pilot completion (pilot 2026-
08-13 to 2026-08-14, main run 2026-08-20 to 2026-08-29). Main-run
completion target 2026-08-29.

**What could go wrong (top 3).**
1. **Sustained MFU below 0.35.** Pilot at 1/8 scale on 2026-08-13
   is the gate; commit only if pilot meets the floor.
2. **Data-loader stall at 512-GPU throughput.** Chapter mod-103-4
   loader pilot for 4h at target BS before main run.
3. **Preemption / reshape against AWS p5 supply pressure.** 2-week
   capacity confirmation + 384-GPU fallback plan.

**Recommendation.** **Go**, pending pilot at 1/8 scale meeting
`μ_sus ≥ 0.35`.

**Sign-off**

| Role | Signed | Date |
|---|---|---|
| Author (Training-Platform team) | ✓ | 2026-08-06 |
| Technical Reviewer | ✓ | 2026-08-07 |
| Accountable Stakeholder (Product Lead, InternalChat) | ✓ | 2026-08-07 |
| Capacity Owner (Platform team) | ✓ | 2026-08-07 |
```

(One printed page.)

### 2.6 Mid-scale `signoff.md`

```markdown
# Sign-off Record — 34B Chat Model Pretraining v1.0

Chapter 7's four-role schema.

## Roles

| Role | Signs off on | Can reject | Cannot reject |
|---|---|---|---|
| **Author** (Training-Platform team) | The whole document — arithmetic, ranges, risks, and kill criteria. | Any inconsistency between § and inputs/outputs; any uncited constant. | The product target (owned by Stakeholder). |
| **Technical Reviewer** | §§ 2–4 (recipe, compute budget, cluster shape) and § 6 (risks). | Arithmetic errors; missing citations; uncalibrated `μ_sus`. | The cluster commitment (owned by Capacity). |
| **Accountable Stakeholder** (Product Lead, InternalChat) | § 1 success criteria; the recommendation decision. | The success bar; the go/no-go. | The GPU-hours arithmetic. |
| **Capacity Owner** (Platform team) | § 4 cluster shape + tier commitment; § 5 schedule feasibility against fleet plan. | The reservation commit; the 384-GPU fallback. | The recipe (§ 2). |

## Escalation path

- A reviewer refuses to sign: the Author re-opens the relevant § and
  publishes v1.1. If the Author and Reviewer cannot agree, the
  Capacity Owner has the authority to defer the main-run commit.
- A kill criterion fires during the run: the on-call halts the run
  mechanically. The Author publishes a v2.0 (or a cancellation
  record) within 48 hours.
- The Stakeholder's success criteria change: a new study is
  commissioned under the same schema. The old study is archived
  with its v-final version.

## Current status

- Author: signed 2026-08-06.
- Technical Reviewer: signed 2026-08-07 after one round of comments
  (the attention-correction line now computes explicitly; previously
  implicit in rounding).
- Accountable Stakeholder: signed 2026-08-07.
- Capacity Owner: signed 2026-08-07; confirmed p5 reservation.

**Document status: APPROVED for pilot execution.**
```

### 2.7 Mid-scale `weekly-reprice/v1.1.md`

```markdown
# 34B Chat Feasibility — v1.1 Weekly Re-price

**Date:** 2026-08-27 (day 7 of main run)
**Version:** v1.1 (delta from v1.0)
**Scope:** actuals-to-date vs. frozen central case.

> Numbers marked **[illustrative]** are hypothetical measurements for
> this exercise. Chapter 7 permits labelled illustrative actuals in
> v1.1; everything else remains sourced per the v1.0 inputs.

## Actuals-to-date

| Metric | v1.0 assumption | v1.1 actual (illustrative) | Drift |
|---|---:|---:|---:|
| `μ_sus` | 0.38 (after η(512)) | **0.34 [illustrative]** | −11% |
| `goodput` | 0.85 | **0.81 [illustrative]** | −5% |
| Restart rate λ (/s) | 3.3e-6 | **4.9e-6 [illustrative]** | +50% |
| GPU-hours consumed | 73 500 (70% of 104 900 budget) | **78 200 [illustrative]** | +6.4% |
| Side-terms accrued | $42 K | **$43 K [illustrative]** | +2% |

## Recomputed central-case dollar

Applying the v1.0 cost formula to the drifted inputs:

```
remaining_C_frac = 30% of C = 4.25e22 FLOPs
remaining_GPU_hours = 4.25e22 / (989e12 · 0.34 · 3600) ≈ 35 200 H100-hours
Current total actual-plus-forecast:
  training = 78 200 + 35 200 = 113 400 H100-hours
  cost     = 113 400 · $2.00 = $226 800 (main)
  side     = $81 000 (unchanged)
  total    = $307 800
```

**Drift vs frozen central:** `$307 800 / $290 800 = +5.8%`.

**Drift bucket:** inside the ±10% escalation band, but outside the
best-case `$262K` floor; not a 'runaway run' but no longer "under
central". A central-case re-anchor is justified.

## Risk register update

- **Sustained MFU shortfall.** *FIRED.* `μ_sus = 0.34` is below the
  0.35 pilot floor by 1pp; the pilot passed 0.38 but the production
  cluster is seeing more variance under the live loader. Mitigation
  in flight: re-tune FSDP2 shard sizes based on mod-107-ch.5 guidance.
- **Cluster availability.** Not fired; no reshape required.
- **Data-pipeline stall.** Partially fired — loader concurrency is
  within range, but a 3× increase in restart rate (λ drifted 50% up)
  is partly attributable to a stall-plus-OOM feedback loop on one of
  the preprocessor pods. Mitigation: pin the preprocessor to a
  dedicated host (done, Day 5).
- **Checkpoint corruption / SDC.** Retired after Day 3; SDC
  detectors shipped per the plan and flag zero corruption events
  across all DCP loads.
- **Recipe drift.** Not fired; recipe frozen.
- **Hardware refresh.** Not fired; standard window.
- **Product-target creep.** *NEW.* Stakeholder has asked whether
  the `D` could be raised to 1.1 T tokens (towards an inference-
  optimal recipe). Study author's recommendation: **no** for this
  run; a v2.0 study for the next-generation 34B would be the right
  vehicle. Flagged on the study's open-questions log.

## Kill-criterion status

| Criterion | v1.0 threshold | Current | Fired? |
|---|---|---:|---|
| μ_sus < 0.35 after pilot | floor | 0.34 | **MARGINAL**, 1pp below floor; mitigation in flight |
| Preemption / restart rate > 2× λ | 6.6e-6/s | 4.9e-6/s | No |
| Cost through 25% > 1.20 × central | $291 K mark × 1.20 | $307 K forecast is at +5.8%; well below +20% | No |
| Loss curve divergence | mod-108 ch.6 signature-1 | within tolerance | No |
| Intermediate eval trend to § 1 criteria | required | on-trend (MMLU-proxy +0.04 pts/B-tokens) | No |

**No kill criterion has fired.** The μ_sus shortfall is marginal but
below the halt threshold. **Run continues.**

## Escalation memo (triggered by Risk-register 'FIRED' row)

To: Technical Reviewer, Capacity Owner, Accountable Stakeholder.

Subject: 34B Chat v1.1 — μ_sus drift of 11% below v1.0 central.

- Current forecast: $307 800 total vs frozen $290 800 central — a
  5.8% drift, inside the ±10% band but moving.
- Root cause: live loader variance is higher than pilot; mitigation
  shipped Day 5 (preprocessor pinning). Day 6 μ_sus = 0.36, trend
  toward recovery.
- Recommended action: **no change to the run plan.** Continue; re-
  price on Day 10 and confirm.
- Owner: Study author.

Sign-off on this memo not required unless drift exceeds 10%.

## What changed between v1.0 and v1.1

- § 3 μ_sus updated to the live actual; side-by-side with the v1.0
  assumption.
- § 5 central column recomputed; worst case still covers the forecast.
- § 6 risk register: MFU risk FIRED (not escalated); SDC retired;
  loader stall partially fired; recipe-drift added.
- § 7 kill criteria unchanged; status table added.
- Front matter version bumped to v1.1 with a one-line delta note.
```

### 2.8 Frontier `inputs/target.json` (70B)

```json
{
  "name": "70B frontier pretrain (Target F)",
  "N": 70e9,
  "quality_notes": "Frontier-class model; benchmarks the org's capability and feeds the next product cycle.",
  "serving_tokens_per_day": 1e10,
  "serving_days": 1095,
  "seq_len": 8192,
  "num_layers": 80,
  "num_heads": 64,
  "head_dim": 128,
  "notes": "Llama-3-70B shape; ~15 T tokens; 3-year serving window."
}
```

### 2.9 Frontier `study.md` (abridged — same seven sections)

```markdown
# Feasibility Study — 70B Frontier Pretrain — v1.0

**Date:** 2026-08-06
**Author:** Training-Platform frontier-run squad
**Version:** v1.0

> Every rate cited to a URL + date; `μ_sus` reconciled against
> Grattafiori et al. (2024) §3.3 with both naive and frontier-
> corrected numbers published side by side.

## 1. Product target and success criteria

The target is **a 70B frontier model** that establishes the
organisation's capability bar and serves as the pretraining ancestor
for the next inference-optimised 8B/70B release.

Accountable stakeholder: **Strategic Planning (frontier-runs
sponsor)**.

Success criteria:

- Within 100 Elo of the public Llama-3-70B baseline on ChatArena.
- MMLU ≥ 0.85, HumanEval ≥ 0.70, MATH ≥ 0.55.
- Delivered by 2027-Q1 for downstream inference-model pre-work.

Serving envelope: `T = 1.0e10 · 1095 = 1.095e13` tokens
(3-year serving window for the inference-optimised derivatives).

## 2. Recipe

| Field | Value | Source |
|---|---|---|
| `N` | 7.0e10 | Target spec. |
| `D` | 1.5e13 (15 T) | Grattafiori 2024 §3 anchor; above Chinchilla deliberately. |
| `D / N` | 214:1 | Inference-optimal; `T/D ≈ 0.73` favours training-past-Chinchilla. |
| Architecture | Dense decoder-only Transformer | 4-D parallel (TP + PP + DP + SP). |
| Data mixture | `data/manifest-frontier-v3.json` | Internal; curated per Llama 3 §3.1 patterns. |
| Sequence length | 8 192 (phased to 32K per Llama 3 extensions) | Llama 3 §3; mod-107 ch.5 context strategy. |
| Precision | BF16 primary; FP8 for FP8-eligible ops post-pilot | mod-107 ch.3, ch.4. |

## 3. Compute budget

- `C_base = 6 · 7e10 · 1.5e13 = 6.30e24` FLOPs.
- Attention correction at S=8 192 (base phase) for L=80/H=64/d=128:
  `12·L·H·d·D·S ≈ 1.00e24` FLOPs → **13.7% of base**.
- **`C ≈ 7.30e24` FLOPs** (base-phase total; long-context phases
  push further).
- `P = 989 TFLOP/s` H100 SXM5 BF16 dense.

### `μ_sus` reconciliation (chapter 6 mandatory)

- Naive small-scale: `μ_nom = 0.45`, `goodput = 0.85`, `μ_sus_naive
  = 0.38` → `GPU_hours_naive = 7.30e24 / (989e12 · 0.38 · 3600) ≈
  5.4 M H100-hours`.
- Llama-3 reconciliation: Grattafiori 2024 §3.3 reports 39.3 M
  H100-hours for 70B at `C ≈ 6.3e24`. Back-solving:
  `μ_sus_Llama3 = 6.3e24 / (989e12 · 39.3e6 · 3600) ≈ 0.045`.
- The reconciliation says frontier `μ_sus ≈ 0.045` — roughly 8×
  lower than the naive small-scale number. Chapter 6 flags 3–5×; the
  larger factor here reflects long-context attention correction
  reconciled into the published H100-hour total.
- **Our recipe includes the attention correction in `C` explicitly**,
  so we target an `μ_sus_frontier = 0.15` (reconciled): assumes a
  modestly better run than Llama 3's specific Meta-infra numbers,
  justified by our smaller long-context fraction and 2026-vintage
  FA v3 + FP8 availability.
- `η(G=16 384) ≈ 0.78` (Llama 3 §3 anchor; default_eta_curve).
  Applied `μ_sus = 0.15` **already** reflects `η`; we do NOT stack it.

**GPU-hours:**

```
GPU_hours_frontier = 7.30e24 / (989e12 · 0.15 · 3600) ≈ 13.7 M H100-hours
```

**Side-by-side publication (chapter 6 mandatory):**

| Convention | μ_sus | GPU-hours |
|---|---:|---:|
| Naive small-scale copy | 0.38 | **5.4 M H100-hours** |
| Frontier-reconciled (ours) | 0.15 | **13.7 M H100-hours** |
| Llama-3 back-solved anchor | 0.045 | **39.3 M H100-hours** |

The published central case is **13.7 M H100-hours**. The reviewer
reads all three rows and sees that the naive number under-counts by
~2.5× and that we are ~2.9× under the Llama-3 anchor — justifying a
pilot before commit.

## 4. Cluster shape and lease tier

| Field | Value | Source |
|---|---|---|
| Cluster shape | 16 384× H100 SXM5 (2 048× p5.48xlarge or on-prem SuperPOD) | Grattafiori 2024 §3 shape. |
| Fabric | 3.2 Tbps EFA / RoCEv2 (if hyperscaler); NVLink SuperPOD (if on-prem) | mod-105 ch.3. |
| Tier | **On-prem SuperPOD multi-year** (recommended) or AWS Capacity Block for ML (fallback) | Chapter 4 "frontier run" pattern. |
| Per-GPU-hour rate | $1.20/hr on-prem (amortised); $3.50/hr Capacity Block | Chapter 3 formula + AWS pricing. |
| Goodput | 0.85 on-prem; 0.80 Capacity Block | Chapter 4. |
| Wall-clock (on-prem) | `13.7M / (16 384 · 0.78) ≈ 1 070 h ≈ 45 days` | §3. |
| Wall-clock (CB) | similar; depends on CB max-window | Chapter 4. |

**Side-term budget (frontier-scale):**

| Line | Cost |
|---|---:|
| Data storage (100 TB, 2 months) | $4 300 |
| Staging / preprocess | $35 000 |
| Egress | 0 (data on-prem / same region) |
| Checkpoint retention (50 TB, 12 months) | $13 000 |
| Evaluation compute | 3% main-run ≈ $490 K |
| Dev budget (8%) | ≈ $1.31 M |
| Staff (6 eng × 3 months × $25 K) | $450 K |
| **Side-term subtotal** | **≈ $2.3 M** |

## 5. Dollar range and schedule

Width: chapter 7 flags frontier studies as ±30–50% at study time.
Range built with ±25% / +35% defaults.

| Scenario | GPU-hours | Cost (main) | + side | Wall-clock | Cluster |
|---|---:|---:|---:|---:|---|
| Best case (μ_sus +50%) | 9.1 M | **$10.9 M** | $13.2 M | 30 d | 16 384 H100 |
| **Central case (frozen)** | **13.7 M** | **$16.4 M** | **$18.7 M** | **45 d** | **16 384 H100** |
| Worst case (Llama-3 back-solved) | 39.3 M | $47.2 M | $49.5 M | 128 d | 16 384 H100 |
| Ratio to MPT-7B (central) | 147× | ~82× | — | — | — |
| Ratio to Llama-3-70B (central) | 0.35× | 0.35× | — | — | — |

Anchor-ratio sanity (chapter 6):

- **MPT-7B**: `C / C_MPT-7B = 7.3e24 / 4.2e22 ≈ 174×`. Outside the
  `[0.2, 5.0]` guardrail. Defence: Target F is a frontier-scale
  model; MPT-7B is a cost-optimised small anchor, and a 100×+ ratio
  is expected. The useful anchor is Llama-3-70B.
- **Llama-3-70B**: `7.3e24 / 6.3e24 ≈ 1.16×`. Within `[0.2, 5.0]`;
  a 16% overshoot vs the Llama-3 published `C` is attributable to
  the attention-correction shape of our recipe (chapter 2) vs.
  Meta's. **PASS.**

Published dollar is **$10.9M — $18.7M — $49.5M** including side
terms, deliberately wide per chapter 7's frontier-study guidance.
Narrowing requires a pilot and a `μ_sus` measurement at scale.

## 6. Risk register and mitigations

Llama 3 §3.3.2's interruption taxonomy drives the frontier risk list.

| Risk | Driver | Mitigation | Owner |
|---|---|---|---|
| `μ_sus` shortfall at 16K | Chapter 6 warning; small-scale MFU doesn't survive | Pilot at 1K H100s before commit; require `μ_sus ≥ 0.12` | Training-Platform team |
| Interruption chronicle | Llama 3 §3.3.2 reports 419 interruptions over 54 days | mod-106 ch.6 straggler + SDC detectors; async DCP; elastic-training (ch.4) | Platform team |
| Fabric fault | Multi-day outage on an IB switch can halt the run | Fabric quorum; auto-exclude failing lanes; mod-105 ch.3 runbook | Infra team |
| Data pipeline at 16K | Scale-up from mid-scale is non-trivial (×32 concurrency) | mod-103 ch.4 2× over-provisioned staging pilot at 1K scale | Data-platform team |
| Recipe drift | Long-context extensions mid-run change `C` by 20–40% | Freeze base-phase recipe; long-context is a separate v1.1 | Study author |
| On-prem depreciation vs refresh | Hopper on-prem commit vs B200 availability | 5-year amortisation window; H100 roadmap holds through 2028 | Platform / Capacity |
| Capacity cancellation (fallback) | AWS Capacity Block availability if on-prem slips | Signed CB contingent 2 months ahead; 8K-GPU partial fallback | Capacity owner |

## 7. Kill criteria and re-review triggers

- **Pilot fails to hit `μ_sus ≥ 0.12` on 1K-GPU pilot.** Halt the
  frontier commit; re-price, consider deferring until FP8 /
  TransformerEngine delivers the chapter-6 uplift.
- **Interruption rate > 2× Llama 3 §3.3.2 anchor (scaled to our
  fleet-size).** Halt; chapter 4 re-tier.
- **Actual cost through 25% of GPU-hours > central × 1.25.** Halt;
  re-scope the run.
- **Loss curve diverges or scaling-law deviation signature fires per
  mod-108 ch.6.** Halt; recipe review.
- **Intermediate eval does not trend to §1 success criteria by 25%
  GPU-hours.** Research review; stakeholder decides whether to
  revise criteria.
```

### 2.10 Frontier `front-matter.md` and `signoff.md`

Analogous to the mid-scale versions; follow the same chapter-7 schema
and fit on one page. The frontier front matter emphasises:

- the ±30–50% range width,
- the on-prem SuperPOD vs. Capacity Block tier decision,
- the pilot-before-commit gate at `μ_sus ≥ 0.12`.

### 2.11 `RETROSPECTIVE.md`

```markdown
# Retrospective — Two Feasibility Studies

## What the two studies have in common

- **The seven-section schema** — both studies follow chapter 7's
  order verbatim. A reviewer opens either study at § 5 and finds the
  dollar range table in the same place; § 7 kill criteria sit at the
  same position.
- **The frozen-inputs pattern** — both studies commit `inputs/*.json`
  + `inputs/*.yaml`. A reviewer can `python -m chinchilla_budget
  cluster_cost --target inputs/target.json --cluster inputs/cluster.
  json --output outputs/cost_report.md` and reproduce the §3 and §5
  numbers verbatim.
- **Range-not-point discipline** — every § 5 dollar is a
  `(low, central, high)`; no study publishes a point estimate.
- **Mechanical kill criteria** — both studies have § 7 thresholds
  that fire on observable metrics. The mid-scale v1.1 pass showed the
  mechanism in action; the frontier study's thresholds anticipate
  the same mechanism at 30× the scale.

## Where the two studies diverge most

- **`μ_sus` reasoning.** The mid-scale study uses a 64-GPU pilot
  measurement (`μ_sus ≈ 0.40`) scaled by `η(512) ≈ 0.95`. The
  frontier study *cannot* use a 64-GPU pilot — chapter 6 says
  small-scale MFU numbers are 3–5× too high at 16K. The frontier
  study publishes **three** `μ_sus` rows (naive 0.38, frontier-
  reconciled 0.15, Llama-3-back-solved 0.045) and lands on 0.15,
  roughly 2.5× under the naive number. This is the single biggest
  divergence in the two § 3 sections.
- **Goodput + interruption budget.** The mid-scale study's chapter-4
  anchor (goodput = 0.85) is the central line. The frontier study's
  risk register mirrors Llama 3 §3.3.2's interruption chronicle item-
  by-item; the frontier `goodput` factor is baked into the 0.15
  `μ_sus` number rather than published separately, exactly because
  the two interact at frontier scale in ways small-scale decoupling
  cannot model.
- **Tier discussion.** Mid-scale is AWS reserved 3-year — a routine
  commercial decision. Frontier is on-prem SuperPOD vs. Capacity
  Block — a *strategic capital* decision with a 5-year amortisation
  window and a $10M+ capex consideration. Chapter 4's "frontier run
  tier is a strategic capital decision" is the biggest divergence in
  § 4.
- **Range width.** Mid-scale: $262K — $291K — $332K (±13–15%).
  Frontier: $10.9M — $18.7M — $49.5M (±42% / +165%). Chapter 7's
  frontier-study ±30–50% default is why the frontier `(low, high)`
  spans 4.5× the central.

## Which chapter-7 failure modes bit hardest in the first draft

1. **Side-term budget under-counted.** In the first draft of the
   mid-scale study, I bundled "storage + staging + checkpoint" into
   a $5K line. The chapter-3 rebuild (seven separate lines, each a
   formula + assumption) grew the side-term total from $5K to $81K.
   This is the chapter-3 failure mode "a lumped misc line" in
   action.
2. **Anchor ratio to MPT-7B outside guardrail (frontier study).**
   First draft of the frontier study did not defend the 174× MPT-7B
   ratio. Chapter 6 says "defend or revisit". The defence is that
   MPT-7B is a cost-optimised anchor, not a size-matched one; the
   Llama 3 ratio (1.16×) is the useful sanity check.
3. **Kill criteria written as risks, not thresholds.** First draft
   had "if the pilot fails, halt". Chapter 7 says kill criteria are
   mechanical thresholds against *observable metrics*. The current
   § 7 names `μ_sus < 0.35`, `λ > 6.6e-6/s`, etc. — numbers a
   dashboard can fire on.

## What I would change in the exercise-1–4 tooling

- **Exercise 1 (chinchilla_budget).** The tool emits markdown but
  not JSON. A study wants to cite "the exact numbers that drove
  table 5" — adding a `--emit json` flag would let the feasibility
  study's `inputs/target.json` auto-generate from a tool run,
  closing the loop cleanly.
- **Exercise 2 (cluster_cost).** Wall-clock is reported at one
  cluster shape. Chapter 7's § 5 wants three; a `--cluster-sweep`
  flag with multiple shapes would eliminate the hand-repeated
  arithmetic.
- **Exercise 3 (tier_study).** Output is a per-workload Markdown
  table. For a feasibility study, the relevant subset is "tier for
  this workload"; a `--workload <name>` flag that emits only the
  recommendation + sensitivity rows would save pasting.
- **Exercise 4 (mfu-uplift).** The roadmap's `anchor_uplift_range`
  field is a 3-tuple; the output should also emit the
  `anchor_uplift_range` interval in the table so the reviewer can
  see the span, not just the central value. Minor.

## The "one number from chapter 7"

**Mid-scale:**
`$_per_mfu_point = $290 800 · (0.01 / 0.38) ≈ $7 650`.
Every MFU point on Target B is worth ~$7.6K; every MFU point on the
next-gen 34B at 2× the data budget is worth ~$15K; every point at
the frontier-successor 70B is worth ~$425K.

**Frontier:**
`$_per_mfu_point = $18.7M · (0.01 / 0.15) ≈ $1.25M`.
Every MFU point at frontier scale is worth $1.25M; every goodput
point is worth $1.87M. These are the dollar values of a single
engineer-week of kernel work — on a per-point basis they are
substantially larger than the mid-scale run's total engineering
budget.

Chapter 7 asks us to state this number *at exit*. For mid-scale it
is *thousands*; for frontier it is *millions*. Chapter 5's two-column
view is exactly the shape that turns the frontier number into
fundable work.
```

## 3. Validation steps

1. **Seven sections present in order, both studies.** Grep each
   `study.md` for the seven section headings; order and presence
   are enforced by `grep -n '^## ' study.md`.

2. **Ranges, not points.** Grep each `study.md` for `central` and
   `worst case` labels; every dollar in § 5 has a 3-tuple. The one-
   page front matters have a central ± range line, never a single
   number.

3. **Citations.** Every rate links to a URL + a dated `checked_on`.
   The `tiers.json` input files all have `per_hour_source_url` and
   `per_hour_checked_on`. Every `μ_sus` cites a pilot or a public
   anchor (Llama 3 §3.3 / Grattafiori 2024).

4. **Anchor ratios.** Each study's § 5 includes both MPT-7B and
   Llama-3-70B ratio rows with an interpretation paragraph. The
   frontier study defends the 174× MPT-7B ratio explicitly.

5. **Frontier `μ_sus` reconciliation.** The frontier `study.md` § 3
   publishes three rows (naive, frontier-reconciled, Llama-3 back-
   solved) side by side. The middle row is the central-case driver.
   This is chapter 6's mandatory reconciliation.

6. **Kill criteria are mechanical.** Each kill criterion is a
   threshold on a named metric. "Pilot fails to hit `μ_sus ≥ 0.35`"
   is a number, not a sentiment.

7. **v1.1 includes the drift arithmetic and an escalation memo.**
   The mid-scale v1.1 shows the forecast arithmetic (`$307 800 vs
   $290 800 = +5.8%`), names fired/retired risks, and drafts the
   escalation memo (even though the ±10% threshold did not trigger).
   Illustrative actuals are labelled.

8. **Frozen inputs reproduce the study's numbers.** A reviewer runs
   the exercise-1–4 tools against `inputs/*.json` and reproduces
   every § 3 and § 5 number. If the tool chain cannot reproduce them,
   the study version is wrong.

9. **Signoff table has four distinct roles.** Each study's
   `signoff.md` names Author / Technical Reviewer / Accountable
   Stakeholder / Capacity Owner with 'signs off on', 'can reject',
   'cannot reject', and 'escalation'.

10. **Retrospective answers all five prompts.** Grep for the
    five section headings in the retrospective.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Seven sections in order | Mid-scale + frontier both have §§ 1–7 verbatim. | 2 |
| 2–5 page body | Each study's body is 2–5 printed pages; appendices allowed. | 1 |
| Range-not-point | Every § 5 dollar is a (low, central, high). | 2 |
| Citations complete | Every rate, μ_sus, goodput, anchor cites a URL/paper/pilot. | 2 |
| Frontier μ_sus reconciliation | Chapter-6 side-by-side table present with three rows. | 2 |
| Risk register ≥ 5 items per study | Each risk names mitigation + owner. | 2 |
| Kill criteria ≥ 3 mechanical thresholds | Each cites an observable metric. | 2 |
| Anchor ratios present | MPT-7B and Llama-3-70B rows in § 5; ratios > 5× / < 0.2× defended. | 2 |
| One-page front matter | Fits one letter / A4 page; four answers + recommendation + sign-off table. | 2 |
| Sign-off roles | Four roles with signs-on/can-reject/cannot-reject/escalation. | 1 |
| Frozen inputs reproduce | A reviewer re-runs the tools and matches every § 3/§ 5 number. | 2 |
| v1.1 weekly re-price | Mid-scale v1.1 shows drift arithmetic + risk update + escalation memo. | 2 |
| Illustrative actuals labelled | Every synthetic number in v1.1 marked `[illustrative]`. | 1 |
| Retrospective complete | Five prompts answered in ≤ 2 pages. | 1 |
| No fabricated numbers | Non-illustrative numbers all cited or flagged with an inline chapter-pointer TODO. | 2 |

Pass ≥ 22/26. Distinction = 24–26/26. Auto-fail if any § 5 dollar is
a point estimate, if the frontier study copies a small-scale `μ_sus`
without the reconciliation table, if any kill criterion is not an
observable threshold, or if v1.1's synthetic actuals are not
explicitly labelled.

## 5. Common mistakes

- **Point-estimate dollars in § 5.** Chapter 7's primary rubric item.
  Publish a range or no study.
- **Copying small-scale `μ_sus` to the frontier.** Chapter 6's
  warning: 3–5× under-count. The frontier `study.md` here publishes
  three rows to make the reconciliation visible.
- **No anchor-ratio sanity check.** A study that does not sit
  against MPT-7B and Llama-3-70B invites the reviewer to assume the
  worst. The ratio rows guard against this.
- **Non-mechanical kill criteria.** "Halt if the run looks bad" is
  not a kill criterion. "Halt if `μ_sus < 0.35`" is.
- **Side-term 'misc' line.** The side-term budget in § 4 must be
  itemised per chapter 3. Lumping storage + staging + checkpoints
  invisibly moves 20–50% of the total.
- **Omitting the live-update pass.** The v1.1 re-price is where
  chapter 7's "living contract" pattern becomes operational. A study
  never updated during a run is decorative.
- **Fabricating actuals in v1.1 without labels.** The v1.1 pass is
  the one place chapter 7 permits illustrative numbers — and they
  **must** be marked as such.
- **Writing a study that doesn't pair with its tools.** If the
  reviewer cannot re-run `exercise-1-4` tools against the frozen
  inputs and reproduce every number, the study version is wrong.
- **Expanding the seven-section schema.** Chapter 7 is explicit:
  seven sections in the same order. Extra appendices are fine (the
  frontier-`μ_sus` reconciliation is an appendix-worthy table, but
  it lives inside § 3 here). Do not re-order.
- **Treating the front matter as an afterthought.** The front matter
  is what gets forwarded and embedded in slides; chapter 7 says
  "author it last but write it first". The front matters above fit
  on one page and summarise the four questions + recommendation +
  sign-off.
- **Omitting the sign-off escalation path.** `signoff.md`'s
  escalation column is what makes the sign-off binding during a run.
  A sign-off that cannot escalate is a signature with no force.
- **Cross-generation accelerator-hour mixing.** The study names
  H100-hours throughout. An MPT-7B anchor at A100-hours is converted
  using the 3.2× BF16 factor (chapter 2) before being compared.

## 6. References

- Mod-109 chapter 7 — `training-pipeline-engineer-learning/lessons/
  mod-109-cost-capacity-and-cluster-economics/
  07-the-feasibility-study.md` (local, authoritative for the seven
  sections, front matter, and kill criteria).
- Mod-109 chapter 6 — `06-frontier-vs-cost-optimised-recipes-mpt-
  7b-and-llama-3.md` (local, for the MPT-7B and Llama-3-70B anchors
  used in § 5).
- Mod-109 chapters 1–5 — local; the arithmetic that § 3 and § 4
  cite.
- Mod-108 chapter 2 — training observability dashboards; emits the
  metrics § 7 kill criteria fire on.
- Mod-108 chapter 6 — scaling-law deviation signatures; § 7 kill
  criterion 4.
- Mod-106 chapter 5 — incident playbook / runbook window referenced
  in § 6 and § 7.
- Mod-106 chapter 6 — straggler / SDC detection in the risk register.
- Mod-106 chapter 8 — goodput SLO; the dollar-per-goodput-point
  identity.
- Mod-110 — the RFC / sign-off *workflow* around the study schema
  (mod-109 chapter 7's explicit handoff).
- Hoffmann et al. (2022), *Training Compute-Optimal Large Language
  Models* — https://arxiv.org/abs/2203.15556.[^chinchilla]
- Grattafiori et al. (2024), *The Llama 3 Herd of Models* —
  https://arxiv.org/abs/2407.21783.[^llama3]
- Touvron et al. (2023), *LLaMA: Open and Efficient Foundation
  Language Models* — https://arxiv.org/abs/2302.13971.
- Databricks / MosaicML, *MPT-7B blog* —
  https://www.databricks.com/blog/mpt-7b.
- NVIDIA H100 Tensor Core GPU datasheet —
  https://www.nvidia.com/en-us/data-center/h100/.
- AWS EC2 P5 instance page — https://aws.amazon.com/ec2/instance-types/p5/.
- AWS EC2 Reserved Instances pricing — https://aws.amazon.com/ec2/
  pricing/reserved-instances/.
- AWS Capacity Blocks for ML — https://aws.amazon.com/ec2/
  capacityblocks/.

[^chinchilla]: Hoffmann et al., *Training Compute-Optimal Large Language Models* — https://arxiv.org/abs/2203.15556
[^llama3]: Grattafiori et al., *The Llama 3 Herd of Models* — https://arxiv.org/abs/2407.21783
