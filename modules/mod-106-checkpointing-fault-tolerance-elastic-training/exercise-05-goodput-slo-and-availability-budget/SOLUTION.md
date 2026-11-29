# exercise-05 — Goodput SLO and Availability Budget — Solution

## 1. Solution overview

This is a **writing + math** exercise. The deliverable is a four-part
document: a one-page SLO leadership can sign off on, and three
engineering appendices that make the measurement, policy, and arithmetic
concrete.

The solution below ships:

- `slo.md` — the one-page SLO spec.
- `appendix-a-measurement.md` — the emitter wiring.
- `appendix-b-error-budget-policy.md` — the three-band policy.
- `appendix-c-worked-numbers.md` — the arithmetic with worked example
  numbers the learner replaces with their own.

The SRE vocabulary (SLI, SLO, SLA, error budget, error-budget policy)
is used verbatim from the Google SRE Book.[^sre-slo] The goodput
definition follows PaLM §5 and the Llama 3 numbers come from the
published §3.3.2.[^palm][^llama3]

Nothing in the SLO invents measurement infrastructure. Every emitter
that does not yet exist on the learner's platform is explicitly labeled
"TODO — owner <name>, by <date>" in appendix A.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-05-goodput-slo-and-availability-budget/
├── slo.md
├── appendix-a-measurement.md
├── appendix-b-error-budget-policy.md
└── appendix-c-worked-numbers.md
```

### 2.2 `slo.md` — the one-page SLO

```markdown
# Training Goodput SLO — <platform name>

**Audience:** platform leadership + stakeholder teams.
**Owner:** <Training Platform team>, <escalation rotation>.
**Effective:** <date>, review cadence quarterly.

## SLI definition

Fraction of allocated accelerator-hours during which a gradient was
computed, applied, and persisted via a successful DCP checkpoint.

Formally:
```
goodput_SLI = tokens_applied_and_persisted
              /
              (per_step_tokens · world_size_nominal · wall_clock_hours · 3600 / step_time_nominal)
```

The numerator counts only steps whose gradient was applied AND whose
state was captured by a DCP `future.result()` that returned success.
Rolled-back and NaN-filtered steps do NOT count.

## SLO target

- `G_actual` (P50, last <N> weeks): <value> tokens / hour.
- `G_max` (nominal, zero downtime): <value> tokens / hour.
- **`G* = <value>`** tokens / hour = **<fraction>% of `G_max`**.
- Rolling window: **28 days** (default; defended in appendix C).
- Ratchet schedule: review `G*` quarterly, raise by the observed
  P50 gain if sustained for two consecutive quarters.

## Scope

- **Covers:** flagship pretraining run on <cluster name>. Finetune
  fleet is **not** covered (separate SLO; see appendix C §4).
- **Excludes:** cluster-wide power events longer than 30 min (post-
  mortem required before counting against budget); scheduler-caused
  downtime that is attributable to a known planned maintenance
  window.

## Reporting

- Published to **<dashboard URL>** (goodput tile), refreshed hourly.
- Weekly digest to **<Slack channel>** on Monday morning.
- Monthly review in the platform reliability meeting.

## Exclusions (full list)

| Exclusion | Defense |
|---|---|
| Rolled-back steps | Gradient was computed but not retained; counting them inflates the SLI (chapter 8). |
| In-flight (not persisted) steps | Chapter 8's at-risk window — only the persisted boundary counts. |
| Cluster-wide power > 30 min | Platform cannot defend against a datacenter event; post-mortem decides whether to absorb. |
| Scheduled maintenance within published windows | Pre-notified; covered by planned-maintenance slice. |

## Burn triggers

- Healthy: < 50% consumed in the rolling window. Normal operations.
- Stressed: 50–90% consumed. Feature-work freeze (appendix B).
- Exhausted: > 90% consumed. Reliability-only mode (appendix B).

Owner for each transition: the SLI computation itself fires the
trigger; the on-call platform lead holds the authority to invoke
exceptions.

## Signatures

- Platform Lead: <name>, <date>.
- Training Science Lead: <name>, <date>.
- Infra Director: <name>, <date>.
```

One printed page. Appendices carry the rest.

### 2.3 `appendix-a-measurement.md`

```markdown
# Appendix A — Measurement wiring

The SLI has four ingredients. This appendix names each emitter, its
storage backend, and the aggregator that reads it.

## A1. Per-step tokens applied

- **Emitter:** `trainer.py` emits `step_tokens_applied` counter after
  every successful `opt.step()`. Zero for a NaN-filtered or rolled-back
  step (chapter 8 "gradient was applied" clause).
- **Metric type:** counter (monotonic).
- **Storage backend:** <Prometheus `training_tokens_applied_total`> /
  <InfluxDB measurement `training.tokens_applied`> — pick one, pin.
- **Aggregator read:** SLI aggregator reads the counter rate over the
  rolling window and multiplies by step length to recover tokens.

## A2. Allocated accelerator-hours (denominator)

- **Emitter:** scheduler (mod-104 ch. 4 patterns). Emits an allocation
  event with (`job_id`, `nodes`, `gpus_per_node`, `start`, `end`). Must
  NOT be derived from running-container-count — the SLO denominator
  is contractual capacity, not actual process count.
- **Metric type:** event stream + a gauge of current allocation.
- **Storage backend:** <scheduler event bus / allocation DB>.
- **Aggregator read:** sum allocated-GPU-seconds over the rolling
  window; divide by 3600 for hours.

## A3. Checkpoint persistence events

- **Emitter:** `trainer.py` emits `dcp_persist_success` on every
  successful `future.result()` that returns a non-error. Carries the
  step and the tokens-since-last-persist count.
- **Metric type:** counter + event (for the at-risk-window tracker).
- **Storage backend:** <same as A1>.
- **Aggregator read:** the delta between successive persist events
  bounds the at-risk window; tokens in the delta are the "eligible to
  count" tokens.

## A4. Incident stream

- **Emitter:** exercise-4 aggregator emits a state-transition event
  per (node, state); exercise-3 post-mortem template emits an incident
  event per closed incident. Both carry (`category`, `duration_sec`,
  `blast_radius_steps`).
- **Metric type:** event stream.
- **Storage backend:** <logbook store / ticketing export>.
- **Aggregator read:** maps the incident categories to the three
  budget slices (unplanned / planned / recovery-overhead).

## Aggregator

- **Name:** `goodput_sli_aggregator` — runs on <aggregator host>,
  cadence hourly.
- **Reads:** A1, A2, A3, A4 via <query API URL>.
- **Writes:** `goodput_sli` gauge to the dashboard; a weekly rolling
  burn-down to the same backend.

## Placeholders / follow-ups

| Emitter | Status | Owner | By |
|---|---|---|---|
| A1 per-step tokens applied | <present / TODO> | <name> | <date> |
| A2 allocated-GPU-seconds | <present / TODO — do NOT derive from container count> | <name> | <date> |
| A3 DCP persist events | <present / TODO> | <name> | <date> |
| A4 incident stream | <present / TODO — depends on exercise-3 post-mortem template> | <name> | <date> |

A `TODO` entry is more honest than a fictional pipeline; the SLO cannot
go green until each row is `present`.
```

### 2.4 `appendix-b-error-budget-policy.md`

```markdown
# Appendix B — Error-budget policy

The policy answers "what happens when the budget is consumed". Follows
the Google SRE Book's three-band structure.[^sre-slo]

## Healthy — < 50% of the 28-day budget consumed

- Feature work proceeds normally.
- Framework / DCP / NCCL version upgrades are allowed with the
  standard pre-release drill (exercise-02 reshape drill PASS, DCP
  resume-compat drill PASS).
- Capacity moves (adding or draining nodes for other workloads) are
  allowed.
- **Trigger authority:** the SLI itself. No vote; crossing 50% in the
  dashboard flips the band automatically.

## Stressed — 50–90% consumed

- Feature work **freezes**. Specifically: no new training-platform
  features ship; no DCP / NCCL / PyTorch minor-version upgrades.
- Bug fixes **continue**: anything flagged `reliability` in the tracker
  is still shippable.
- Incident response continues normally.
- **Exception process:** a feature can ship only with sign-off from
  <platform lead> + <training science lead>, attached to a written
  defense of why the risk is below the current burn rate.
- **Trigger authority:** SLI dashboard crossing 50%. The platform
  on-call pages the leads at the transition.

## Exhausted — > 90% consumed

- **Reliability-only mode.** Only work explicitly labeled
  `reliability` ships. No feature flags, no NCCL tunes, no capacity
  moves outside those required to recover.
- All planned maintenance is paused; the planned-maintenance slice
  is held in reserve.
- **Exit criterion:** budget recovers to < 60% consumed and stays
  there for 7 consecutive days. Exit is reviewed by <platform lead>
  before the freeze lifts.
- **Trigger authority:** SLI dashboard crossing 90%, with on-call
  page + Slack notification to <platform channel>.

## Sub-budget breach

**Policy:** a sub-budget breach is treated as a soft-stressed
transition **when the unplanned incidents slice alone exceeds 90%**,
even if the total budget is below 50%.

**Defense:** the unplanned slice is the one chapter 8 argues most
clearly degrades future goodput via on-call fatigue and tech-debt
accretion. A platform that has burned its unplanned slice but keeps
shipping features is accumulating risk that will land in the next
rolling window.

**Concretely:** if unplanned-incident downtime > `0.9 × unplanned_slice`
within 14 days, enter stressed mode for feature categories that depend
on the incident-rate assumption (e.g., no framework upgrades), even if
total budget is at 40%.

## What stays out of this policy

- Decisions about hardware procurement, allocation, or capacity size.
  Those are capacity-planning levers, not budget levers.
- Decisions about SLO *target* (`G*`). Target changes go through the
  quarterly review in `slo.md`, not through policy.
- Decisions about the exclusion list. Exclusions are amended via a
  written RFC and sign-off from the SLO signatories.

## Review cadence

- **Weekly:** burn-down reviewed in the Monday platform meeting.
- **Monthly:** policy sign-off review.
- **Quarterly:** SLO target review and ratchet.
- **Annual:** full SLO re-authoring.

[^sre-slo]: Google SRE Book, chapter 4 Service Level Objectives — https://sre.google/sre-book/service-level-objectives/
```

### 2.5 `appendix-c-worked-numbers.md`

```markdown
# Appendix C — Worked numbers

All numbers below are a worked example with *illustrative* values. The
learner replaces each with their own measurement; the formulas and
cross-check are what matters.

## C1. `G_max` — nominal maximum tokens per hour

Formula:
```
G_max = per_step_tokens · world_size_nominal · (3600 / step_time_sec)
```

Illustrative example:
- `per_step_tokens = 4_194_304` (seq_len=4096, micro_batch=1024).
- `world_size_nominal = 1024` GPUs.
- `step_time_sec = 2.5`.

```
G_max = 4_194_304 · 1024 · (3600 / 2.5)
      = 4_194_304 · 1024 · 1440
      = 6.18 × 10^12  tokens / hour
```

Pin each number to its source (step-time trace, launch command, data
recipe) so the reviewer can reproduce.

## C2. `G_actual` — observed P50 tokens per hour

Options, in decreasing order of preference:

- **Own telemetry.** If you have ≥ 8 weeks of goodput telemetry, use
  the P50 over that window.
- **First-week data.** For a new platform, use the first week of
  measurement as the anchor, and note the anchor is tentative.
- **External published anchor.** If no telemetry exists yet, use
  Llama 3 §3.3.2's published effective-training-time number as the
  anchor, and note the reference explicitly.[^llama3]

Illustrative:
- Observed `G_actual = 5.26 × 10^12` tokens / hour (85% of `G_max`).

## C3. `G*` — SLO target

Chapter 8 guidance: start slightly below `G_actual` so the platform
ships with a small positive budget, then ratchet quarterly.

Illustrative:
- `G* = 0.80 × G_max = 4.94 × 10^12` tokens / hour.
- Positive margin at launch: `G_actual − G* = 0.32 × 10^12` tokens / hour.
- Ratchet plan: review quarterly; raise toward `G_actual` in steps
  of 1–2 percentage points of `G_max` if sustained for two quarters.

## C4. Total downtime budget

Formula:
```
D_budget = (G_max − G*) / G_max · window_length
```

Illustrative with window = 28 days:
- `(G_max − G*) / G_max = 1 − 0.80 = 0.20`.
- `D_budget = 0.20 × 28 days = 5.6 cluster-days`
            `= 5.6 × 24 × 1024 GPU-hours = 137,625.6 GPU-hours`.

## C5. Budget split across chapter-8 slices

Starting point for a new-to-mature platform:

| Slice | New platform | Mature platform | Our choice | Defense |
|---|---|---|---|---|
| Unplanned incidents | 70% | 40% | <%> | Current incident rate (ex-3 harvester) |
| Planned maintenance | 20% | 40% | <%> | Upgrade cadence (DCP + NCCL + driver) |
| Recovery overhead per incident | 10% | 20% | <%> | Mean recovery time (ex-2 drill) × incident rate |

Illustrative with 60 / 30 / 10 split on the 137,625.6 GPU-hour budget:
- Unplanned: 82,575 GPU-hours.
- Planned: 41,288 GPU-hours.
- Recovery overhead: 13,762 GPU-hours.

## C6. Cross-check against Llama 3 §3.3.2

Llama 3 reported 419 unexpected interruptions over a 54-day pretraining
run on 16,384 GPUs.[^llama3] To compare on a per-GPU per-day basis:

```
rate_llama = 419 / (54 · 16_384) = 4.74 × 10^-4  incidents / GPU-day
```

Scaled to our platform (1024 GPUs, 28 days):

```
expected_incidents = 4.74 × 10^-4 · 1024 · 28 ≈ 13.6  incidents / 28 d
```

If each incident consumes a mean recovery of (illustrative) 15 min of
world-size GPU-hours:
```
recovery_cost = 13.6 · (15/60) · 1024 ≈ 3480 GPU-hours
```

Compared to our unplanned slice of 82,575 GPU-hours, the scaled-Llama-3
estimate consumes ~4% — comfortable headroom under the illustrative
split.

**Rule-of-thumb check:** if the scaled-Llama-3 expected cost exceeds
the unplanned slice, the SLO is aspirational for the first quarter.
Document the gap and set the ratchet plan accordingly; do not fabricate
a tighter number.

## C7. Units check

Every quantity carries units:

- `per_step_tokens` → tokens / step.
- `world_size_nominal` → GPUs (dimensionless per step, applied to tokens).
- `step_time_sec` → sec / step.
- `G_max`, `G_actual`, `G*` → tokens / hour.
- `D_budget` → cluster-days (and, equivalently, GPU-hours after
  multiplying by `world_size_nominal · 24`).

A goodput SLI whose numerator and denominator units do not match is
the most common authoring failure (chapter 8). Keep this table.

## C8. Sensitivity

For each number, name the elasticity:

- `step_time` improves by 10% → `G_max` improves by 11.1%.
- `world_size` changes by ±X% → `G_max` changes linearly.
- `recovery_overhead_per_incident` doubles → recovery-slice budget
  pressure doubles; unplanned slice unchanged.

The sensitivity table tells leadership what levers move the number,
and reminds engineering which chapter-2/4/6 mechanism owns which lever.

[^llama3]: Grattafiori et al., "The Llama 3 Herd of Models" — https://arxiv.org/abs/2407.21783 (§3.3.2).
```

## 3. Validation steps

1. **One-page check.** Print `slo.md` on a letter / A4 page. If it
   overflows, the one-page requirement has failed; move content into
   appendices.

2. **Glossary-free check.** Hand `slo.md` to a non-engineering reader
   (product manager, finance partner). Every term they stumble on is a
   term the SLO needs to define in line.

3. **Units check.** Sum the numerator units in C7 and divide by the
   denominator units. The result must be `tokens / hour`. Any other
   result is a math error.

4. **Formula reproducibility.** A reviewer reads C1–C5 and reproduces
   `G_max`, `D_budget`, and the slice split from the published
   numbers alone.

5. **Cross-check against Llama 3.** C6 scales the Llama 3 §3.3.2 rate
   to the learner's platform and compares against the unplanned slice.
   If the scaled number exceeds the slice, the SLO is flagged
   aspirational and a ratchet plan is published — not a quiet re-tune.

6. **Policy readability.** `appendix-b-error-budget-policy.md` is read
   aloud by a prospective trigger authority; they must be able to
   describe the three bands and the sub-budget rule without re-reading.

7. **No fabricated numbers.** Every number in slo.md and appendix C
   is either a measurement (with the emitter named in appendix A) or a
   cited external anchor (SRE Book, Llama 3, PaLM). Anything else must
   be marked `<!-- needs-measurement: ... -->` and not fabricated.

8. **Signatories check.** `slo.md` names three signatories; each has
   been given the appendix pack and has signed off (or the SLO is in
   draft).

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| One page | `slo.md` fits on one printed page with every required heading. | 2 |
| SLI vocabulary | SLI / SLO / SLA / error budget / policy terms used verbatim per the SRE Book. | 1 |
| G_max computed | `G_max` formula printed, each input pinned to a source. | 2 |
| G_actual sourced | Observed P50 or defensibly anchored (own data / first-week / Llama 3). | 2 |
| G* defended | Chosen below `G_actual`, with a ratchet schedule. | 1 |
| Rolling window | 28-day default or defended alternative. | 1 |
| Exclusions explicit | Every exclusion in a table with a one-sentence defense. | 1 |
| Appendix A emitters | 4 emitters named with storage backend + aggregator read; TODOs owner+date. | 2 |
| Appendix B three bands | Healthy / Stressed / Exhausted with trigger authority and exit criterion. | 2 |
| Appendix B sub-budget | Explicit policy for a sub-budget breach with a defense. | 1 |
| Appendix C formulas | `G_max`, `G*`, `D_budget`, slice split all shown with arithmetic. | 2 |
| Appendix C Llama 3 cross-check | Llama 3 §3.3.2 rate scaled to the learner's platform. | 2 |
| Units table | C7 units table present and consistent. | 1 |
| No invented data | Any missing input is marked `TODO` with owner+date; no fabricated %s. | 2 |
| Signatories | Three signatory rows filled or explicitly in draft. | 1 |

Pass ≥ 17/23. Distinction = 21–23/23. Auto-fail if any number in
`slo.md` cannot be traced to a measurement or a cited reference.

## 5. Common mistakes

- **Numerator/denominator unit mismatch.** The single most common
  authoring failure. Tokens / hour over GPU-hours is tempting but
  wrong: the ratio is dimensionally a density, not a fraction. Keep
  tokens-per-hour over nominal-tokens-per-hour. The C7 units table
  exists to catch this.
- **Setting `G* = 0.95 · G_max` on day 1 without the mechanisms.**
  Chapter 8 is explicit: an aspirational `G*` with no measured
  baseline fires the stressed policy every week and is ignored by
  month 2.
- **Confusing SLO with SLA.** The SLO is an internal target; the SLA
  is a contractual commitment with external consequences. The
  training platform typically has an SLO, not an SLA. Using the
  vocabulary interchangeably confuses the signatories.
- **Counting rolled-back tokens.** The gradient was computed, but the
  value was discarded. Chapter 8's definition requires "applied AND
  persisted" — counting rollbacks inflates the SLI and the policy
  trigger never fires on legitimate degradation.
- **Deriving allocated capacity from running-container count.** A
  container that OOM-crashes and relaunches was still allocated —
  the scheduler event is the truth. Deriving from live process count
  under-counts the denominator and makes the SLO look falsely good.
- **Mixing the exclusion list with the policy.** Exclusions are
  about what the SLI counts; the policy is about what we do when the
  SLI drops. Keeping them in separate appendices (A/B) keeps the
  two doors from being swapped on revision.
- **One-page spec with an open glossary.** Every term the one-pager
  uses must be defined in that page. Signatories should not need
  to flip to appendix C to understand `G*`.
- **No sub-budget policy.** A real on-call sees the unplanned slice
  burn months before the total budget is consumed. A policy that
  only triggers on the total is either too loose (letting the
  platform burn out) or too strict (never used because the total
  rarely trips).
- **Fabricating the incident mix.** Llama 3 §3.3.2 is a reference
  point, not your distribution. The cross-check in C6 is explicit
  about scaling, not copying.
- **SLO written and forgotten.** Without the quarterly ratchet + the
  weekly burn-down review, the SLO becomes a scoreboard nobody acts
  on. Chapter 8's acceptance bar is "a design tool, not a trophy".

## 6. References

- Google SRE Book, chapter 4 Service Level Objectives.[^sre-slo]
- Chowdhery et al. (2023), *PaLM: Scaling Language Modeling with
  Pathways*, §5 — goodput definition.[^palm]
- Grattafiori et al. (2024), *The Llama 3 Herd of Models*, §3.3.2 —
  reference distribution of unexpected interruptions.[^llama3]
- PyTorch, `torch.distributed.checkpoint` (DCP persistence event
  referenced in Appendix A3).[^dcp-ref]
- Course `training-pipeline-engineer-learning` chapters 1, 2, 4, 6, 7,
  8 of mod-106 (local context — recovery breakdown, failure-window
  formula, elastic recovery, detection primitives, recovery testing,
  goodput + policy framing).

[^sre-slo]: Google SRE Book, chapter 4 Service Level Objectives — https://sre.google/sre-book/service-level-objectives/
[^palm]: Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways" — https://arxiv.org/abs/2204.02311 (§5).
[^llama3]: Grattafiori et al., "The Llama 3 Herd of Models" — https://arxiv.org/abs/2407.21783 (§3.3.2).
[^dcp-ref]: PyTorch, `torch.distributed.checkpoint` — https://pytorch.org/docs/stable/distributed.checkpoint.html
