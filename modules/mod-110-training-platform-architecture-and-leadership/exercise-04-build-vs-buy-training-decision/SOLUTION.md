# exercise-04 — Build-vs-Buy Training Decision — Solution

## 1. Solution overview

The deliverable is a build-vs-buy decision document for a
training-platform component. "Buy" here means either a commercial
product or a fully-managed cloud service; "build" means the
training-platform team owns the code / configuration / operations.

A good answer is **honest about the sunk-cost fallacy**. Build-vs-buy
decisions decay: an answer that is correct at the start of a quarter
may be wrong by the end. The document must state the re-evaluation
trigger explicitly.

This solution gives:

- The decision framework (six axes, scored transparently).
- A worked example — **"Should we build our own job scheduler on top
  of Kubernetes, or buy a managed training service?"** — chosen
  because the primitives have been covered in `mod-104` so the
  example is realistic without inventing facts.
- The grading rubric and the common failure modes.

The document must tie back to three governance anchors when either
option touches data residency, artefact integrity, or allocation
fairness:[^owasp-ml] [^atlas] [^nist-rmf]

- **Data residency / tenancy.** Where does training data sit when
  the managed service runs, and who else can access it? OWASP ML
  Top 10 + NIST AI RMF `Govern`.
- **Artefact integrity.** Does the managed service give you a
  checkpoint you can hash and own, or only its own opaque object?
  ATLAS model-file-tampering frame + NIST AI RMF `Manage`.
- **Allocation fairness.** If the managed service runs on shared
  capacity, what is the queuing behaviour? OWASP ML (DoS frame) +
  NIST AI RMF `Govern`.

---

## 2. Worked implementation

### 2.1 The framework

Six axes. Each is scored *for the specific team and workload*; a
score transferred from another team's answer is cheating.

| # | Axis | What it measures |
|---|---|---|
| 1 | **Fit to the actual workload** | Does the option handle our models' shape, scale, and frequency? |
| 2 | **Operational cost (TCO)** | 3-year total cost: licence/service fees + headcount + opportunity cost |
| 3 | **Control over the data path** | Where training data and checkpoints live; who can read them |
| 4 | **Observability depth** | Can we see inside the system to debug a slow run or straggler? |
| 5 | **Exit cost** | What does it take to migrate off this option in 12 months |
| 6 | **Governance posture** | How well each option maps to the three anchor frameworks |

Score each option 0 / 1 / 2 per axis, with a one-sentence
justification. Score **transparently**: the document shows the
justifications in a table, not in prose. A hidden score is a
fabricated score.

Weighting is explicit:

- Workload fit and TCO: 2× each (they are usually the dominant
  axes).
- The others: 1×.

So the max score is `2·2 + 2·2 + 2 + 2 + 2 + 2 = 16`.

Decision rule:

- If one option scores ≥ 4 points above the other, pick it.
- If the gap is < 4 points, pick **build** if the headcount exists
  and the team has the relevant experience, **buy** otherwise.
  Document the gap explicitly.
- If both options score < 8 / 16, the status quo is the answer and
  the document opens a research task to find a third option.

Set a re-evaluation date up front — typically 6 or 12 months — with
the concrete signal that would flip the decision (workload scale
change, pricing change, open-source project maturity milestone).

### 2.2 Worked example

Scenario: the shared training platform from `mod-110` exercise-01
has grown. Today it uses SLURM + Kueue on self-owned GPUs. A
managed training service (think any of the major cloud providers'
managed-training offerings) has approached the platform team with
a proposal to move the compute off-prem.

Options to compare:

- **Build** — continue to run SLURM + Kueue on self-owned (or
  colo) GPUs; invest 1.0 FTE for the next year to improve
  elasticity (`mod-106` exercise-02) and multi-tenant isolation
  (`mod-110` exercise-01).
- **Buy** — move to a managed cloud training service; retain a
  smaller platform team (0.5 FTE) focused on ingest, quota, and
  per-tenant observability layered on top.

Score each axis, show the justification, be explicit about
assumptions:

| Axis | Weight | Build score | Build justification | Buy score | Buy justification |
|---|---|---|---|---|---|
| 1. Workload fit | 2× | 2 | SLURM + Kueue match our job shapes; preemption contract from `mod-104` ex-05 already tuned | 1 | Managed service supports our frameworks; job-shape mapping requires one-time rework |
| 2. TCO (3 yr) | 2× | 1 | Hardware amortised; ongoing opex includes 1 FTE + colocation + power | 1 | Pay-per-GPU-hour at listed rates scales with usage; discounts possible at commit; 0.5 FTE |
| 3. Data path control | 1× | 2 | Datasets stay in our per-tenant S3 and hot tier (`mod-105` ex-05) | 1 | Datasets must be mirrored to the service's region/account; depends on service model |
| 4. Observability depth | 1× | 2 | DCGM + Prometheus + our dashboards (`mod-108` ex-01) see everything | 1 | Limited to what the service exposes via its metrics / logs API |
| 5. Exit cost | 1× | 2 | On-prem is the baseline; no exit cost | 0 | Egress + rework to re-adopt on-prem could exceed a quarter; data gravity in the service's region |
| 6. Governance posture | 1× | 1 | Full control, but control also means we own every OWASP ML / ATLAS / NIST AI RMF surface[^owasp-ml] [^atlas] [^nist-rmf] | 1 | Managed provider's SOC2 / DPA covers some surfaces; data-poisoning surface shifts but doesn't vanish |
| **Weighted total** | | **12 / 16** | | **7 / 16** | |

Decision: **build** — the weighted gap is 5 points, above the
4-point threshold, and the team has the relevant experience.

Re-evaluation trigger (documented at decision time):

- If total production GPU-hours drop below the threshold where the
  on-prem GPU amortisation stops paying off (owner: finance liaison;
  model: `mod-109` exercise-03's reserved-vs-spot framing).
- If a tenant lands with a hard data-residency requirement that
  our on-prem cluster cannot meet.
- If the managed service lowers per-GPU-hour rates by ≥ 25 %.
- At 2027-07 regardless, as a scheduled re-visit.

### 2.3 Sensitivity analysis

The decision above has three assumptions worth stress-testing before
publishing:

1. **Headcount.** If the 1 FTE assumed for build evaporates, the
   build score on axes 1, 4, and 5 drops 1 point each (-3 total).
   The decision flips to buy.
2. **Discount.** If we assume a 40 % commit discount on the managed
   service, axis 2 Buy score rises to 2 (+2). The gap narrows but
   doesn't flip.
3. **Scale.** At 2× current workload, axis 2 Build score rises to
   2 (hardware amortises faster) and Buy stays at 1. Gap widens.

The document must say which assumptions, if they flip, flip the
answer. The axis most sensitive to the assumption is the axis to
re-measure on the re-evaluation date.

### 2.4 Decision rationale narrative (what goes in the memo)

The decision memo is short. A model structure:

```
# Build-vs-buy: training-job compute for the shared platform

## Recommendation

Continue to build (SLURM + Kueue on self-owned GPUs), reviewed
2027-07.

## One-paragraph why

We score build 12 / 16 and buy 7 / 16 on the agreed framework.
The two axes that move the needle are data-path control (all our
tenants have restricted-egress obligations) and exit cost (any
move to a managed service creates data gravity we cannot easily
undo). The workload-fit tie is near-zero.

## What would change this

- A 25 % drop in managed per-GPU-hour pricing.
- A new tenant with a region we do not operate in and cannot
  colocate.
- Loss of the 1 FTE assumed to improve elasticity and isolation.

## What we will do next 90 days

Three concrete steps so the "build" choice does not become a
sit-and-wait:

1. Ship elasticity improvement from `mod-106` ex-02 drill.
2. Tighten multi-tenant observability per `mod-108` ex-01.
3. Benchmark the managed service on one representative workload
   to refresh our Buy-side numbers before the 2027-07 review.
```

### 2.5 Second worked example (short)

For a different component the answer often flips. For **monitoring
dashboards**, the same framework usually says:

- Fit: both options fit.
- TCO: a hosted Grafana / observability vendor often wins (one
  engineer-week per year of maintenance vs. a self-run Prometheus
  stack's multi-week drag).
- Data-path control: the same metric data goes out either way;
  low concern.
- Observability depth: equal.
- Exit cost: low (dashboards are JSON).
- Governance: equal.

Result: **buy** for dashboards. Recording this pattern in a second
example tells reviewers that the framework is not biased toward
one answer.

---

## 3. Validation steps

1. **Transparent scoring.** Confirm every axis has a one-sentence
   justification in the table, not just a number.
2. **Assumptions stated.** Confirm the "if-this-flips-decision-
   flips" assumptions are called out and (if quantified)
   referenced to `mod-109` cost-model work or the vendor's
   published rates.
3. **Re-evaluation trigger exists.** The document must name both a
   date and at least one signal that would prompt early
   re-evaluation.
4. **Sensitivity run.** At least one axis has been stress-tested in
   writing.
5. **Peer-read.** The memo is reviewed by someone who would prefer
   the *other* option. If they read it and agree the framework is
   fair even if the answer disagrees with them, the document is
   sound.
6. **Governance anchors.** OWASP ML, MITRE ATLAS, and NIST AI RMF
   entries touched by each option are named explicitly, not
   hand-waved.[^owasp-ml] [^atlas] [^nist-rmf]

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Framework explicit | Narrative recommendation only | Axes, weights, scoring rule all named | Weights justified against workload specifics |
| Transparent scoring | Scores without justifications | One-sentence justification per axis per option | Also links to the measurement behind each score |
| TCO | "Managed is expensive" / "Building is expensive" | 3-year TCO estimate for both options with component breakdown | References `mod-109` cost model for compute line items |
| Data-path analysis | Omitted or "both are fine" | Names where data and checkpoints live in each option | Also names the governance anchor tripped by each |
| Exit cost | "We can leave anytime" | Honest estimate of migration work in engineer-months | Names specific data-gravity risks |
| Sensitivity | Single-point answer | At least one assumption stress-tested | Flipping-the-decision assumptions explicitly enumerated |
| Re-evaluation | No trigger | Date + at least one signal | Multiple signals mapped to the axes they would move |
| Governance mapping | Security hand-wave | OWASP ML / ATLAS / NIST AI RMF entries named per option[^owasp-ml] [^atlas] [^nist-rmf] | Also names residual risk under each option |

Pass bar: ≥ 12 / 16, no 0 in Transparent scoring, TCO, or
Re-evaluation.

---

## 5. Common mistakes

- **Scoring to the preferred answer.** Humans unconsciously inflate
  the preferred option's score. Counter it by writing the
  justifications first and then letting the numbers follow — not
  the other way around.
- **Hiding the headcount cost of "build."** Running your own
  component costs engineer-years, not just hardware. Count the
  FTE in TCO or the build score is dishonest.
- **Hiding the data-gravity cost of "buy."** Getting into a
  managed service is cheap; getting out usually is not. Exit cost
  is the axis most often omitted.
- **"Managed is secure, we are not."** Managed services have
  shared responsibility — they hold some surfaces, you still own
  others. The governance mapping has to name both sides.[^nist-rmf]
- **Fixed-point answer with no re-evaluation trigger.** Build-vs-buy
  answers decay; an answer without a review date rots silently.
- **Comparing against a strawman.** Building a straw "buy" option
  with made-up prices is not analysis. Pin at least one quoted
  rate per option.
- **No two-example calibration.** A framework that always says
  "build" or always says "buy" is not a framework. Including a
  second worked example that flips (e.g., dashboards) calibrates
  the reviewers.
- **Ignoring opportunity cost.** The 1 FTE assigned to build the
  component could have delivered something else. Name it.
- **Decision memo that reads like a thriller.** The memo is a
  one-paragraph recommendation + the "what would change this"
  list. Save the suspense for the retro.

---

## 6. References

Governance anchors:

- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>
- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>

Cost / capacity framing (cross-track):

- `mod-109` exercise-01 — Chinchilla-scaled compute budget.
- `mod-109` exercise-02 — GPU-hours and dollars for a target cluster.
- `mod-109` exercise-03 — Reserved-vs-spot economics (the "exit
  cost" axis borrows from this).
- `mod-109` exercise-04 — MFU uplift to dollars.

Scheduler primitives referenced in the worked example:

- SchedMD SLURM documentation — <https://slurm.schedmd.com/documentation.html>
- Kubernetes documentation — <https://kubernetes.io/docs/>
- Kueue — <https://kueue.sigs.k8s.io/docs/>

Prior art on build-vs-buy as a discipline:

- Any team's own retro is the most valuable prior art; the exercise
  instructs the learner to cite their own if they have one.

Cross-references inside this track:

- `mod-104` exercise-02 — Kueue vs. Volcano queue design (the
  primitives the "build" option rests on).
- `mod-104` exercise-05 — quota, preemption, fair-share policy
  (the operational contract the "build" option already satisfies).
- `mod-105` exercise-05 — hot-tier and S3 staging (the data-path
  the "buy" option would have to replicate).
- `mod-106` exercise-02 — elastic reshape drill (the elasticity
  improvement cited in the memo).
- `mod-108` exercise-01 — dashboard design (the observability
  improvement cited in the memo).
- `mod-110` exercise-01 — multi-tenant architecture (what "build"
  already delivers).
- `mod-110` exercise-02 — RFC template (how the decision becomes
  an RFC if the answer is "move").

[^owasp-ml]: OWASP ML Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
[^atlas]: MITRE ATLAS — <https://atlas.mitre.org/>
[^nist-rmf]: NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
