# exercise-05 — Run-Time Signature Catalog — Solution

## 1. Solution overview

This is a **catalog + implementation** exercise. The deliverable is a
`signature_catalog/` directory with:

- `CATALOG.md` — one page per chapter-6 signature (5 total): shape,
  correlates, disambiguation query, first-response runbook link,
  distinguishing feature vs. adjacent signatures, common false
  positives, screenshot pointer.
- `injector/` — a Python package that reproducibly injects each of the
  five signatures into a running training loop (idempotent + reversible).
- `dashboards/signature-drill.json` — an exercise-1 variant with five
  focus panels (one per signature) plus annotations marking injection
  start/stop.
- `runbooks/` — one file per signature with the executable
  disambiguation query, the first-response steps, the `bundle-diff`
  call from exercise 4, and named links to mod-106 chapters 5 / 6.
- `screenshots/` — rendered panel PNGs of each injection.
- `INCIDENT_REVIEW.md` — the template the team uses to turn a real
  incident into a catalog delta.

The catalog is grounded in the chapter-6 references: OPT-175B
chronicles (loss-spike signature); Llama 3 §3.3.2 (incident taxonomy);
Dixit et al. (SDC signature); Hochschild et al. (SDC); PaLM appendix F
(loss-spike handling).

Primary references:

- Zhang et al. (2022) *OPT: Open Pre-trained Transformer Language
  Models* and the OPT-175B Logbook.[^opt][^opt-logbook]
- Chowdhery et al. (2022) *PaLM*, appendix F — loss-spike experience.[^palm]
- Grattafiori et al. (2024) *The Llama 3 Herd of Models*, §3.3.2.[^llama3]
- Dixit et al. (2021) *Silent Data Corruptions at Scale*.[^dixit]
- Hochschild et al. (2021) *Cores that don't count*.[^hochschild]
- NVIDIA DCGM + Xid references for the hardware co-moving signals.[^dcgm-docs][^xid-ref]
- `bundle-diff` from exercise 4 for the "did anything change" first
  step.

Nothing in the catalog invents incident shapes. Where a claim is
vendor-specific and not citable, the file marks
`<!-- citation-pending: ... -->`.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-05-run-time-signature-catalog/
└── signature_catalog/
    ├── CATALOG.md
    ├── INCIDENT_REVIEW.md
    ├── injector/
    │   ├── __init__.py
    │   ├── divergence.py
    │   ├── spike.py
    │   ├── cliff.py
    │   ├── straggler.py
    │   ├── sdc.py
    │   └── cli.py
    ├── dashboards/
    │   └── signature-drill.json
    ├── runbooks/
    │   ├── 01-divergence.md
    │   ├── 02-loss-spike.md
    │   ├── 03-throughput-cliff.md
    │   ├── 04-straggler.md
    │   └── 05-silent-corruption.md
    └── screenshots/
        ├── 01-divergence.png
        ├── 02-loss-spike.png
        ├── 03-throughput-cliff.png
        ├── 04-straggler.png
        └── 05-sdc.png
```

### 2.2 `CATALOG.md` — on-call catalog (chapter-6 "two-page summary" on top)

```markdown
# Run-time signature catalog — training platform

**Purpose.** At 3 AM, on-call has <60 s to name the class and reach
for the right runbook. Chapter 6 is explicit: pattern recognition
beats first-principles debugging. This catalog is the artifact; the
exercise-5 injector is the drill harness; the runbooks are the
response.

## Skim table (one-liners)

| # | Name | Primary shape | Primary disambiguator | Runbook |
|---|---|---|---|---|
| 1 | Divergence | loss walks up over 10²–10³ steps | `train/loss` monotonic rise AND grad-norm tracks it | runbooks/01 |
| 2 | Loss spike | single-step ≥5× spike, recovers in ~1 step | `train/loss` isolated spike AND next-step grad-norm normal | runbooks/02 |
| 3 | Throughput cliff | median step time doubles + stays | `system/step_time_ms/median` step-change AND dispersion ≈ 1.0 | runbooks/03 |
| 4 | Straggler | dispersion >1.10 sustained; same rank max | `system/step_time_ms/dispersion >1.10 for 10m` AND rank_max stable | runbooks/04 |
| 5 | SDC | global loss normal; per-rank loss drifts | `train/loss_per_rank` cross-rank gap OR weight-hash all-reduce drift | runbooks/05 |

## Signature 1 — Divergence

**60-second curve shape.** `train/loss` on the on-call dashboard walks
upward over 100–1000 steps. The grad norm climbs in lockstep. Nothing
crashes. Runs "progress" into garbage. See `screenshots/01-divergence.png`.

**Correlated metrics.**
- `train/gradient_norm_global` — monotonically rising.
- `grad/per_layer_norms` — the final-layer norms grow fastest (OPT-175B
  chronicles note this signal).[^opt-logbook]
- LR schedule — unchanged (the LR is not the cause; the state is).

**Disambiguation query.** In Prometheus / tracker:
```promql
(increase(train_loss[1h]) > 0) AND
(train_gradient_norm_global / (train_gradient_norm_global offset 1h) > 1.5)
```
If both are true: divergence.

**First response.** → `runbooks/01-divergence.md`. Links out to
mod-106 ch. 5 class-1 (loss-spike/divergence) and ch. 7 (logbook).

**Distinguishing feature.** A *spike* is one step; divergence is
100-1000 steps. If grad norm does **not** rise, it is not divergence.

**Common false positives.**
- An LR-warm-up boundary looks like a mild rise. Check
  `train/lr` is in steady state.
- A sampler reseed at an epoch boundary can produce a brief uptick on
  loss without grad-norm tracking. Check `dataset.sampler_fingerprint`
  from the current bundle against the previous epoch.

---

## Signature 2 — Loss spike

**60-second curve shape.** `train/loss` goes 5–10× its local average
for one step and then returns to trend within the next step or two.
PaLM appendix F documents this shape explicitly on 540B.[^palm] See
`screenshots/02-loss-spike.png`.

**Correlated metrics.**
- `train/gradient_norm_global` — spikes with the loss; usually the
  gradient clip saves the model if clipping is on.
- Prior ~200 steps on the data pipeline — a known "hard" batch (a
  pathological document, a corrupt example) correlates.
- `train/nan_steps_total` — if NaNs appear on the same step, this is
  a class-2 NaN/Inf incident (mod-106 ch. 5), not a plain spike.

**Disambiguation query.**
```promql
(delta(train_loss[2m]) > 5 * avg_over_time(train_loss[30m])) AND
(delta(train_loss[6m]) < avg_over_time(train_loss[30m]))
```
The two clauses together: large spike in the last 2 min, but recovery
within 6 min. If the recovery clause is false, this is divergence
(signature 1), not a spike.

**First response.** → `runbooks/02-loss-spike.md`. Links out to
mod-106 ch. 5 class-1 and class-2.

**Distinguishing feature.** Recovery in ~1 step is the single marker
that separates signature 2 from signature 1. "Spike" without the
recovery is a divergence shape.

**Common false positives.**
- LR warm-up boundary (first 1000 steps of a run) — loss can bump
  while the LR ramps.
- A validation-batch loss logged on the same chart as the training
  loss — split onto separate panels.

---

## Signature 3 — Throughput cliff

**60-second curve shape.** `system/step_time_ms/median` has a
step-change (not a drift): doubles and stays doubled. Dispersion
remains near 1.0 (the whole cluster slowed down together).
`system/comm_time_fraction` usually climbs. See `screenshots/03-throughput-cliff.png`.

**Correlated metrics.**
- `DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL` — a sudden rise
  implicates the fabric.
- `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` — a HW_SLOWDOWN / THERMAL bit
  implicates power / cooling.
- A storage backend latency spike (ex-01 Row-1 at `data_wait_ms_mean`
  if the trainer emits it) implicates data.

**Disambiguation query.**
```promql
(avg_over_time(system_step_time_ms_median[5m]) /
 avg_over_time(system_step_time_ms_median[1h] offset 10m) > 1.5) AND
(avg_over_time(system_step_time_ms_dispersion[5m]) < 1.10)
```
Doubled median, dispersion stayed low → cliff, not straggler.

**First response.** → `runbooks/03-throughput-cliff.md`. Links out to
mod-106 ch. 5 class-3 (NCCL / hang) and mod-105 ch. 8 (fabric).

**Distinguishing feature.** Cliff = median shifted + dispersion ≈1;
straggler = dispersion climbed + median also shifted but one rank
drives it.

**Common false positives.**
- A scheduled DCP save synchronously blocking the trainer. If the
  cliff is *every ~N steps for one step*, that is the persist cadence,
  not a cliff. Move DCP to async (mod-106 exercise 1).
- An eval boundary — trainer context switches. Separate eval into a
  sibling job.

---

## Signature 4 — Straggler

**60-second curve shape.** `system/step_time_ms/dispersion` climbs
above 1.10 and stays there; the same rank is `rank_max` for every
subsequent step. Median also climbs because the collective waits.
Chapter 6 refers to Llama 3 §3.3.2's straggler category.[^llama3]
See `screenshots/04-straggler.png`.

**Correlated metrics.**
- Per-rank DCGM metrics on that rank: temperature or throttle reasons
  on the suspect node often spike first.
- `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` rate on the suspect GPU can be
  elevated.

**Disambiguation query.**
```promql
(avg_over_time(system_step_time_ms_dispersion[5m]) > 1.10) AND
(rank_max{run_id="$run_id"} == bool rank_max{run_id="$run_id"} offset 10m)
```
Dispersion high + same rank is `rank_max` over a ten-minute window =
straggler. If the `rank_max` rotates, the slow rank is drifting; that
is usually a fabric incident, not a single-node issue.

**First response.** → `runbooks/04-straggler.md`. Links out to
mod-106 ch. 6 (straggler + SDC detection) and ch. 5 class-4
(hardware fault). Also mod-105 ch. 8 (fabric).

**Distinguishing feature.** A cliff slows everyone equally; a
straggler slows one rank. Dispersion is the single scalar that
separates them.

**Common false positives.**
- A single data loader on one rank running slow (file-system cache
  cold). Usually self-resolves in the second epoch; trace the DataLoader
  throughput panel.
- Rank-0 is always a bit slower (logging / checkpointing overhead).
  The alert threshold is 1.10 — tune it to your run.

---

## Signature 5 — Silent data corruption (SDC)

**60-second curve shape.** `train/loss` on the on-call dashboard looks
**normal**. The signal only appears in per-rank views:
`train/loss_per_rank` (sharded emission from exercise 3) or a
cross-rank weight-hash all-reduce. Dixit et al. documented the
production shape; Hochschild et al. the compute-unit theory.[^dixit][^hochschild]
See `screenshots/05-sdc.png`.

**Correlated metrics.**
- `canary_kernel_hash` recomputed against the current state of a
  flagged rank drifts from the bundle's recorded canary (exercise 4).
- `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` is often **zero** — that is the
  whole point: SDC is corruption without an ECC event.

**Disambiguation query.** Two orderings; cheapest first per chapter 6:
```promql
# Cheap: per-rank loss drift against the fleet.
(abs(train_loss_per_rank - avg(train_loss_per_rank) by (run_id)) /
 avg(train_loss_per_rank) by (run_id) > 0.001) and
(abs(train_loss_per_rank - avg(train_loss_per_rank) by (run_id)) /
 avg(train_loss_per_rank) by (run_id) < 0.01)
```
```python
# Expensive but authoritative: cross-rank weight-hash all-reduce.
#  - Compute SHA-256 of a fixed slice of model.state_dict() on every rank.
#  - all_reduce(SUM) a bitwise-XOR of the hashes.
#  - A non-zero result means ranks' weights have diverged.
```

**First response.** → `runbooks/05-silent-corruption.md`. Links out
to mod-106 ch. 6 (SDC detection primitives) and ch. 5 class-5 (silent
corruption). **Do not skip the bundle diff** — SDC can be produced by
a framework minor-version mismatch across ranks.

**Distinguishing feature.** Signature 5 is the only one where the
global on-call dashboard looks healthy. If the researcher-tier per-rank
view is missing, signature 5 is invisible. This is why exercise 3's
sharded emission is mandatory.

**Common false positives.**
- Rank-0 computing the global loss with rank-0 data only — looks like
  a drift because the comparison is wrong. Check the reduce path.
- A straggler that also has an ECC rate — classify as hardware fault
  first; SDC is the residual after hardware is ruled out.

[^opt-logbook]: OPT-175B Logbook — https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf
[^palm]: Chowdhery et al. PaLM — https://arxiv.org/abs/2204.02311
[^llama3]: Grattafiori et al. Llama 3 — https://arxiv.org/abs/2407.21783
[^dixit]: Dixit et al. SDC — https://arxiv.org/abs/2102.11245
[^hochschild]: Hochschild et al. Cores that don't count — https://dl.acm.org/doi/10.1145/3458336.3465297
```

### 2.3 `injector/` — reproducible injection harness

`injector/__init__.py`:

```python
"""
Injector — reproducible chapter-6 signature injection.

Use from the training loop:

    from injector import Injector
    inj = Injector.from_env()                 # reads INJECT=spike etc.
    for step in range(NUM_STEPS):
        with inj.step(step):
            loss = train_step(...)

INJECT environment variables:
  INJECT       = none | divergence | spike | cliff | straggler | sdc
  INJECT_START = integer step to begin at (default 100)
  INJECT_RANK  = rank(s) to target for straggler/SDC (default 1)

Each submodule exposes `arm(step)`, `apply(ctx, step)`, and `disarm()`;
all injectors are idempotent and reversible.
"""

from __future__ import annotations
import os, contextlib
from dataclasses import dataclass, field
from typing import Callable, Optional, Dict

from . import divergence, spike, cliff, straggler, sdc

IMPLS: Dict[str, object] = {
    "divergence": divergence,
    "spike":      spike,
    "cliff":      cliff,
    "straggler":  straggler,
    "sdc":        sdc,
}


@dataclass
class Injector:
    name: str = "none"
    start_step: int = 100
    target_rank: int = 1
    state: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Injector":
        return cls(
            name=os.environ.get("INJECT", "none").lower(),
            start_step=int(os.environ.get("INJECT_START", "100")),
            target_rank=int(os.environ.get("INJECT_RANK", "1")),
        )

    @contextlib.contextmanager
    def step(self, step: int):
        if self.name == "none" or step < self.start_step:
            yield {}; return
        impl = IMPLS[self.name]
        ctx = impl.apply(self.state, step, self.target_rank)
        try:
            yield ctx
        finally:
            impl.after(ctx, step)

    def disarm(self):
        for m in IMPLS.values():
            m.disarm(self.state)
```

`injector/divergence.py`:

```python
# Slow walk upward in loss over ~500 steps (chapter 6 signature 1).
# Implementation: multiply the gradient of a chosen layer by a scale
# that increases linearly after start_step. The training loop keeps
# running; grad-norm climbs; loss drifts upward.

_HANDLE = {}

def apply(state, step, target_rank):
    if "handle" not in state:
        import torch
        def _hook(module, grad_in, grad_out):
            scale = 1.0 + 0.001 * (step - state["start"])
            return tuple(g * scale if g is not None else g for g in grad_in)
        state["start"] = step
        # The caller hangs the hook; model is the trainer's model.
        state["hook"] = _hook
    return {"loss_mult": 1.0, "layer_hook": state["hook"]}

def after(ctx, step): pass

def disarm(state):
    state.clear()
```

`injector/spike.py`:

```python
# One-step loss (or gradient) spike at INJECT_START.
# Multiplies the loss by 8× for one step, then releases. Injector.step()
# already gates on `step >= start_step`, so the first call to apply() is
# the trigger — remember that step and fire once.
def apply(state, step, target_rank):
    if "start" not in state:
        state["start"] = step
    if step == state["start"] and not state.get("fired"):
        state["fired"] = True
        return {"loss_mult": 8.0}
    return {"loss_mult": 1.0}

def after(ctx, step): pass

def disarm(state): state.clear()
```

`injector/cliff.py`:

```python
# Add a fixed sleep to every step after INJECT_START (fleet-wide).
import time

def apply(state, step, target_rank):
    sleep_ms = 100.0
    time.sleep(sleep_ms / 1000.0)
    return {"loss_mult": 1.0, "sleep_ms": sleep_ms}

def after(ctx, step): pass

def disarm(state): state.clear()
```

`injector/straggler.py`:

```python
import time
import torch.distributed as dist

# Add a sleep on the target_rank only. Rank is read from dist.
def apply(state, step, target_rank):
    rank = dist.get_rank() if dist.is_initialized() else 0
    sleep_ms = 50.0 if rank == target_rank else 0.0
    if sleep_ms:
        time.sleep(sleep_ms / 1000.0)
    return {"loss_mult": 1.0, "sleep_ms": sleep_ms, "rank": rank}

def after(ctx, step): pass

def disarm(state): state.clear()
```

`injector/sdc.py`:

```python
import torch.distributed as dist

# Perturb loss on target_rank by 0.999. Global loss (rank-0) sees no
# visible change; per-rank loss shows a tiny steady offset.
def apply(state, step, target_rank):
    rank = dist.get_rank() if dist.is_initialized() else 0
    return {"loss_mult": 0.999 if rank == target_rank else 1.0,
            "rank": rank}

def after(ctx, step): pass

def disarm(state): state.clear()
```

`injector/cli.py` (`signature-inject`):

```python
"""
Out-of-band control: tells a running training loop to arm/disarm an
injector. Communicates via a Redis pub/sub channel the trainer listens
on, or via a file flag the trainer polls at step boundaries.

For the exercise we show the file-flag variant; a chaos-scheduler
integration (stretch) swaps this for a Redis pub/sub or Chaos Mesh CRD.
"""
import argparse, json, os, pathlib, time

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("signature", choices=list({"divergence","spike","cliff","straggler","sdc"}))
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--flag", default=os.environ.get("INJECT_FLAG", "/tmp/inject.json"))
    ap.add_argument("--off", action="store_true")
    args = ap.parse_args(argv)

    p = pathlib.Path(args.flag)
    if args.off:
        p.unlink(missing_ok=True); return
    p.write_text(json.dumps({
        "name": args.signature, "start": args.start, "rank": args.rank,
        "set_at": int(time.time()),
    }))

if __name__ == "__main__":
    main()
```

### 2.4 `dashboards/signature-drill.json`

A variant of exercise-1's dashboard. In addition to the three rows, a
dedicated **Signatures** row with one focus panel per signature:

- **Focus 1 — Divergence lens:** `train/loss` + `train/gradient_norm_global` on a shared axis;
  overlay a 500-step moving average line.
- **Focus 2 — Spike lens:** `train/loss` with a step-by-step derivative
  overlay (`deriv(train_loss[2m])`).
- **Focus 3 — Cliff lens:** `system/step_time_ms/median` normalized to
  the pre-start baseline.
- **Focus 4 — Straggler lens:** `system/step_time_ms/dispersion` stacked
  with the `rank_max` identity line.
- **Focus 5 — SDC lens:** `train/loss_per_rank` for every rank, plus an
  overlay panel of the global loss. The point is that the global line
  looks healthy while the per-rank lines diverge.

Dashboard-level annotations fire whenever the file-flag CLI arms or
disarms an injector; the trainer emits a Prometheus counter
`inject_event_total{signature="..."}` that the dashboard queries:

```json
"annotations": {
  "list": [
    {
      "name": "inject",
      "datasource": "Prometheus",
      "enable": true,
      "iconColor": "rgba(255, 170, 0, 1)",
      "query": "changes(inject_event_total[1m]) > 0",
      "tagKeys": "signature"
    }
  ]
}
```

### 2.5 `runbooks/` — one file per signature

Pattern for each file:

```markdown
# Runbook: <signature name>

## Confirm the class (<60 s)

Disambiguation query (copy-paste):

```promql
<query from CATALOG.md>
```

If the query returns true, you are in class <N>. If not, re-check
signature N-1 and N+1 in `CATALOG.md`.

## First response

1. **Snapshot state.** Capture stdout, grad norms over the last 100
   steps, world size, and the DCP persist state. Do NOT restart yet.
2. **Run `bundle-diff`.** Chapter 6: "do not skip the bundle diff".
   ```bash
   bundle-diff \
     s3://runs/${RUN_ID}/bundle.json \
     s3://runs/<last-healthy>/bundle.json \
     --tier loss_curve
   ```
   Any `BLOCKER` row explains the class in <5 s.
3. **Follow mod-106 ch. 5 class-<N> runbook**: <link>.
4. **If hardware-correlated:** follow mod-106 ch. 5 class-4; drain the
   suspect node; escalate to mod-105 ch. 8 if NVLink / NIC errors
   present.

## Recovery

- Rollback to last DCP (mod-106 ex-01 + ex-02 recovery drill).
- If divergence (sig 1): LR reduction / data-recipe rollback; consult
  mod-106 ch. 7 logbook pattern for prior-run context.
- If straggler (sig 4): if the straggler is one GPU, drain the node
  and let the TorchElastic reshape pull the world size down one.

## Post-mortem

- Fill out `INCIDENT_REVIEW.md`.
- If this incident does not match a catalog entry, add one. Chapter 6
  is explicit — the catalog is a living document.
```

Each file is customized — the `<query from CATALOG.md>` block is the
executable query the runbook owns; the `bundle-diff` call is the
chapter-6 "do not skip the bundle diff" step; the mod-106 links point
to the specific class runbook (ch. 5 for classes 1–3, ch. 5+6 for
class-4, ch. 5+6 for class-5).

Concrete contents for `runbooks/05-silent-corruption.md` (as an
example):

```markdown
# Runbook: Silent data corruption (SDC)

## Confirm the class (<60 s)

Cheap check (per-rank loss gap):

```promql
abs(train_loss_per_rank - avg(train_loss_per_rank) by (run_id))
  / avg(train_loss_per_rank) by (run_id) > 0.001
```

If true for one rank and `< 0.01` (i.e. not a NaN), proceed. Otherwise
check signature 4 (straggler) first.

Authoritative check (cross-rank weight hash all-gather — expensive, do
after the cheap check). XOR is NOT a valid agreement test (e.g. hashes
`[a, a, b, b]` XOR to zero despite disagreeing); gather every rank's
hash and compare for exact equality:

```python
import hashlib, torch
import torch.distributed as dist
with torch.no_grad():
    slice_bytes = b"".join(
        p.detach().contiguous().cpu().numpy().tobytes()
        for n, p in model.named_parameters() if "layers.0" in n)
    h = int(hashlib.sha256(slice_bytes).hexdigest(), 16) & ((1 << 63) - 1)
local = torch.tensor([h], dtype=torch.int64, device="cuda")
world = dist.get_world_size()
gathered = [torch.zeros_like(local) for _ in range(world)]
dist.all_gather(gathered, local)
hashes = [int(t.item()) for t in gathered]
agrees = all(x == hashes[0] for x in hashes)
# agrees == True means every rank holds the same weight hash; False
# means SDC (print the per-rank hashes to identify the outlier).
```

## First response

1. **Snapshot state** on every rank (stdout + DCGM dump + per-rank loss
   last 500 steps). Do NOT restart.
2. **Run `bundle-diff`** against the last healthy run (ex-4):
   ```bash
   bundle-diff s3://runs/${RUN_ID}/bundle.json \
               s3://runs/<healthy>/bundle.json --tier bitwise
   ```
   `framework.canary_kernel_hash` or `hardware.nodes[].gpus[].firmware`
   diffs often identify the offending rank's hardware generation or
   framework-version drift.
3. **Check DCGM** on the suspect rank's node:
   ```bash
   dcgmi diag -r 3 -g <group>      # extended health checks
   ```
   Note that an SDC node often returns DCGM-clean. That is the whole
   point of chapter 6 signature 5 (Dixit et al. 2021).
4. **Follow mod-106 ch. 5 class-5** (silent corruption) → drain the
   suspect rank's node, replay from the last DCP, confirm the next
   run's per-rank loss returns to agreement.

## Recovery

- Rollback to last DCP persist.
- Elastic reshape to drop the suspect node (mod-106 exercise 2).
- Re-run the canary kernel on the suspect node offline; file an RMA
  if the kernel hash remains divergent from the bundle's anchor.

## Post-mortem

Fill `INCIDENT_REVIEW.md`. Attach the offending canary comparison.
Consider whether the catalog's "common false positives" section needs
an addition (e.g., a fabric-level corruption that mimics SDC but is
actually a NIC firmware bug).
```

### 2.6 `INCIDENT_REVIEW.md`

```markdown
# Incident review — template

Chapter 6 calls the catalog a *living* document. This template turns
a real incident into a catalog delta.

## Header

- **Date:** YYYY-MM-DD
- **`run_id`:** <...>
- **On-call:** <name>
- **Severity:** <sev-1/sev-2/sev-3>

## Classification

- **Signature named at the time:** <sig N>
- **Signature it turned out to be:** <sig N>
- **If different, why:** <2–3 sentences; specific — not "I was tired">

## Disambiguation

- **Query run:** <paste exact text>
- **Result at the time:** <paste>
- **Interpretation:** <paste>
- **If the query returned the wrong class, what query would have
  returned the right one?** <…>

## First response

- **What was done:** <list>
- **What should have been done, in retrospect:** <list>
- **Wasted time (minutes):** <N>
- **Root cause that prevented an earlier catch:** <1 line>

## `bundle-diff` outputs

- **Command:** <paste `bundle-diff` command and `--tier` flag>
- **BLOCKER rows:** <paste>
- **WARN rows:** <paste>

## Catalog delta

- **New or modified signature entry?** <yes/no>
  - If yes, the new/modified `CATALOG.md` entry text below.
- **New co-moving metric to call out:** <…>
- **Tighter disambiguation query:** <…>
- **Addition to common false positives:** <…>
- **New runbook step:** <…>

## PR link

- **Catalog PR:** <link to the `CATALOG.md` / `runbooks/` / injector
  change produced from this incident>
```

### 2.7 Screenshots

Capture after running the smoke loop (exercise 1's `train_smoke.py` is
the host; wire the injector in at the loop boundary). Each PNG is one
Grafana panel at steady state during the injection window:

```bash
INJECT=divergence INJECT_START=200 \
  torchrun --standalone --nproc_per_node=2 train_smoke.py \
    --steps 1500 --run-id drill-sig-1
# → open the dashboard, let it populate, snapshot Row 1 loss + grad-norm
#    to screenshots/01-divergence.png
```

Repeat for each of the five signatures.

## 3. Validation steps

1. **Catalog completeness.** `CATALOG.md` has one page per signature,
   all five present; each page has: 60-sec shape, correlates,
   disambiguation query, runbook link, distinguishing feature, common
   false positives, screenshot pointer.
2. **Injection reproducibility.** Run each `INJECT=<name>` once;
   confirm the dashboard renders the expected shape (Row 1 for
   divergence / spike; Row 2 for cliff / straggler; the Focus 5 lens
   for SDC).
3. **Signature-drill dashboard.** Imports cleanly into Grafana with
   `grafana-cli admin provisioning import ...` (or via the ex-01
   provisioning path). Each Focus panel renders for a corresponding
   `INJECT=<name>` run; annotations appear at the injection start /
   stop.
4. **SDC dual-trigger.** With `INJECT=sdc INJECT_RANK=1`, both the
   cheap per-rank-loss gap query and the authoritative weight-hash
   all-reduce flip. Note which triggered first (expected: the per-rank
   loss gap, by design — chapter 6's "cheapest first" ordering).
5. **Runbook completeness.** Every `runbooks/*.md` file has: the
   executable disambiguation query, the mod-106 ch. 5 / ch. 6 link,
   the exact `bundle-diff` call. `grep -L 'bundle-diff' runbooks/`
   returns nothing.
6. **Review template usable.** A teammate fills `INCIDENT_REVIEW.md`
   against a dry-run incident (they pick one injection without
   advance warning). They produce a `CATALOG.md` / `runbooks/` PR.
7. **Unfamiliar-teammate drill.** Hand `CATALOG.md` + `runbooks/` to
   a colleague who did not build the exercise. Run the five
   `INJECT=<name>` variants in a random order; they identify ≥4/5.
   Record the result in `INCIDENT_REVIEW.md`.
8. **No invented claims.** `grep 'citation-pending' . -r` returns only
   rows the reviewer has verified need external citation; nothing
   invented about specific incidents or metrics.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| `CATALOG.md` summary table | Top-of-file skim table with the five signatures + disambiguators. | 1 |
| 5 catalog entries | One page per signature: shape, correlates, query, runbook link, distinguishing feature, false positives, screenshot. | 5 |
| Screenshots | Row-1/Row-2/Focus-5 PNGs captured for every signature. | 1 |
| Injector package | Idempotent + reversible submodules; `apply`/`after`/`disarm`. | 2 |
| `signature-inject` CLI | Can arm/disarm via file flag or equivalent out-of-band mechanism. | 1 |
| Dashboard imports | `signature-drill.json` imports into fresh Grafana via provisioning. | 2 |
| Focus panels | Five focus panels + annotation-on-inject present and rendered. | 2 |
| Runbooks — query | Each runbook has the exact disambiguation query from CATALOG.md. | 2 |
| Runbooks — bundle-diff | Each runbook invokes `bundle-diff` as the first config-change check. | 2 |
| Runbooks — mod-106 links | Each runbook links to mod-106 ch. 5 (and ch. 6 for 4 / 5). | 1 |
| SDC dual-trigger | Cheap check and authoritative weight-hash all-reduce both exercised; cheap-first ordering preserved. | 2 |
| Incident-review template | Usable in practice — a teammate produces a catalog PR from it. | 2 |
| Dry-run drill | ≥4/5 signatures correctly named by an unfamiliar teammate. | 2 |
| Classes not merged | Spike vs. divergence are separate entries; cliff vs. straggler are separate entries. | 1 |
| No invented data | All claims cited or marked `citation-pending`. | 1 |

Pass ≥ 20/27. Distinction = 24–27/27. Auto-fail if any signature
collapses two classes into one (e.g., loss spike merged with
divergence), or if any `runbooks/*.md` is missing the `bundle-diff`
step.

## 5. Common mistakes

- **Merging signature 1 (divergence) with signature 2 (loss spike).**
  They have different shapes (slow walk vs. one-step spike) and
  different first-response actions (LR / data recipe vs. let it
  recover + inspect the offending batch). Chapter 6 is deliberately
  five entries; keep it five.
- **Merging signature 3 (cliff) with signature 4 (straggler).** A
  fleet-wide cliff is a fabric / cooling / storage event; a straggler
  is a per-rank hardware event. Dispersion is the single scalar that
  separates them. Treating them as one hides the triage question.
- **Skipping `bundle-diff` in the runbook.** Chapter 6 flags this
  explicitly as "do not skip". A silent framework-version or
  container-digest drift is the most common cause of a mystery
  signature; `bundle-diff` surfaces it in seconds.
- **Injecting sub-second.** A spike is one step; a divergence is 500
  steps; a straggler is many minutes. Fast-drilling a 500-step
  divergence loses the shape. Honor the chapter-6 cadences.
- **SDC without the per-rank view.** The whole point of signature 5
  is that it is invisible on the global on-call dashboard.
  Dependencies: exercise 3's sharded per-rank emission is mandatory.
- **Drilling against a synthetic dashboard.** The point of the
  catalog is to teach the on-call to read the *real* dashboard.
  `signature-drill.json` adds focus panels but does not replace
  exercise-1's dashboard. Primary rendering surface is the real one.
- **Not idempotent injectors.** A drill that cannot chain (inject →
  observe → resolve → inject next) is a drill that cannot be used in
  a chaos session. Idempotent + reversible is a hard requirement.
- **Catalog that is write-once.** Chapter 6 explicitly calls the
  catalog a living document. `INCIDENT_REVIEW.md` closes the loop; a
  catalog that does not add entries from real incidents stops being
  useful at the first unmatched incident.
- **Querying by `rank_max` without a stability check.** A rank that
  is max for one step is noise; a rank that is max for 10 minutes is
  the straggler. The disambiguation query uses `offset 10m` for a
  reason.
- **Missing false-positive section.** An LR-warm-up boundary mimicking
  a spike, or an epoch-boundary mimicking a cliff, is the kind of
  trap that produces a wrong classification. Every signature entry
  lists the false-positive shapes.

## 6. References

- Chowdhery et al. (2022), *PaLM: Scaling Language Modeling with
  Pathways*, appendix F — loss-spike experience; the origin of
  signature 2's shape.[^palm]
- Grattafiori et al. (2024), *The Llama 3 Herd of Models*, §3.3.2 —
  incident taxonomy; grounds signatures 3 (cliff) and 4 (straggler).[^llama3]
- Zhang et al. (2022), *OPT: Open Pre-trained Transformer Language
  Models* + OPT-175B Logbook — divergence chronicles; signature 1.[^opt][^opt-logbook]
- Dixit et al. (2021), *Silent Data Corruptions at Scale* — signature
  5 shape and observed field distribution.[^dixit]
- Hochschild et al. (2021), *Cores that don't count* — theory behind
  CPU-side SDC; the reasoning transfers to GPU compute-unit SDC.[^hochschild]
- NVIDIA DCGM documentation + Xid error reference — the correlated
  hardware signals for signatures 3 and 4.[^dcgm-docs][^xid-ref]
- `training-pipeline-engineer-solutions` exercise 4 — `bundle-diff`
  used in every runbook.
- Course `training-pipeline-engineer-learning` chapter 6 of mod-108
  (signatures), chapter 2 (dashboard) and chapter 3 (DCGM) for the
  rendering surface, chapter 7 (metadata store) for signature-to-
  incident linkage; mod-106 chapters 5 (classification) and 6
  (straggler + SDC detection) for the first-response path; mod-105
  chapter 8 (fabric runbook). Local module context only.

[^opt]: Zhang et al. OPT — https://arxiv.org/abs/2205.01068
[^dcgm-docs]: NVIDIA DCGM documentation — https://docs.nvidia.com/datacenter/dcgm/latest/
[^xid-ref]: NVIDIA Xid error reference — https://docs.nvidia.com/deploy/xid-errors/
