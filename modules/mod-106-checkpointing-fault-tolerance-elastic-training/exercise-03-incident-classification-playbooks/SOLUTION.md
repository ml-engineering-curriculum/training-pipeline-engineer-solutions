# exercise-03 — Incident Classification Playbooks — Solution

## 1. Solution overview

This is a **writing** exercise: produce a `playbooks/` directory a new
on-call engineer can actually use to respond to a training-run incident.
The acceptance bar is practical — a teammate who has read chapters 5 and 7
but does *not* know your specific platform must be able to pick up the
folder and respond coherently.

The solution below gives:

- A worked example of all five class playbooks in the exact template
  shape the exercise requires.
- A `README.md` with the shared "first 60 seconds" pre-flight checklist and
  the when-to-page ladder.
- Appendix A mapping the Llama 3 §3.3.2 taxonomy to the five
  classes.[^llama3]
- Appendix B scheduling the chapter-7 recovery-path drills.

Every command, dashboard, and escalation name in a *production* version of
these playbooks has to be replaced by the learner with their platform's
own values. The solution calls out those placeholders with `<...>` so the
reviewer can see which items are intentionally platform-specific.

External reference points used in-text:

- Google SRE Book — on-call and incident response.[^sre-oncall]
- Llama 3 training paper §3.3.2 — reference distribution of unexpected
  interruptions over a 54-day training window.[^llama3]
- PyTorch TorchElastic / DCP references for the recovery-path
  commands.[^torchrun][^dcp-ref]

Nothing in the solution invents incident counts or cluster-specific
numbers. Where chapter 7 cites Llama 3, the citation is explicit.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-03-incident-classification-playbooks/
└── playbooks/
    ├── README.md
    ├── class-1-loss-spike.md
    ├── class-2-nan-inf.md
    ├── class-3-nccl-timeout.md
    ├── class-4-hardware-fault.md
    ├── class-5-silent-corruption.md
    ├── appendix-a-logbook-translation.md
    └── appendix-b-recovery-testing.md
```

### 2.2 `README.md` — index, pre-flight, paging ladder

```markdown
# Training incident playbooks — <platform name>

Hand this folder to the on-call. Every page is a class; every class is a
runbook. The response shape is the same across classes:
**symptom → tools → likely causes → decision → recovery → post-mortem**.

## Classes

| # | Class | Sev typical | Page? |
|---|---|---|---|
| 1 | Loss spike / divergence | sev-2 or sev-3 | yes |
| 2 | NaN / Inf | sev-1 | yes |
| 3 | NCCL timeout / hang | sev-1 or sev-2 | yes |
| 4 | Hardware fault | sev-2 | yes |
| 5 | Silent data corruption | sev-1 (when confirmed) | yes |

## When to page (from chapter 5)

- **sev-1**: training is fully stopped, or a silent-corruption suspicion
  is active. Page the primary + secondary on-call.
- **sev-2**: training is still running but degraded (straggler, suspect
  loss). Page the primary on-call.
- **sev-3**: training continues within SLO; file a ticket.

## First 60 seconds — pre-flight checklist

**Do NOT restart anything until these four steps are complete.**

1. **Snapshot state.** Capture:
   - Trainer stdout from the affected rank(s): `kubectl logs <pod>` /
     SLURM `scontrol show step` / `tail -n 2000 <log-file>`.
   - NCCL debug: set `NCCL_DEBUG=INFO` for the next restart and grab the
     *current* ring/tree from the already-running log if available.
   - DCGM state: `dcgmi diag -r 1` on the affected host (quick; non-
     disruptive) and `dcgmi dmon` current counters.
   - Agent logs: `${LOG_DIR}/ex02/*-agent-*.log` — the torchrun agent
     tells you when the rendezvous was last regenerated.
2. **Check the run logbook** (chapter 7's pattern): `grep <run-id>
   <logbook-path>` for similar past incidents. One prior match often
   saves half the diagnosis.
3. **Note the baseline.** Current step, last successful DCP checkpoint
   step, and the pre-incident loss trajectory (last 50 steps). You will
   need all three for rollback decisions.
4. **Claim ownership.** Acknowledge the page in <PagerDuty / Opsgenie /
   …>; open an incident channel in <Slack channel pattern>.

## Where things live

- Trainer logs: `<log-aggregator URL or path>`.
- Dashboards: Training overview `<grafana URL>`, GPU health
  `<dcgm-exporter URL>`, Fabric `<interconnect URL>`.
- Run logbook: `<path or URL>`.
- Escalations: <team name>, <paging rotation name>, hardware ops
  <rotation name>.

## See also

- Appendix A: Llama 3 §3.3.2 incident taxonomy translated to our classes.
- Appendix B: recovery-path drill schedule.
```

### 2.3 `class-1-loss-spike.md`

```markdown
# Class 1: Loss spike / divergence

## When you get here

- **Symptom:** Training loss jumped ≥ `k ×` its last-100-step stddev in one
  or more consecutive steps, or the running loss is trending up over a
  moving window beyond the published acceptable drift. The run has NOT
  NaN'd (if it has, go to Class 2).
- **Severity:** sev-2 (training is still running). Promote to sev-1 if
  the spike coincides with any rank reporting hardware signal.
- **Time-to-first-action target:** 10 minutes.

## Pre-flight — first 60 seconds

1. Snapshot the loss trace: `curl -s <training-dashboard>/api/loss?run=<id>
   > /tmp/loss-<id>.jsonl`.
2. Note step at onset, last known DCP checkpoint step.
3. Pull the last 50 steps of `trace.jsonl` on each rank; look for per-
   rank-divergent losses (if you see them, this is Class 5, not Class 1).
4. Check LR schedule for a known step boundary (warmup end, decay
   transition) that would legitimately move loss.
5. Grab the on-call incident log template.

## Tools you will use

1. Training dashboard — `<grafana URL>/d/training` — loss trace, LR trace,
   grad-norm trace side-by-side.
2. Per-rank trace JSONL — tells you whether the spike is cluster-wide (LR
   or data) or rank-local (Class 5 suspicion).
3. Last LR change: `grep '"lr":' trace.jsonl | tail -20` — rules out a
   scheduled LR event.
4. Gradient norm over last N steps: `jq '.grad_norm' trace.jsonl | tail
   -200` — spikes often precede loss spikes.
5. Data-loader state in `AppState.sampler` — a sudden shift in sampled
   indices (e.g., a new shard activated) can cause a step-shaped loss
   change.

## Likely causes, in order of probability

- **LR too high for the current curvature.** Confirm: grad-norm history
  shows an upward trend before the spike.
- **Bad batch / contaminated shard.** Confirm: the spike recovers within
  ~50 steps and does not recur.
- **Scheduler misstep (warmup overshoot, decay boundary).** Confirm: the
  step matches a published schedule event.
- **Per-rank hardware/SDC starting to bite.** Confirm: per-rank loss
  divergence present → escalate to Class 5.

## Decision tree

- **If** loss self-recovers within 100 steps and grad-norm is back to
  baseline: **continue training, file a note**. Do NOT roll back.
- **If** loss does not recover within 100 steps and grad-norm is
  elevated: **roll back to the last checkpoint and drop LR by 50%**.
  Record the LR change in the logbook; plan a dedicated LR-sensitivity
  experiment.
- **If** per-rank losses diverge by more than `baseline_σ × 3`:
  **escalate to Class 5** (silent corruption suspicion). Do NOT roll
  back blindly; a corrupted checkpoint may be the one you would roll
  back to.
- **Otherwise:** escalate to <ML-training lead>.

## The rollback / recovery command

1. Stop the trainer: `<kill torchrun agent or scontrol cancel>`.
2. Pick the target step: `ls <ckpt-dir> | sort | tail -5` — pick the
   newest non-`.tmp/` directory at or before the pre-spike step.
3. Edit the launch script: drop `--lr` to `<old-lr × 0.5>`.
4. Relaunch: `<launch command>`.
5. Verify: within 100 steps the loss should re-enter the pre-spike band.

## What NOT to do

- Do not roll back on the first step of a spike without checking
  per-rank traces. Silent corruption masquerades as a spike.
- Do not drop LR without a plan to recover it; LR dropped mid-run and
  forgotten is a slow-motion regression.
- Do not restart with a fresh RNG. The resume must use the sampler +
  RNG state from the checkpoint; otherwise you are re-sampling batches
  you have already consumed (exercise-01 anti-pattern).

## Post-mortem note template

- Rank / node / step affected:
- Root cause (one sentence, not "loss spiked"):
- Blast radius (steps lost, GPU-hours consumed):
- Detection lag (first-onset signal → page):
- Follow-up (LR-sensitivity rerun, data-shard audit, …):
```

### 2.4 `class-2-nan-inf.md`

```markdown
# Class 2: NaN / Inf

## When you get here

- **Symptom:** The trainer logged a NaN or Inf in loss, grad norm, or a
  specific activation; or the AMP scaler reports a continuous skip.
- **Severity:** sev-1. Training has effectively stopped making progress.
- **Time-to-first-action target:** 5 minutes.

## Pre-flight — first 60 seconds

1. Snapshot: `tail -n 2000 trainer.log > /tmp/nan-<id>.log`; capture the
   step, the exact field that NaN'd (loss / grad-norm / specific layer),
   and the rank.
2. Check whether the NaN is cluster-wide or rank-local. All-reduce means
   one rank's NaN poisons all ranks — look for the *first* rank to log
   the NaN, not the cluster-wide report.
3. DCGM snapshot on the first-NaN rank: `dcgmi diag -r 2 -g <group>`.
4. Note last DCP checkpoint step.
5. Open incident.

## Tools you will use

1. Trainer log — `grep -E "nan|inf|loss=NaN|GradScaler" trainer.log`.
2. Per-rank logs — `grep -E "nan|inf" trace-rank-*.jsonl | head -1` —
   earliest rank is the suspect.
3. `dcgmi diag` on the suspect rank's host — rule out a hardware fault
   causing the NaN.
4. AMP scaler state in the checkpoint — if the scaler has been
   skipping steps for > 10 consecutive, this is a scaler-exhaustion
   NaN, not a fresh one.
5. NCCL log — if NaN is accompanied by a collective-timeout warning,
   consider Class 3 cross-contamination.

## Likely causes, in order of probability

- **Numerical instability at a known step** (long seq, MoE router,
  attention overflow). Confirm: NaN reproduces on restart from the
  same checkpoint at the same step.
- **Per-rank hardware fault producing garbage.** Confirm: the same
  rank NaN's across two independent restarts; `dcgmi diag` reports
  degradation.
- **Bad batch (corrupted preprocessed example).** Confirm: skip the
  batch (via sampler fast-forward) and retry — NaN disappears.
- **AMP scaler exhaustion.** Confirm: `scaler.state_dict()` shows
  `_growth_tracker` at 0 and `_scale` ramping to 1.

## Decision tree

- **If** NaN reproduces at the same step on resume from the last
  checkpoint: **roll back one additional checkpoint and lower LR by
  50% OR shorten sequence length** (for a long-seq failure). Resume.
- **If** NaN rank is the same across two drills: **route to Class 4**
  (hardware fault) — drain the node.
- **If** scaler is exhausted: **reset scaler to default, resume**, and
  file a scaler-tuning follow-up.
- **Otherwise:** **kill, roll back to last checkpoint, resume
  unmodified**, and watch for recurrence within 2000 steps.

## The rollback / recovery command

1. Stop the trainer immediately — NaN in the all-reduce poisons the
   next step's gradients:
   `<kill torchrun agent>`.
2. Identify the target step (one *before* the last checkpoint if the
   last one captured the NaN state):
   `ls <ckpt-dir> | sort | tail -5`.
3. Relaunch with the chosen mitigation flag applied.
4. Verify: 100 steps of non-NaN loss, grad-norm back within P99 band.

## What NOT to do

- Do not continue training through NaN. All-reduce propagates NaN to
  every parameter in one step; there is nothing to recover without a
  rollback.
- Do not auto-clear the quarantine on a suspect rank just because the
  current drill passed. Hand-off to Class 4 for the hardware-vetted
  clear.
- Do not resume from a checkpoint that *contains* the NaN. Verify the
  checkpoint's loss-at-save before resume.

## Post-mortem note template

- Rank / node / step affected:
- Root cause (one sentence, not "a NaN happened"):
- Blast radius (steps lost, GPU-hours consumed):
- Detection lag:
- Follow-up (long-seq fix, hardware ticket, scaler reset default, …):
```

### 2.5 `class-3-nccl-timeout.md`

```markdown
# Class 3: NCCL timeout / hang

## When you get here

- **Symptom:** A collective (`AllReduce`, `AllGather`, `ReduceScatter`)
  timed out, or the training loop has been in a step longer than
  `~5 × P99` with no CPU progress on surviving ranks.
- **Severity:** sev-1 if all ranks are hung; sev-2 if only one rank is
  stuck and the agent has not yet reshaped.
- **Time-to-first-action target:** 5 minutes.

## Pre-flight — first 60 seconds

1. Snapshot: NCCL debug tail from every rank's log; agent log lines
   around the time of the hang.
2. `py-spy dump --pid <trainer-pid>` on one surviving rank to confirm
   it is blocked in a collective and not a CPU-side bug.
3. Identify the first rank/node that stopped making progress (look for
   the last `step=` log on each rank; the lowest is the slow or dead
   rank).
4. Check DCGM on the suspect node for Xid events (hard-fault signal).
5. Open incident, note rendezvous state.

## Tools you will use

1. Per-rank `step=` tail — identifies the slow or dead rank.
2. `py-spy dump --pid <pid>` — Python stack on each surviving rank;
   confirms "blocked in collective" vs "CPU deadlock".
3. `nvidia-smi` on the suspect node — hung GPU typically shows
   `GPU-Util=100%` or `0%` with a persistent kernel.
4. `dcgmi` Xid field — any Xid on the suspect host routes to Class 4.
5. Fabric dashboard — `<interconnect URL>` — NIC link flaps,
   switch-port errors.
6. `ibv_devinfo` / `ethtool <iface>` on the suspect node — rules out
   NIC down.
7. Agent log — tells you whether the rendezvous has detected the
   failure yet.

## Likely causes, in order of probability

- **Dead rank** (process crash, host reboot, OOM-kill). Confirm:
  `pgrep -f trainer.py` on the suspect host returns empty; agent log
  reports worker failure.
- **Slow rank (straggler)** waiting on a slow kernel. Confirm: `py-spy`
  shows active kernel on the slow rank; per-step-time dispersion ratio
  is elevated — see exercise-04.
- **Fabric issue** (NIC/switch degradation). Confirm: fabric dashboard
  shows elevated port errors, `ibv_devinfo` flags a down link.
- **NCCL version mismatch** on a new node in the pool. Confirm:
  `python -c "import torch; print(torch.cuda.nccl.version())"` differs
  across ranks.

## Decision tree

- **If** the suspect rank's process is dead (`pgrep` empty): **let
  the elastic agent reshape** (configuration 3 watchdog will trigger
  this fast; otherwise wait for NCCL timeout). After reshape, confirm
  world size and first post-resume step in the trainer log.
- **If** the suspect rank is slow but alive and the dispersion ratio
  is > the orange threshold: **route to exercise-4 quarantine
  action** — the automation drains the node, reshape follows.
- **If** DCGM shows an Xid on the suspect host: **route to Class 4**
  (hardware fault).
- **If** fabric shows link flaps / errors: **route to mod-105 ch. 8's
  fabric runbook**. Drain and reshape around the suspect link.
- **If** NCCL versions differ across ranks: **evict the mismatched
  node** from the pool, reshape without it, and open a provisioning
  ticket.
- **Otherwise:** escalate to <platform on-call>.

## The rollback / recovery command

1. Drain the suspect node in the scheduler:
   `kubectl cordon <node>` / `scontrol update NodeName=<node>
   State=DRAIN Reason="class-3 straggler"`.
2. SIGKILL the surviving workers so the elastic agent starts a new
   rendezvous without the drained node: `<kill all workers>`.
3. The agent starts a new rendezvous at world size `N-1` within
   `join_timeout`. Confirm via `grep "rendezvous closed"
   <agent-log>`.
4. DCP `load` on the new world size proceeds automatically (exercise
   1). First post-resume step appears in the trainer log.
5. Verify: steady-state P99 step time returns to within 10% of
   baseline; dispersion ratio returns to green.

## What NOT to do

- Do not clear the quarantine on the drained node until Class 4's
  DCGM diagnostic passes. The quarantine's purpose is to prevent
  bringing the bad node back on the next job.
- Do not raise the NCCL timeout as a "fix". A silent slowdown that
  used to time out at 10 minutes still does damage before the
  timeout — you need to detect faster, not tolerate longer. See
  chapter 4 and exercise-02 for the watchdog pattern.
- Do not restart without `max-restarts` headroom. If the job has
  already restarted `max-restarts` times, the agent will exit
  instead of reshaping; you lose the run.

## Post-mortem note template

- Rank / node / step affected:
- Root cause (one sentence; not "NCCL was slow"):
- Blast radius:
- Detection lag (hang-onset → reshape complete):
- Follow-up (watchdog threshold tune, fabric ticket, provisioning
  drift fix, …):
```

### 2.6 `class-4-hardware-fault.md`

```markdown
# Class 4: Hardware fault

## When you get here

- **Symptom:** DCGM reports a severity-1 event — Xid, DBE ECC, remap-
  pending exhausted, thermal violation — or a Class 2/3 incident was
  diagnosed as rooted in hardware.
- **Severity:** sev-2 (training continues on surviving nodes).
- **Time-to-first-action target:** 10 minutes.

## Pre-flight — first 60 seconds

1. Capture DCGM state on the suspect host:
   `dcgmi diag -r 2 -g <group> > /tmp/dcgm-<host>-<ts>.txt`;
   `dcgmi dmon -e 100,101,251,252 -c 60`.
2. Capture `dmesg -T | tail -500` on the suspect host — ECC remap
   events, PCIe errors, OOM-killer entries.
3. Note the step at which the Class 3 or Class 2 incident fired.
4. Check whether the quarantine automation (exercise-4) has already
   drained the node.
5. Open the hardware ticket in <ticketing system> with the DCGM
   diagnostic attached.

## Tools you will use

1. DCGM — `dcgmi diag -r <level>` (1 = fast, 2 = medium, 3 = long)
   and `dcgmi dmon` for streaming field IDs (Xid, ECC SBE/DBE, remap,
   thermal). See chapter 6 field list.
2. `nvidia-smi --query-gpu=ecc.errors.uncorrected.aggregate.total
   --format=csv` — cross-check uncorrected ECC counter growth.
3. `dmesg -T` on the host — correlates PCIe / link errors with the
   training incident timestamp.
4. Scheduler node state — `kubectl describe node <host>` /
   `scontrol show node <host>` — confirms drain state and current
   label.
5. Fabric dashboard — rules out a NIC-side cause that *looks* like a
   GPU fault.

## Likely causes, in order of probability

- **ECC remap exhausted on an HBM.** Confirm: `dcgmi dmon` shows
  `remap_rows_pending` ≥ limit, or `dmesg` reports failed remaps.
  Node must be drained; GPU typically RMA'd.
- **Xid event on the GPU.** Confirm: `dmesg | grep -i xid` reports
  an Xid in the last hour. Severity depends on the Xid ID (NVIDIA
  Xid documentation).
- **Thermal throttle.** Confirm: `dcgmi dmon` shows
  `clock_throttle_reasons=thermal`. May be site / rack cooling, not
  the GPU itself.
- **PCIe link degradation.** Confirm: `lspci -vv <bdf>` shows link
  width below spec, or `dmesg` reports AER events.

## Decision tree

- **If** DCGM `diag -r 2` fails on the suspect host: **keep the node
  drained**, RMA ticket to <hardware ops>. Reshape around it.
- **If** DCGM `diag -r 2` passes but the incident fingerprints match
  (Xid or DBE in the last 24h): **keep drained**, schedule a
  `diag -r 3` overnight before release.
- **If** the fault is thermal and the DCGM diagnostic is clean:
  **keep drained short-term**, cross-ref the site cooling dashboard,
  and release only after two clean consecutive hours.
- **If** PCIe link is at reduced width: **keep drained**, reseat the
  card (ops task), re-run diagnostic.
- **Otherwise:** escalate to <hardware ops>; do NOT release until
  the RMA/repair ticket is resolved.

## The rollback / recovery command

Quarantine (usually done automatically by exercise-4):

1. `kubectl cordon <node>` / `scontrol update NodeName=<node>
   State=DRAIN Reason="class-4 hardware"`.
2. `kubectl label node <node> training.quarantine/active=true`
   (or SLURM feature equivalent) to keep the scheduler from re-
   allocating it.
3. Confirm the elastic agent has reshaped the live job around the
   drained node (see Class 3 recovery).

Clear (manual only, after RMA/pass):

1. `dcgmi diag -r 3 -g <group>` on the host — must PASS.
2. `nvidia-smi` — zero recent Xid, aggregate uncorrected ECC not
   growing.
3. `kubectl label node <node> training.quarantine/active-`.
4. `kubectl uncordon <node>`.
5. Log the clear in the run logbook with the diagnostic attached.

## What NOT to do

- **Never auto-clear a quarantine.** The exercise-4 automation
  explicitly requires a passing `dcgmi diag -r 2` before clear; the
  human step is the audit trail.
- Do not release a node whose Xid category falls in the "contact
  NVIDIA" bucket (per NVIDIA Xid documentation) without an RMA.
- Do not re-allocate a node to training while a long diagnostic is
  running — the diagnostic is incompatible with shared-GPU usage.
- Do not treat a one-off SBE ECC as Class 4. Correctable ECCs are
  expected; trend them. DBE / remap-exhausted / Xid are Class 4.

## Post-mortem note template

- Rank / node / step affected:
- Root cause (one sentence, with Xid ID or ECC category):
- Blast radius (steps lost, GPU-hours consumed, nodes drained):
- Detection lag (first DCGM signal → page → quarantine):
- Follow-up (RMA ticket, fleet-wide fingerprint audit, …):
```

### 2.7 `class-5-silent-corruption.md`

```markdown
# Class 5: Silent data corruption (SDC)

## When you get here

- **Symptom:** Cross-rank loss agreement is persistently violated — one
  rank's loss is drifting away from the cluster mean without a
  corresponding Class 1/2/4 signal — OR the exercise-4 compute-check
  hash divergence has fired.
- **Severity:** sev-1 once confirmed. Until confirmed, hold the
  classification: SDC is the class most often *mis*-classified as Class
  1 or Class 2 (per the chapter-7 OPT/Llama chronicles).
- **Time-to-first-action target:** 15 minutes (the confirm step is
  slow and must not be skipped).

## Pre-flight — first 60 seconds

1. Snapshot the last 5 DCP checkpoints' manifests and their
   loss-at-save values. Note the step at which cross-rank disagreement
   first exceeded the orange threshold (exercise 4).
2. Do NOT roll back yet. The most recent checkpoint may be the
   corrupted one.
3. Identify the suspect rank from the exercise-4 aggregator event
   stream (`orange` → `red` transition, which detector fired, which
   rank was named).
4. Pin the suspect node's hostname; alert hardware ops in parallel
   (Class 4 workflow may be triggered later).
5. Prepare the replay-drill environment: a known-good host (or hosts)
   outside the training allocation.

## Tools you will use

1. Exercise-4 aggregator events — the orange/red state machine timeline
   and the field that fired the transition.
2. Per-rank `trace.jsonl` — `jq '{step,rank,loss}' trace.jsonl` to plot
   per-rank loss trajectories across the suspect window.
3. DCP checkpoint manifest — `cat <ckpt-dir>/step-<N>/.metadata` to
   verify the shard set and byte counts are consistent across ranks.
4. Replay-drill harness — the exercise-4 stretch-goal replay drill;
   load a suspect checkpoint on known-good hardware and compare 100
   steps against the production trajectory.
5. Hardware fingerprint on the suspect host (`dcgmi diag -r 2`,
   `dmesg`) — Class 4 cross-walk.

## Likely causes, in order of probability

- **A silent GPU compute error** (SDC) on one rank. Confirm: the
  compute-check deterministic kernel hash differs on that rank.
- **A memory-corruption bug** (bad allocator, driver, kernel) producing
  numerical drift. Confirm: the drift persists across a process restart
  on the same host but disappears on a different host.
- **A data-side corruption** (bad shard, tokenizer drift). Confirm: the
  suspect rank's loss differs because it is seeing different data, not
  because it is computing differently. The compute-check hash matches
  across ranks in this case.
- **A false positive** from cross-rank loss agreement during a
  legitimate non-convergent regime (new modality, initialization
  disagreement). Confirm: the replay drill shows clean convergence on
  known-good hardware from the suspect checkpoint.

## Decision tree

- **If** the compute-check deterministic kernel hash differs on the
  suspect rank: **confirmed Class 5 + Class 4** — drain the node,
  hardware ticket, choose a rollback target that pre-dates the
  compute-check divergence onset (NOT just the last checkpoint).
- **If** compute-check hashes match but a rank's loss diverges:
  **run the replay drill** before any rollback. The drill answers
  "is the checkpoint corrupted?" definitively.
- **If** the replay drill reproduces the divergence: **roll back to
  the newest checkpoint whose replay drill PASSES**. This may be
  several checkpoints back. Record the "last-good step" in the
  logbook.
- **If** the replay drill does NOT reproduce the divergence:
  **re-classify as Class 1**, run the hardware diagnostic (Class 4),
  continue training.
- **Otherwise:** escalate to <ML-training lead> and <hardware ops>
  jointly.

## The rollback / recovery command

Replay drill (before any rollback):

1. Allocate a known-good GPU: `<job submission for a 1-node canary>`.
2. Copy the suspect checkpoint: `rsync -a <prod-ckpt>/step-<N>/
   <drill-host>:<drill-ckpt>/step-<N>/`.
3. Launch the trainer in replay-only mode for 100 steps against the
   same data shards:
   `python replay_drill.py --ckpt <drill-ckpt>/step-<N> --steps 100
   --out /tmp/drill-<N>.jsonl`.
4. Diff the replay loss trajectory against the production trajectory
   from the same step. A divergence at any step fails the drill.

Rollback (only after the replay drill picks a known-good step):

1. Stop training: `<kill torchrun agent>`.
2. Relaunch with `--ckpt-step <N-good>`; confirm the DCP load
   succeeded.
3. Keep the suspect rank's node drained for Class 4 follow-up.
4. Verify: 1000 steps of clean training with per-rank loss within
   baseline σ.

## What NOT to do

- **Do not roll back on first suspicion.** The most recent checkpoint
  may be corrupted. Run the replay drill first.
- Do not clear the suspect host without a passing DCGM `diag -r 3`
  AND a clean replay drill from the next job's first checkpoint.
- Do not expand the rollback window arbitrarily to be "safe". Pick
  the newest checkpoint that passes the replay drill; wasted
  recompute is a real cost (chapter 8 budget).
- Do not re-use the suspect checkpoint for downstream distillation /
  eval until it has been re-verified. Silent corruption contaminates
  anything it touches.

## Post-mortem note template

- Rank / node / step affected:
- Root cause (one sentence, with the detector that caught it):
- Blast radius (steps lost, replay drill cost, hardware ops ticket):
- Detection lag (first signal → classification → rollback):
- Follow-up (threshold tune, hardware ticket, replay-drill cadence,
  possibly a second-independent-rank voting scheme):
```

### 2.8 `appendix-a-logbook-translation.md`

```markdown
# Appendix A: Llama 3 §3.3.2 taxonomy → our classes

Llama 3's 54-day pretraining run reported 466 interruptions, of which
419 were unexpected. The chapter-7 pattern is to map this distribution
to *your* platform's response, not to copy the numbers. The purpose of
this appendix is to ensure every Llama 3 category has a plan on this
platform.[^llama3]

| Llama 3 category (§3.3.2) | Our class | Detector | Decision line | Estimated share of our incidents |
|---|---|---|---|---|
| Faulty GPU | Class 4 (and often Class 5 on-set) | DCGM Xid + ECC + exercise-4 compute-check hash | Class 4 drain + Class 5 replay drill | TBD — set from last-90-days logbook |
| GPU HBM3 memory | Class 4 (correctable) / Class 2 or Class 5 (uncorrectable) | DCGM SBE/DBE ECC counters | Class 4 drain if DBE / remap-exhausted; otherwise trend | TBD |
| Software bug | Class 2 (NaN) / Class 1 (divergence) / Class 3 (deadlock) | per-rank log + grad norm | Depends — follow the symptom's class | TBD |
| Network switch / cable / NIC | Class 3 (NCCL timeout) → mod-105 ch. 8 fabric runbook | fabric dashboard, `ibv_devinfo` | Drain node, reshape; fabric-side fix | TBD |
| Host maintenance (unplanned) | Class 4 | scheduler eviction event | Drain + reshape | TBD |
| GPU SRAM memory | Class 4 | Xid + DCGM | Drain | TBD |
| GPU system processor | Class 4 | Xid | Drain | TBD |
| NIC | Class 3 → mod-105 ch. 8 | `ibv_devinfo`, fabric dashboard | Drain | TBD |
| NCCL watchdog timeouts | Class 3 | NCCL log + exercise-02 watchdog | Reshape | TBD |
| Silent data corruption | Class 5 | exercise-4 cross-rank hash + loss agreement | Class 5 replay drill | TBD |
| GPU thermal interface and sensor | Class 4 | DCGM thermal + clock throttle | Drain + site cooling cross-check | TBD |
| SSD / filesystem | Class 3 (if it blocks save) / Class 5 (if it corrupts data) | DCP future error + cross-rank loss | Class 3 or Class 5 per symptom | TBD |
| Power supply | Class 4 | DCGM power + host BMC | Drain | TBD |
| Server chassis | Class 4 | host-health probes | Drain | TBD |
| Scheduler | Class 3 (indirect — the elastic agent handles) | scheduler state | Reshape | TBD |
| Other | Triage case-by-case; file as unclassified and backfill the taxonomy | — | — | TBD |

Each row's "estimated share of our incidents" is filled from your own
post-mortem harvester (see chapter 7's pattern). Until that data exists,
mark it `TBD`; a `TBD` is more honest than a fabricated percentage.

Note: the Llama 3 paper's exact category list for §3.3.2 is the
authoritative source. If NVIDIA or Meta publishes an updated taxonomy,
re-run this appendix.[^llama3]
```

### 2.9 `appendix-b-recovery-testing.md`

```markdown
# Appendix B: Recovery-path drill schedule

Chapter 7's pattern: recovery mechanisms must be exercised on a cadence
that beats the drift rate of the stack. The schedule below is the
starting point; owners and budgets are platform-specific.

| Cadence | Drill | Owner | Duration | Alert channel | Budget |
|---|---|---|---|---|---|
| Weekly (Mon 02:00 UTC) | Synthetic SIGKILL on canary training job; verify elastic reshape completes within budget. Replays exercise-02 configuration 2. | <on-call> | ~20 min | <Slack #training-oncall> | P50 reshape ≤ 90s; regression > 1.5× pages |
| Monthly (first Tue) | DCP resume-compat smoke test on current PyTorch/DCP/model release vs. the last 2 releases. Loads a reference checkpoint, trains 100 steps, checks loss parity. | <platform eng> | ~60 min | <Slack #training-platform> | Zero load failures; non-parity > σ pages |
| Quarterly (first week) | Rendezvous split-brain simulation: partition the rdzv endpoint from half the compute nodes. Confirm c10d "one side wins" or etcd quorum-decides. | <platform eng + oncall> | ~2 h | ticket + runbook update | Documented behavior matches expectation |
| Per major PyTorch/DCP release | End-to-end recovery from newest DCP format onto the next-oldest supported version. Exercises the DCP forward-compatibility claim. | <platform eng> | ~2 h | ticket | Load must succeed; any failure blocks release |

Each drill's output goes into the run logbook with:

- Date, operator, drill class.
- Timeline (five-component breakdown from chapter 1).
- Delta vs. previous drill of the same class.
- Any budget regression → open a follow-up ticket.

The purpose of the schedule is that a mechanism that is not drilled is
not a mechanism. If the weekly reshape drill has not fired this month,
the elastic path is assumed broken until the next successful drill.
```

## 3. Validation steps

1. **Template shape.** Every class playbook follows the exact section
   order: *When you get here, Pre-flight, Tools, Likely causes,
   Decision tree, Rollback/recovery, What NOT to do, Post-mortem note*.
   Reviewers can diff the section headers between two class pages and
   see no drift.

2. **No placeholders in production copies.** A learner version with
   `<...>` placeholders is acceptable during the exercise; a production
   version must have the placeholders replaced. The rubric row "no
   TODOs" catches this.

3. **Readability drill.** Hand `playbooks/` to a teammate who has read
   chapters 5 and 7 but not the platform docs. Have them respond to a
   described incident (one per class, drawn blind). Note which steps
   the teammate skipped or re-read; adjust the playbook.

4. **Decision lines are prescriptive.** Grep each class file for
   "consider", "possibly", "may want to". Replace with prescriptive
   commands or a numbered escalation path. Chapter 5 is explicit on
   this.

5. **Appendix A completeness.** Every Llama 3 §3.3.2 category maps to
   a class + a detector + a decision line. No category is unmapped.
   The "estimated share" column is allowed to be `TBD`, but never
   fabricated.

6. **Appendix B owners.** Every drill in the schedule has an owner
   (a role, not "the team"), a duration, an alert channel, and a
   budget. A row without an owner is a drill nobody runs.

7. **Cross-class consistency.** Class 3 and Class 4 both end in an
   elastic reshape; the recovery commands in both should produce the
   same observable end-state. Compare the two "The rollback / recovery
   command" sections side-by-side.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Template adherence | All five class files use the exact section order and heading names. | 2 |
| Concrete commands | No `<TODO>` in the production copy; every command, dashboard, and escalation name is filled. | 2 |
| Pre-flight | README's "first 60 seconds" checklist is present and ordered so the on-call snapshots before acting. | 1 |
| Decision lines | Every decision line is prescriptive (a specific command or an escalation), not advisory. | 2 |
| Class 1 keep-vs-rollback | Explicit threshold (self-recovery within N steps) for keep-going vs. roll-back-drop-LR. | 1 |
| Class 2 immediacy | "Kill immediately" line and the rank-local-vs-cluster-wide check before rollback. | 1 |
| Class 3 branching | Dead-rank vs. slow-rank vs. fabric branches each exist, each with the routing target. | 2 |
| Class 4 no-auto-clear | Clear command requires a passing DCGM diag, no auto-promotion. | 1 |
| Class 5 replay-first | Replay drill runs *before* rollback; rollback target is "newest checkpoint that passes replay". | 2 |
| Appendix A | Every Llama 3 §3.3.2 category mapped; unmapped rate is 0. | 2 |
| Appendix B | Four drills with owner + duration + budget; weekly reshape drill present. | 1 |
| Cross-references | Links to exercise-02 (reshape), exercise-04 (detectors), mod-105 ch. 8 (fabric) where relevant. | 1 |

Pass ≥ 14/18. Distinction = 17–18/18. Auto-fail if any class page contains
a `<TODO>` in a production copy, or if the Class 5 playbook recommends
rollback before replay.

## 5. Common mistakes

- **"Check the logs" without naming the log.** The most common
  playbook failure mode. Every bullet in the Tools section names the
  exact command or dashboard URL, not a generic action.
- **Decision lines written as advice.** "Consider rolling back" is
  not a decision. "Roll back to `<path>`" is.
- **Treating Class 5 like Class 1.** The chapter-7 OPT/Llama lesson is
  that SDC masquerades as divergence; a playbook that rolls back on
  divergence without the replay drill *confirms* the corruption into
  the new resume state.
- **Auto-clearing Class 4 quarantines.** The quarantine's purpose is
  to prevent re-allocation; auto-clear defeats the purpose. The clear
  step is deliberately manual and gated on a diagnostic.
- **Writing for a teammate who already knows the platform.** The
  acceptance bar is a *stranger* responding at 3 AM. If a command
  requires context not in the playbook, the playbook is wrong.
- **Compliance-document tone.** Chapter 5 explicitly compares the OPT
  logbook style (terse, pragmatic, sometimes profane) to a compliance
  document (hedging, lawyerly). Nobody reads the compliance version
  during an incident.
- **One-off runbooks that never revise.** The schedule in appendix B
  is what keeps the playbooks in sync with reality. Without it, the
  commands bit-rot faster than the platform drifts.

## 6. References

- Grattafiori et al. (2024), *The Llama 3 Herd of Models*, §3.3.2
  pretraining stability, incident taxonomy, and recovery-time
  numbers.[^llama3]
- Zhang et al. (2022), *OPT: Open Pre-trained Transformer Language
  Models* — the training chronicles cited as the archetypal
  logbook.[^opt]
- Google SRE Book, chapter 11 *Being On-Call*, and chapter 14
  *Managing Incidents*.[^sre-oncall][^sre-incidents]
- PyTorch, `torchrun` and TorchElastic references used by the Class 3
  decision line.[^torchrun]
- PyTorch, `torch.distributed.checkpoint` — the DCP load path invoked
  on rollback.[^dcp-ref]
- Course `training-pipeline-engineer-learning` chapters 5, 7 of
  mod-106 (local context — class taxonomy, OPT/Llama chronicles).

[^llama3]: Grattafiori et al., "The Llama 3 Herd of Models" — https://arxiv.org/abs/2407.21783 (see §3.3.2 for the incident taxonomy).
[^opt]: Zhang et al., "OPT: Open Pre-trained Transformer Language Models" — https://arxiv.org/abs/2205.01068 (the training chronicles are at the end).
[^sre-oncall]: *Site Reliability Engineering*, chapter 11 Being On-Call — https://sre.google/sre-book/being-on-call/
[^sre-incidents]: *Site Reliability Engineering*, chapter 14 Managing Incidents — https://sre.google/sre-book/managing-incidents/
[^torchrun]: PyTorch, `torchrun` — https://pytorch.org/docs/stable/elastic/run.html
[^dcp-ref]: PyTorch, `torch.distributed.checkpoint` — https://pytorch.org/docs/stable/distributed.checkpoint.html
