# exercise-02 — torchrun Elastic Reshape Drill — Solution

## 1. Solution overview

This is an **implementation + measurement** exercise. The deliverable is a
`torchrun`-launched training job using TorchElastic with a documented
rendezvous backend, plus a repeatable "kill a node, time the recovery"
script run under three NCCL-timeout / watchdog configurations. The
`report.md` is a runbook-quality timeline — "on this cluster, on this
date, a kill-at-step-N took T seconds from SIGKILL to first post-resume
step".

The APIs, options, and lifecycle below come from the PyTorch `torchrun`
and TorchElastic documentation.[^torchrun][^elastic-launch][^elastic-rdzv]
The NCCL `init_process_group(timeout=…)` semantics come from the
`torch.distributed` reference.[^torch-dist]

No invented numbers. Every timeline in the solution template is written
with placeholders the learner fills in from their own traces.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-02-torchrun-elastic-reshape-drill/
├── launch/
│   ├── launch_c10d.sh         # torchrun launch spec, c10d rdzv
│   ├── launch_etcd.sh         # (optional) etcd rdzv variant
│   └── env.sh                 # NCCL / timeout / log-dir knobs
├── drill/
│   ├── kill_node.sh           # SIGKILL the torchrun agent on target node
│   ├── simulate_kill.sh       # single-node fallback (one agent of two)
│   └── watchdog.py            # per-step timing all-reduce for config 3
├── traces/                    # per-rank logs, agent logs (gitignored)
└── report.md
```

The trainer itself is the one from exercise-01 — no new model is written
here.

### 2.2 Launch spec (configuration 1 — baseline)

```bash
# launch/launch_c10d.sh — configuration 1, default NCCL timeout
#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

: "${MIN_NODES:=3}"
: "${MAX_NODES:=4}"
: "${RDZV_ID:=mod106-ex02-$(date +%Y%m%d)}"
: "${RDZV_ENDPOINT:=head-node.example.internal:29400}"
: "${MAX_RESTARTS:=3}"

export LOGLEVEL=INFO
export TORCH_DISTRIBUTED_DEBUG=INFO
export NCCL_DEBUG=INFO
# Default NCCL comm timeout — see trainer.py: init_process_group(timeout=600s)

torchrun \
    --nnodes="${MIN_NODES}:${MAX_NODES}" \
    --nproc_per_node=8 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${RDZV_ENDPOINT}" \
    --rdzv-id="${RDZV_ID}" \
    --rdzv-conf=join_timeout=600,read_timeout=120 \
    --max-restarts="${MAX_RESTARTS}" \
    --log-dir="${LOG_DIR}/ex02" \
    --redirects=3 --tee=3 \
    ../../exercise-01-dcp-async-save-and-reshard/trainer.py \
        --ckpt-dir "${CKPT_DIR}" \
        --save-mode async --save-every 100 \
        --max-steps 50000 \
        --trace "${TRACE_DIR}/trace-cfg1.jsonl"
```

Design choices to defend in `report.md`:

- `--nnodes=MIN:MAX`: `MIN=3` keeps the job running after one node loss on a
  4-node allocation; `MAX=4` lets the job rejoin without a reshape when the
  failed node is replaced. See TorchElastic `nnodes` semantics.[^torchrun]
- `--rdzv-backend=c10d`: single-process rendezvous in-tree; fine for
  this exercise. `etcd` is noted as the production option in the Comparative
  Interpretation section of the report.[^elastic-rdzv]
- `--max-restarts=3`: three restarts of the worker group is enough to cover
  the single kill plus two incidental re-rendezvouses within a drill window
  without infinite-looping on a persistently-bad node.[^elastic-launch]
- `join_timeout=600s`: waits up to 10 minutes for stragglers to join the
  new rendezvous. On a known-fast cluster you can tune down; this is the
  value the baseline is measured against.

### 2.3 The three configurations

| Config | `init_process_group` timeout | Watchdog | Rationale |
|---|---|---|---|
| 1 (baseline) | 600 s (10 min default)[^torch-dist] | off | What the cluster ships with. |
| 2 (aggressive) | 60 s | off | Fast-detect; test whether steady state still clean. |
| 3 (watchdog + aggressive) | 60 s | per-K-step all-reduce timing abort | Detect faster than NCCL for predictable hangs. |

Configuration 3's watchdog:

```python
# drill/watchdog.py — invoked inside trainer.py's step loop
import time, torch, torch.distributed as dist

class StepTimeWatchdog:
    """
    Every K steps, all-reduce the local step time. If any rank's step time
    exceeds `abort_sec`, SIGABRT the process so the agent restarts the
    worker group before NCCL's own timeout fires.
    """
    def __init__(self, k_steps=10, abort_sec=30.0):
        self.k = k_steps
        self.abort = abort_sec
        self._last_wall = time.monotonic()

    def tick(self, step):
        now = time.monotonic()
        dt = now - self._last_wall
        self._last_wall = now
        if step % self.k != 0:
            return
        t = torch.tensor([dt], device="cuda", dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if t.item() > self.abort:
            msg = f"[watchdog] max step time {t.item():.1f}s > {self.abort}s, aborting"
            print(msg, flush=True)
            dist.destroy_process_group()
            raise SystemExit(99)   # distinctive exit code for the agent
```

The watchdog uses an **all-reduce** (not an all-gather of each rank's
value) because the failure signature is "slow rank"; one rank's P99 is the
cluster's P99 under elastic.

### 2.4 Kill scripts

```bash
# drill/kill_node.sh — multi-node kill
#!/usr/bin/env bash
set -euo pipefail
TARGET="${1:?target hostname required}"

# Snapshot state before the kill — the report needs this.
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "${TRACE_DIR}/kill-${STAMP}"

ssh "${TARGET}" "dmesg -T | tail -200" > "${TRACE_DIR}/kill-${STAMP}/dmesg.txt" || true
ssh "${TARGET}" "nvidia-smi" > "${TRACE_DIR}/kill-${STAMP}/nvidia-smi.txt" || true
ssh "${TARGET}" "ps -ef | grep torchrun" > "${TRACE_DIR}/kill-${STAMP}/procs.txt" || true

# t = 0: SIGKILL the torchrun agent.
echo "t=0: $(date -u +%H:%M:%S.%3N) SIGKILL torchrun on ${TARGET}"
ssh "${TARGET}" "pkill -9 -f 'torchrun.*trainer.py'"
```

For a single-node allocation, `simulate_kill.sh` kills one of two agents
running against a GPU subset. This is documented in the report as a
reduced-fidelity drill — it covers the rendezvous + reshape half but not
the NIC-fault / node-reboot half.

### 2.5 `report.md` template (section shape, no invented numbers)

```markdown
# Elastic reshape drill — <date>, <cluster name>

## Environment
- PyTorch: <pinned version>
- CUDA / NCCL / cuDNN: <pinned>
- Nodes: <N × model, interconnect summary>
- Rendezvous: c10d, endpoint <head-node:port>
- Trainer: exercise-01 `trainer.py`, save-every 100, async

## Section 2 — Steady-state baseline (10 min, no kills)
- Mean step time: <ms>
- P99 step time: <ms>
- DCP saves in window: <N> (mean cost <ms>)
- Rendezvous re-generations: <should be 0>

## Section 3.1 — Configuration 1 (NCCL 10 min, no watchdog)

### Setup
- Kill target: <hostname>, worker PIDs <pid-list>
- Kill method: `kill -9 <torchrun agent PID>` at step <N>

### Timeline
| Event | Wall-clock | Δ from kill |
|---|---|---|
| SIGKILL sent on <host> | HH:MM:SS.sss | +0.000 s |
| First "stuck" signal on surviving rank | HH:MM:SS.sss | +<Δ> s |
| NCCL timeout fires on surviving workers | HH:MM:SS.sss | +<Δ> s |
| Agent detects worker failure, initiates re-rendezvous | HH:MM:SS.sss | +<Δ> s |
| New rendezvous closes, new generation issued | HH:MM:SS.sss | +<Δ> s |
| New workers launched on surviving nodes | HH:MM:SS.sss | +<Δ> s |
| `init_process_group` succeeds on new world size | HH:MM:SS.sss | +<Δ> s |
| DCP `load` completes | HH:MM:SS.sss | +<Δ> s |
| First post-resume training step | HH:MM:SS.sss | +<Δ> s |

### Delta budget (chapter 1 five-component breakdown)
| Component | Seconds | Source |
|---|---|---|
| Detection (SIGKILL → first "stuck") | | NCCL comm timeout |
| Diagnosis (first "stuck" → agent reacts) | | agent log |
| Rendezvous (agent reacts → new generation) | | rdzv log |
| Load (new workers → DCP load done) | | trainer log |
| Warm-up (load done → first step) | | trainer log |

### Loss trace
- Last pre-kill step: <N>, loss <value>
- First post-resume step: <N+1>, loss <value>
- Interpretation: <within last-50-step σ / larger drift explained>

## Section 3.2 — Configuration 2 (NCCL 60s, no watchdog)
<same table shape>

## Section 3.3 — Configuration 3 (NCCL 60s + per-K-step watchdog)
<same table shape; expect watchdog to beat NCCL>

## Section 4 — Comparative interpretation
- Effect of the NCCL timeout: <Δ seconds, any false-positive rendezvous?>
- Effect of the watchdog: <beat NCCL by how much, FP rate during baseline>
- Production recommendation: <config + defense tied to ch. 4 trade-off>

## Section 5 — Failure modes hit and diagnosed
1. <symptom> → <diagnosis> → <fix>
2. ...
3. ...
```

### 2.6 Expected shape of results (not invented numbers)

The learner should see a pattern like:

- **Config 1 recovery time is dominated by the NCCL timeout.** Of the
  five components, "detection" absorbs 10 minutes while every other
  component is seconds-to-tens-of-seconds. This matches the chapter-4
  diagnosis that the default NCCL timeout is the single biggest lever on
  recovery time for a dead-rank failure.[^torch-dist]

- **Config 2 shifts the dominant component from detection to
  rendezvous+load.** The tail is now the DCP load (storage-bandwidth
  bound; cross-reference exercise-01's save bench) and the rendezvous
  join timeout.

- **Config 3 can detect faster than NCCL** for failures that stop the
  worker without closing the TCP connection (e.g., `kill -STOP`,
  memory-bus hang). For a clean `kill -9`, NCCL's own timeout at 60 s is
  usually comparable to the watchdog's K-step cadence; the watchdog's
  real win is on silent slowdowns, which is exercise-04's territory.

These are **shapes, not numbers**. The learner reports their actual
numbers.

## 3. Validation steps

1. **Launch-spec reproducibility.** A reviewer can run `bash
   launch/launch_c10d.sh` on the lab cluster (with their own
   `RDZV_ENDPOINT`) and reach steady-state training within 5 minutes,
   with zero rendezvous re-generations.

2. **Baseline section present.** `report.md` section 2 has mean step
   time, P99, DCP save count + cost. A missing baseline fails the
   review — you cannot interpret the drill timelines without it.

3. **Three drills, three timelines.** Each of sections 3.1–3.3 has a
   full timeline table with *numeric* wall-clock offsets from the
   kill, computed from the agent + worker logs saved in `traces/`.

4. **Timeline numbers are reproducible.** Pick any row of the Config 1
   table; the reviewer should be able to find the corresponding line in
   `traces/kill-<stamp>/` and verify the timestamp.

5. **Delta budget totals match the timeline.** Sum the five
   delta-budget rows per configuration; it should equal the "first
   post-resume step" offset.

6. **Loss continuity.** Each drill's pre- and post-kill loss values are
   plotted (or tabulated) at the kill boundary. Drift beyond 3× the
   last-50-step rolling stddev must be called out and discussed, not
   hidden.

7. **Production recommendation is defended.** Section 4 names *one*
   configuration as the production pick and defends it against the
   chapter-4 trade-off between fast detection and false-positive risk.
   "Either works" is not a defense.

8. **Failure modes are real.** The three issues in Section 5 cite the
   specific log line that was the diagnostic clue, not a generic
   "sometimes rendezvous fails".

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Launch spec complete | `--nnodes`, `--rdzv-backend`, `--rdzv-endpoint`, `--rdzv-id`, `--max-restarts`, `--rdzv-conf`, `init_process_group(timeout=…)` all pinned and defended. | 2 |
| Baseline (section 2) | Mean step, P99, DCP count, zero re-rendezvous — with numbers from the traces. | 2 |
| Three configurations | Each timeline table has 9 rows with monotonic non-decreasing deltas. | 3 |
| Delta budget | Each configuration maps the five chapter-1 recovery components; sums are consistent. | 2 |
| Loss continuity | Pre- and post-kill loss reported per drill; drift is interpreted, not ignored. | 1 |
| Watchdog impl | Config 3 watchdog is an all-reduce (not a local timer); emits a distinctive exit code. | 1 |
| Comparative paragraph | One-paragraph verdict per axis; production pick defended with chapter-4 trade-off language. | 2 |
| Failure modes | Three real issues, each with symptom / diagnosis / fix tied to a saved log line. | 2 |
| No invented data | Any hardware limitation (single node, no second drill) is called out. | 1 |
| Reproducibility | `launch/`, `drill/`, and `traces/` are in the directory; another engineer can replay. | 1 |

Pass ≥ 12/17. Distinction = 16–17/17. Auto-fail if any timeline number is
not reproducible from `traces/`.

## 5. Common mistakes

- **Skipping the baseline.** Reports that jump straight to the drills
  cannot distinguish a steady-state slowdown from a drill-induced one.
- **Reporting only the "total recovery time".** Hiding the five
  components inside one number loses the signal that chapter 4 wants
  — *which* component is the dominant cost dictates the fix.
- **Running the watchdog as a per-rank local timer.** Each rank's clock
  drifts and a healthy-but-slow rank will falsely abort. An all-reduce
  on step time is the correct cross-rank primitive.
- **Setting NCCL timeout below the P99 step time.** During the first
  few big batches post-resume, step time can exceed steady-state P99;
  a 30 s timeout then false-positives on a healthy resume. Floor the
  timeout at `~2 × baseline P99`.
- **Not clearing the rdzv-id between drills.** With c10d the store
  lives with the endpoint process; a stale `rdzv-id` makes the next
  rendezvous wait for phantom ranks. With etcd, purge the
  `--rdzv-id` key.[^elastic-rdzv]
- **Comparing wall-clock across configurations without identical
  kill-at-step.** Kill at the same step (or within a window) across the
  three drills — step-time variance can confound the comparison if the
  kill lands in a different point of the curve.
- **Relying on `--redirects` alone for agent logs.** The agent's own
  log (as opposed to the worker's) is in `--log-dir`, and it is the
  source of truth for "when did the rendezvous re-close". Capture it.

## 6. References

- PyTorch, `torchrun` (TorchElastic launcher) reference.[^torchrun]
- PyTorch, TorchElastic launcher internals.[^elastic-launch]
- PyTorch, TorchElastic rendezvous (c10d / etcd backends).[^elastic-rdzv]
- PyTorch, `torch.distributed.init_process_group` — `timeout`
  semantics.[^torch-dist]
- PyTorch, `torch.distributed.checkpoint` — DCP load path invoked on
  resume.[^dcp-ref]
- Course `training-pipeline-engineer-learning` chapters 1, 4, 6 of
  mod-106 (local context — five-component recovery breakdown, elastic
  flow, step-time histogram).

[^torchrun]: PyTorch, `torchrun` — https://pytorch.org/docs/stable/elastic/run.html
[^elastic-launch]: PyTorch, TorchElastic launcher — https://pytorch.org/docs/stable/elastic/launcher.html
[^elastic-rdzv]: PyTorch, TorchElastic rendezvous — https://pytorch.org/docs/stable/elastic/rendezvous.html
[^torch-dist]: PyTorch, `torch.distributed.init_process_group` — https://pytorch.org/docs/stable/distributed.html
[^dcp-ref]: PyTorch, `torch.distributed.checkpoint` — https://pytorch.org/docs/stable/distributed.checkpoint.html
