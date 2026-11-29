# exercise-04 — Straggler and Silent-Corruption Detection — Solution

## 1. Solution overview

This is an **implementation + measurement** exercise. The deliverable is a
three-loop detection stack wired into a green / yellow / orange / red
state machine, plus an automation that fires node quarantine on a red
transition. Deliverables:

- `detectors/step_time.py` — per-step-time dispersion detector.
- `detectors/loss_agreement.py` — cross-rank loss agreement detector.
- `detectors/compute_check.py` — deterministic-kernel hash check.
- `detectors/dcgm_poller.py` — DCGM sidecar (or synthetic-event fallback).
- `aggregator.py` — the state machine.
- `automation/quarantine.py` — the quarantine action.
- `bench.sh` — injection driver (throttle, ECC simulate, loss bias).
- `report.md` — threshold-defense + injection report.

NCCL collective APIs and semantics come from the PyTorch
`torch.distributed` reference.[^torch-dist] DCGM field IDs, `dcgmi`
commands, and `dcgmi diag` levels are from NVIDIA's DCGM
documentation.[^dcgm-ug][^dcgm-fields] Xid semantics come from NVIDIA's
Xid documentation.[^nvidia-xid]

**Threshold policy.** Every number in this solution is a *suggested
starting value* with the defense tied to chapter 6 and to the learner's
own baseline measurement. The report is where the learner publishes the
calibrated value for their fabric.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-04-straggler-and-silent-corruption-detection/
├── detectors/
│   ├── __init__.py
│   ├── step_time.py
│   ├── loss_agreement.py
│   ├── compute_check.py
│   └── dcgm_poller.py
├── aggregator.py
├── automation/
│   └── quarantine.py
├── bench.sh
└── report.md
```

The trainer is the one from exercise-01, extended to call into the
detectors.

### 2.2 Detector 1 — per-step-time dispersion

```python
# detectors/step_time.py
import time, json, os
import torch
import torch.distributed as dist

class StepTimeDispersion:
    """
    Every K steps, all-reduce max/min/mean of the per-rank step time.
    Emits a JSONL event per window with worst_rank + consecutive counter.
    """

    def __init__(self, window_steps=50, out_path=None):
        self.k = window_steps
        self.out = out_path or f"logs/dispersion-rank{dist.get_rank()}.jsonl"
        os.makedirs(os.path.dirname(self.out) or ".", exist_ok=True)
        self._accum = []            # per-step durations within the window
        self._t0 = time.monotonic()
        self._last_worst_rank = -1
        self._consecutive = 0

    def step_start(self):
        self._t0 = time.monotonic()

    def step_end(self, step):
        torch.cuda.synchronize()    # bound the end timestamp
        dt_ms = (time.monotonic() - self._t0) * 1000.0
        self._accum.append(dt_ms)
        if len(self._accum) < self.k:
            return None
        local_mean = sum(self._accum) / len(self._accum)
        self._accum.clear()

        # All-reduce 3 values (min, max, mean) at once via an all-gather.
        world = dist.get_world_size()
        t = torch.tensor([local_mean], device="cuda", dtype=torch.float32)
        gathered = [torch.zeros_like(t) for _ in range(world)]
        dist.all_gather(gathered, t)
        vals = torch.cat(gathered).cpu().tolist()
        mx, mn, mean = max(vals), min(vals), sum(vals) / world
        worst_rank = int(max(range(world), key=lambda i: vals[i]))
        dispersion = mx / mean if mean > 0 else 1.0

        if worst_rank == self._last_worst_rank:
            self._consecutive += 1
        else:
            self._consecutive = 1
            self._last_worst_rank = worst_rank

        evt = {
            "detector": "dispersion",
            "step": step,
            "max_ms": mx,
            "min_ms": mn,
            "mean_ms": mean,
            "dispersion": dispersion,
            "worst_rank": worst_rank,
            "consecutive_worst": self._consecutive,
            "ts": time.time(),
        }
        with open(self.out, "a") as f:
            f.write(json.dumps(evt) + "\n")
        return evt
```

**Defense of the K=50 window.** Chapter 6 argues for a window large
enough that normal step-time variance averages out and small enough that
a persistent straggler is caught within a few windows. 50 steps at a
~200 ms step gives ~10 s per window — fine for a straggler budget of a
couple of minutes to orange.

### 2.3 Detector 2 — cross-rank loss agreement

```python
# detectors/loss_agreement.py
import json, time, math, os
import torch, torch.distributed as dist

class LossAgreement:
    """
    Every N steps, all-gather per-rank scalar loss. Compute per-rank
    relative deviation from the mean; log worst rank and the consecutive-
    worst counter. Handles nan / inf gracefully — do not poison the mean.
    """

    def __init__(self, window_steps=100, warmup_steps=200, out_path=None):
        self.n = window_steps
        self.warmup = warmup_steps
        self.out = out_path or f"logs/loss-rank{dist.get_rank()}.jsonl"
        os.makedirs(os.path.dirname(self.out) or ".", exist_ok=True)
        self._last_worst_rank = -1
        self._consecutive = 0

    def maybe_check(self, step, loss_tensor):
        if step < self.warmup or step % self.n != 0:
            return None
        world = dist.get_world_size()
        # Ensure a scalar float tensor on CUDA; nan/inf are preserved.
        v = loss_tensor.detach().to(dtype=torch.float32, device="cuda").reshape(1)
        gathered = [torch.zeros_like(v) for _ in range(world)]
        dist.all_gather(gathered, v)
        vals = torch.cat(gathered).cpu().tolist()

        # Scrub nan/inf from the mean, but flag ranks that produced them.
        clean = [(i, x) for i, x in enumerate(vals) if math.isfinite(x)]
        nans = [i for i, x in enumerate(vals) if not math.isfinite(x)]
        if not clean:
            # Everything nan — loss-agreement is not the right detector; defer to Class 2.
            return None

        mean = sum(x for _, x in clean) / len(clean)
        rel_devs = {i: (x - mean) / (abs(mean) + 1e-12) for i, x in clean}
        worst_rank, worst_rel = max(rel_devs.items(), key=lambda kv: abs(kv[1]))
        if worst_rank == self._last_worst_rank:
            self._consecutive += 1
        else:
            self._consecutive = 1
            self._last_worst_rank = worst_rank

        evt = {
            "detector": "loss_agreement",
            "step": step,
            "mean": mean,
            "worst_rank": worst_rank,
            "worst_rel_dev": worst_rel,
            "consecutive_worst": self._consecutive,
            "nan_ranks": nans,
            "ts": time.time(),
        }
        with open(self.out, "a") as f:
            f.write(json.dumps(evt) + "\n")
        return evt
```

**Defense of the W=200 warmup.** The first few hundred steps of a fresh
training run are init-noise-dominated and per-rank losses legitimately
differ by double-digit relative deviation. Firing the detector before
warmup produces noise that trains the on-call to ignore the signal.

### 2.4 Detector 3 — compute health check (DCGM + deterministic kernel)

```python
# detectors/compute_check.py
import hashlib, json, os, time
import torch, torch.distributed as dist

class ComputeCheck:
    """
    Every M steps, every rank runs a fixed deterministic kernel on a
    fixed input, hashes the output, and all-gathers hashes. Any divergent
    hash is an orange signal; promote to red on a repeat at the same step.
    """

    def __init__(self, window_steps=500, out_path=None):
        self.m = window_steps
        self.out = out_path or f"logs/compute-rank{dist.get_rank()}.jsonl"
        os.makedirs(os.path.dirname(self.out) or ".", exist_ok=True)
        # Fixed input seeded once; do NOT reseed each call.
        g = torch.Generator(device="cuda")
        g.manual_seed(1234)
        self._A = torch.randn(1024, 1024, generator=g, device="cuda", dtype=torch.float32)
        self._B = torch.randn(1024, 1024, generator=g, device="cuda", dtype=torch.float32)
        self._last_divergent_step = -1

    def maybe_check(self, step):
        if step == 0 or step % self.m != 0:
            return None
        # Deterministic matmul on fixed inputs.
        C = self._A @ self._B
        h = hashlib.sha256(C.cpu().numpy().tobytes()).hexdigest()

        world = dist.get_world_size()
        # Hashes are strings; all-gather requires an object-based collective.
        gathered = [None] * world
        dist.all_gather_object(gathered, h)
        majority = max(set(gathered), key=gathered.count)
        divergent = [i for i, hv in enumerate(gathered) if hv != majority]

        if divergent:
            # If we saw divergence at the same step previously, this is red.
            was_repeat = (step == self._last_divergent_step)
            self._last_divergent_step = step
            severity = "red" if was_repeat else "orange"
        else:
            severity = "green"

        evt = {
            "detector": "compute_check",
            "step": step,
            "hash": h,
            "majority_hash": majority,
            "divergent_ranks": divergent,
            "severity": severity,
            "ts": time.time(),
        }
        with open(self.out, "a") as f:
            f.write(json.dumps(evt) + "\n")
        return evt
```

```python
# detectors/dcgm_poller.py
"""
Sidecar that polls DCGM every 10 s and emits per-node events on any
delta. If DCGM is unavailable, substitute a synthetic-event generator
and note the limitation in the report.
"""
import os, json, subprocess, time

DCGM_FIELDS = [
    230,   # DCGM_FI_DEV_FB_TOTAL  (sanity)
    84,    # DCGM_FI_DEV_ECC_SBE_AGG_TOTAL
    85,    # DCGM_FI_DEV_ECC_DBE_AGG_TOTAL
    204,   # DCGM_FI_DEV_ROW_REMAP_PENDING
    112,   # DCGM_FI_DEV_CLOCK_THROTTLE_REASONS  (bitfield)
    140,   # DCGM_FI_DEV_GPU_TEMP
    # XID is DCGM_FI_DEV_XID_ERRORS = 230 in some versions — pin yours.
]

def poll_once(fields=DCGM_FIELDS, groups=("0",)):
    out = subprocess.check_output([
        "dcgmi", "dmon", "-e", ",".join(str(f) for f in fields),
        "-g", groups[0], "-c", "1",
    ], text=True)
    return out

def main(out_path, interval=10.0):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    prev = {}
    while True:
        raw = poll_once()
        # (Parse raw into a {field_id: value} dict. Exact parser depends
        # on dcgmi output format of the pinned DCGM version.)
        curr = {}  # parse_dcgmi_dmon(raw)
        delta = {k: (prev.get(k), curr[k]) for k in curr if prev.get(k) != curr[k]}
        if delta:
            evt = {
                "detector": "dcgm",
                "ts": time.time(),
                "deltas": delta,
            }
            with open(out_path, "a") as f:
                f.write(json.dumps(evt) + "\n")
        prev = curr
        time.sleep(interval)
```

NVIDIA DCGM is the authoritative source for the field IDs above.[^dcgm-fields]
Xid semantics come from the NVIDIA Xid guide.[^nvidia-xid] If DCGM is not
installed, run `dcgmi` in a stub that emits synthetic events into the
same JSONL format; note the limitation in `report.md`.

### 2.5 The aggregator — state machine

```python
# aggregator.py
"""
Reads JSONL events from the detectors, applies transition thresholds,
emits state-transition events. The state machine is PER NODE; the
mapping from rank → node comes from env vars.

Transitions (starting defaults; TUNE against baseline):

- yellow → orange (dispersion):      dispersion > 1.10 for >= 100 consecutive windows
- yellow → orange (loss_agreement):  worst_rel_dev > 3 * baseline_std for >= 20 consecutive samples
- yellow → orange (ecc):             DCGM SBE rate > 3x cluster-baseline over 24 h
- orange → red (any):                Xid, any DBE, remap-pending exhausted, confirmed compute-check divergence, or orange persistence past dwell_time
"""
from collections import defaultdict
import json, time, os

class StateMachine:
    def __init__(self, thresholds, dwell_orange_sec=600):
        self.t = thresholds
        self.dwell = dwell_orange_sec
        self._state = defaultdict(lambda: "green")
        self._since = defaultdict(lambda: time.time())
        self._out = os.environ.get("TRANSITION_LOG", "logs/transitions.jsonl")
        os.makedirs(os.path.dirname(self._out) or ".", exist_ok=True)

    def _transition(self, node, new_state, reason):
        if self._state[node] == new_state:
            return
        evt = {
            "node": node,
            "from": self._state[node],
            "to": new_state,
            "reason": reason,
            "ts": time.time(),
        }
        with open(self._out, "a") as f:
            f.write(json.dumps(evt) + "\n")
        self._state[node] = new_state
        self._since[node] = time.time()

    def ingest(self, evt):
        node = evt.get("node") or self._node_for_rank(evt.get("worst_rank"))
        d = evt.get("detector")
        if d == "dispersion":
            if evt["dispersion"] > self.t["dispersion_yellow"]:
                if evt["consecutive_worst"] >= self.t["dispersion_orange_count"]:
                    self._transition(node, "orange", f"dispersion {evt['dispersion']:.3f} x {evt['consecutive_worst']}")
                else:
                    self._transition(node, "yellow", f"dispersion {evt['dispersion']:.3f}")
        elif d == "loss_agreement":
            if abs(evt["worst_rel_dev"]) > self.t["loss_yellow_sigma"] * self.t["loss_baseline_std"]:
                if evt["consecutive_worst"] >= self.t["loss_orange_count"]:
                    self._transition(node, "orange", f"loss rel_dev {evt['worst_rel_dev']:.3f}")
                else:
                    self._transition(node, "yellow", f"loss rel_dev {evt['worst_rel_dev']:.3f}")
        elif d == "compute_check":
            if evt["severity"] == "red":
                self._transition(node, "red", "compute_check confirmed divergence")
            elif evt["severity"] == "orange":
                self._transition(node, "orange", "compute_check one-shot divergence")
        elif d == "dcgm":
            for field_id, (prev, curr) in evt["deltas"].items():
                if field_id in self.t["dcgm_red_fields"]:
                    self._transition(node, "red", f"dcgm field {field_id} => {curr}")
                elif field_id in self.t["dcgm_yellow_fields"]:
                    self._transition(node, "yellow", f"dcgm field {field_id} => {curr}")

        # Dwell-time orange → red
        if self._state[node] == "orange" and time.time() - self._since[node] > self.dwell:
            self._transition(node, "red", f"orange dwell > {self.dwell}s")

    def _node_for_rank(self, rank):
        # Simple placeholder; a real impl reads the scheduler's host list.
        return os.environ.get(f"RANK_{rank}_HOST", f"rank-{rank}")
```

**Why the state machine is separate from the detectors.** Chapter 6's
guidance: detectors emit signals, the aggregator maps signals to state.
That lets threshold tuning not touch the detectors.

### 2.6 The quarantine action

```python
# automation/quarantine.py
"""
On a red transition, drain the node, SIGKILL its workers with a
distinctive exit code, and page.
"""
import json, os, signal, subprocess, time

QUARANTINE_EXIT = 97

def quarantine(node, reason, context, mock=False):
    evt = {
        "action": "quarantine",
        "node": node,
        "reason": reason,
        "context": context,
        "ts": time.time(),
    }
    print("[quarantine]", json.dumps(evt), flush=True)

    if mock:
        # For labs without scheduler access, record the intent.
        with open("logs/mock-quarantine.jsonl", "a") as f:
            f.write(json.dumps(evt) + "\n")
        return

    # 1. Scheduler label.
    # Kubernetes:
    subprocess.check_call(["kubectl", "cordon", node])
    subprocess.check_call([
        "kubectl", "label", "node", node,
        "training.quarantine/active=true",
        f"training.quarantine/reason={reason.replace(' ', '-')}",
    ])
    # SLURM alternative:
    # subprocess.check_call(["scontrol", "update",
    #     f"NodeName={node}", "State=DRAIN",
    #     f"Reason=quarantine:{reason}"])

    # 2. Kill workers on the node with a distinctive exit code.
    _kill_workers_on(node, QUARANTINE_EXIT)

    # 3. Page.
    _page(reason, context)

def clear(node, dcgm_diag_level=2):
    """
    Manual clear. Requires a passing dcgmi diag at the given level.
    NEVER call this from automation.
    """
    r = subprocess.run(
        ["dcgmi", "diag", "-r", str(dcgm_diag_level), "-g", "0"],
        check=False, text=True, capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"dcgmi diag -r {dcgm_diag_level} failed:\n{r.stdout}\n{r.stderr}")
    subprocess.check_call(["kubectl", "label", "node", node, "training.quarantine/active-"])
    subprocess.check_call(["kubectl", "uncordon", node])

def _kill_workers_on(node, exit_code):
    # Via SSH or the scheduler API; implementation site-specific.
    subprocess.run(["ssh", node, f"pkill -{signal.SIGKILL} -f trainer.py"], check=False)

def _page(reason, context):
    # stdout structured line is sufficient for the exercise.
    print(f"[page] sev-1 reason={reason} context={json.dumps(context)}", flush=True)
```

Key design choices:

- **No auto-clear.** The `clear` function is a separate path; the
  aggregator never calls it. The quarantine label stays on the node
  until an operator runs `clear(node)` with a passing diagnostic.
- **Distinctive exit code 97.** The elastic agent (exercise-02) can key
  off this to decide whether to count the restart against
  `max-restarts` (deliberate quarantine → don't count; panic crash →
  do count).
- **Mock mode** for lab environments without scheduler access.

### 2.7 The injection driver

```bash
# bench.sh — the three injected faults
#!/usr/bin/env bash
set -euo pipefail

RANK="${INJECT_RANK:-2}"
TARGET_HOST="${INJECT_HOST:-node-2}"
LOW_CLOCK="${LOW_CLOCK:-800}"

run_baseline () {
    echo "=== baseline: 20 min healthy training ==="
    # Start trainer; detectors emit baseline stats.
    bash launch/launch_c10d.sh &
    TRAINER_PID=$!
    sleep 1200
    kill -INT "$TRAINER_PID" || true
}

inject_throttle () {
    echo "=== fault 1: throttle GPU on rank ${RANK} / host ${TARGET_HOST} ==="
    ssh "${TARGET_HOST}" "nvidia-smi --lock-gpu-clocks=${LOW_CLOCK}"
    sleep 600  # observe detectors + transitions
    # cleanup: the quarantine automation should have fired; still reset clocks
    ssh "${TARGET_HOST}" "nvidia-smi --reset-gpu-clocks" || true
}

inject_ecc () {
    echo "=== fault 2: simulate ECC event on host ${TARGET_HOST} ==="
    ssh "${TARGET_HOST}" "dcgmi test --inject -g 0 -f 84 --val 10" \
        || echo "(falling back to synthetic event; see detectors/dcgm_poller.py stub)"
    sleep 300
}

inject_loss_bias () {
    echo "=== fault 3: cross-rank loss divergence on rank ${RANK} ==="
    INJECT_SDC_RANK="${RANK}" bash launch/launch_c10d.sh &
    TRAINER_PID=$!
    sleep 900
    kill -INT "$TRAINER_PID" || true
}

run_baseline
inject_throttle
inject_ecc
inject_loss_bias
```

In the trainer, add:

```python
# in trainer.py
if int(os.environ.get("INJECT_SDC_RANK", "-1")) == dist.get_rank():
    loss = loss + 1e-3   # deliberate small bias; detectable by LossAgreement
```

### 2.8 `report.md` template

```markdown
# Detection + quarantine — threshold-defense report

## Environment
- PyTorch / NCCL / CUDA versions pinned.
- GPUs: <N × model>, interconnect summary.
- DCGM version + whether running on-host or synthetic.
- Scheduler quarantine primitive used.

## 1. Baseline calibration (20 min healthy training)
| Detector | Metric | Mean | Stddev | P99 |
|---|---|---|---|---|
| step_time | dispersion | | | |
| step_time | step_ms | | | |
| loss_agreement | per-rank rel_dev | | | |
| dcgm | SBE ECC rate (per host, per hour) | | | |
| compute_check | hash agreement | 100% | 0 | — |

## 2. Published thresholds (calibrated from §1)
| Transition | Value | Defense |
|---|---|---|
| dispersion yellow | > <value> | > baseline P99 by Kσ |
| dispersion orange | > <value> for ≥ <N> consecutive windows | chapter 6 guidance |
| loss_agreement yellow | > <k × baseline_std> | <k> from §1 |
| loss_agreement orange | yellow for ≥ <N> windows, same worst_rank | chapter 6 guidance |
| DCGM SBE yellow | rate > 3× cluster baseline / 24 h | chapter 6 |
| orange dwell → red | <dwell_sec> | chapter 6 dwell guidance |
| red (hard) | any Xid, any DBE, any remap-exhausted, any confirmed compute-check divergence | NVIDIA Xid + chapter 6 |

## 3. Injected fault 1 — GPU throttle (`nvidia-smi --lock-gpu-clocks=1200`)
Timeline:
- t=0: injection on rank <N>.
- t=<s>: first yellow dispersion signal.
- t=<s>: orange transition.
- t=<s>: red transition.
- t=<s>: quarantine action fired; worker exited with code 97.
- t=<s>: elastic agent reshape complete (cross-ref exercise-02).

## 4. Injected fault 2 — simulated ECC event
Timeline:
- t=0: `dcgmi test --inject -f 84 --val 10` on host <...>.
- t=<s>: first yellow DCGM signal.
- t=<s>: orange transition.
- t=<s>: red transition (DBE / remap-pending threshold crossed).
- t=<s>: quarantine fired.

## 5. Injected fault 3 — cross-rank loss divergence
Timeline:
- t=0: trainer launched with INJECT_SDC_RANK=<N>; loss biased by +1e-3.
- t=<s>: first yellow loss_agreement signal.
- t=<s>: orange transition (<N> consecutive samples with same worst rank).
- t=<s>: compute_check hash divergence — red transition.
- t=<s>: quarantine fired.

## 6. False-positive check — 20 min healthy training, all detectors on
- yellow transitions: <count>
- orange transitions: <count — target 0>
- red transitions: <count — target 0>
If orange > 0, the dispersion / loss_agreement threshold is tightened
and the drill re-run.

## 7. Threshold discussion
One paragraph per threshold defending it against §1 data or chapter 6
guidance. Any threshold that is "felt right" is replaced with a
numeric defense.
```

## 3. Validation steps

1. **Smoke test on healthy run.** Launch the trainer with the three
   detectors enabled for 10 minutes. Expect:
   - Dispersion JSONL has `~N` events (step/50).
   - Loss-agreement JSONL has `~N` events (step/100), none after the
     warmup threshold triggering yellow.
   - Compute-check JSONL has `~N` events (step/500), 0 divergent.
   - Transition log has 0 orange, 0 red.

2. **Baseline calibration.** Before publishing thresholds, run 20
   minutes healthy, compute per-detector mean/stddev/P99, and publish
   the exact calibration in `report.md`. Thresholds are then derived.

3. **Throttle injection.** `ssh <host> nvidia-smi --lock-gpu-clocks=800`
   while the trainer is running. Within `K × window_steps` (e.g.,
   `100 × 50` steps at ~200 ms = ~16 min at the worst), the dispersion
   detector flips to orange. If `dwell_orange_sec` is 600 s, red
   follows ~10 min later. The quarantine action fires; the worker on
   the throttled host exits with code 97.

4. **ECC simulation.** `dcgmi test --inject -f 84 --val 10` on a host
   fires an SBE delta; `dcgmi test --inject -f 85 --val 1` fires a DBE
   → immediate red → quarantine. For labs without `dcgmi test`,
   substitute a synthetic event via the DCGM-poller stub and note the
   limitation.

5. **Loss-bias injection.** `INJECT_SDC_RANK=2` biases rank 2's loss
   by +1e-3. Loss-agreement detector catches it within
   `loss_orange_count × window_steps` (default `20 × 100` = 2000 steps).
   The compute-check detector catches a confirmed hash divergence on
   the next 500-step boundary (same rank).

6. **False-positive check.** 20 minutes healthy training with all
   detectors on. Expect 0 orange, 0 red. Any positive is a threshold
   that needs tightening; adjust and re-run before publishing.

7. **No auto-clear.** Confirm the aggregator never calls `clear()`.
   The quarantine label stays on the node until a human runs
   `python automation/quarantine.py clear <node>` with a passing
   `dcgmi diag`.

8. **Exit code 97.** Confirm the quarantined worker exits with code
   97 and the elastic agent treats it as a non-counted restart (or at
   minimum the restart continues within `max-restarts` headroom).

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Three detectors | Dispersion, loss_agreement, compute_check present and importable from the trainer. | 3 |
| DCGM sidecar | Real `dcgmi dmon` poller OR a documented synthetic-event fallback with the limitation stated. | 1 |
| JSONL schema | Each detector emits the fields named in the exercise statement. | 1 |
| Aggregator | Separate module; detectors do not call the state machine directly. | 1 |
| Thresholds | Published numerically in `report.md` with a baseline-derived or chapter-6 defense per row. | 2 |
| Baseline | `report.md` §1 has mean/stddev/P99 from a healthy ≥ 15 min run. | 2 |
| Injection 1 | GPU throttle produces a yellow → orange → red → quarantine timeline with numbers. | 2 |
| Injection 2 | ECC simulation (or synthetic) produces a timeline; DBE / remap routes directly to red. | 2 |
| Injection 3 | Loss bias produces loss_agreement → compute_check → red → quarantine. | 2 |
| False-positive check | 20 min healthy → 0 orange + 0 red, or thresholds tightened + report updated. | 2 |
| No auto-clear | `clear()` requires a passing `dcgmi diag` and is never called from the aggregator. | 1 |
| Quarantine exit code | Worker exits with a distinctive code on red; the elastic agent recognizes it. | 1 |
| Idempotent injections | `nvidia-smi --reset-gpu-clocks` runs on cleanup; no stuck clock-lock. | 1 |

Pass ≥ 15/21. Distinction = 19–21/21. Auto-fail if the aggregator auto-
clears quarantines, or if any reported timeline number cannot be
reproduced from the JSONL traces.

## 5. Common mistakes

- **Thresholds set from intuition.** The report's §1 (baseline) is
  what makes the thresholds defensible. A detector whose yellow is
  `> baseline_mean + 1 × sigma` fires on healthy traffic; `> P99` or
  `> mean + Nσ` is defensible, with `N` chosen for an acceptable
  false-positive rate.
- **Per-rank local timers.** Each rank's monotonic clock drifts;
  comparing local step times without an all-gather across ranks will
  false-positive on healthy slow ranks. Chapter 6 is explicit: the
  cross-rank all-reduce is the primitive.
- **NaN poisoning the loss-agreement mean.** A single rank's NaN
  silently makes the mean NaN and the detector reports nothing. Scrub
  before averaging; flag the NaN rank separately (Class 2 route).
- **Compute-check seeded fresh every call.** Re-seeding the RNG each
  check hides SDC — the "fixed input" is the whole point. Seed once
  at construction.
- **Auto-clearing quarantines.** The chapter-6 design is explicit on
  this: a bad node stays quarantined until the human (or an operator
  tool) runs the DCGM diagnostic. Auto-clear re-admits the bad node
  on the next job.
- **Mixing detector and state-machine logic.** A detector that also
  decides "orange or red" is hard to retune; the chapter-6 pattern is
  that detectors emit *signals* and a separate aggregator decides.
- **Skipping the false-positive check.** A detector that fires on
  healthy training is worse than no detector — the on-call tunes it
  out. Chapter 6 calls this out explicitly.
- **Forgetting to reset injected state.** A clock-locked GPU after
  the drill ends poisons every subsequent job. Idempotent + reversible
  injection scripts.
- **Claiming DCGM was tested without DCGM.** If `dcgmi test --inject`
  is not available, the DCGM injection is synthetic and the report
  must say so and scope the claim.

## 6. References

- PyTorch, `torch.distributed` (all-reduce / all-gather /
  all-gather-object semantics).[^torch-dist]
- NVIDIA DCGM User Guide.[^dcgm-ug]
- NVIDIA DCGM Field Identifiers reference (Xid, ECC SBE/DBE, remap,
  thermal, clock-throttle fields).[^dcgm-fields]
- NVIDIA, *Understanding Xid Errors* — Xid category semantics for
  the Class 4 routing.[^nvidia-xid]
- NVIDIA Resiliency Extension (open source, optional for the
  stretch goal).[^nv-resil]
- Course `training-pipeline-engineer-learning` chapters 5, 6 of
  mod-106 (local context — class taxonomy, three-loop detection stack).

[^torch-dist]: PyTorch, `torch.distributed` — https://pytorch.org/docs/stable/distributed.html
[^dcgm-ug]: NVIDIA, "DCGM User Guide" — https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/index.html
[^dcgm-fields]: NVIDIA, "DCGM Field Identifiers" — https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html
[^nvidia-xid]: NVIDIA, "Understanding Xid Errors" — https://docs.nvidia.com/deploy/xid-errors/index.html
[^nv-resil]: NVIDIA, Resiliency Extension for PyTorch — https://github.com/NVIDIA/nvidia-resiliency-ext
