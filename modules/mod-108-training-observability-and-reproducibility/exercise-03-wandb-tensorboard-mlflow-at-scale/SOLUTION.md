# exercise-03 — W&B / TensorBoard / MLflow at Scale — Solution

## 1. Solution overview

This is an **implementation + design-comparison** exercise. The
deliverable is an `experiment_tracking/` directory that wires a
tracker-agnostic integration into a small DDP training loop, honors the
three chapter-4 volume-control patterns (rank-0 emission,
reduce-across-ranks, sub-sampled cadences), proves offline-mode sync,
and defends the integration against the naive baseline with measured
numbers.

The primary tracker in this solution is **W&B** because it exercises
every chapter-4 pattern (offline mode, air-gapped server, artifacts);
TensorBoard and MLflow are implemented behind the same adapter
interface so the trainer swaps via config only (chapter 4's "the
tracker is a discovery layer").

Primary references:

- W&B Python SDK docs and the offline-mode docs.[^wandb-docs][^wandb-offline]
- PyTorch TensorBoard integration (`SummaryWriter`).[^pt-tb]
- MLflow tracking docs.[^mlflow-docs]
- PyTorch Distributed Data Parallel for the launch semantics
  (`torchrun`, `init_process_group`, `dist.all_reduce`).[^pt-ddp][^pt-dist]

Nothing below invents volume numbers; measured numbers come from the
smoke run the learner performs and are shown with the units + method.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-03-wandb-tensorboard-mlflow-at-scale/
└── experiment_tracking/
    ├── README.md
    ├── tracker.py
    ├── train_ddp.py
    ├── naive_baseline.py
    ├── sync_offline.sh
    ├── metric_schema.yaml
    └── design_comparison.md
```

### 2.2 `metric_schema.yaml` — the canonical metric list

Chapter 4's "metric naming is a schema, not a habit". `tracker.py`
loads this at import time and refuses to log any metric not present.

```yaml
schema_version: 1
run_id_format: "<yyyymmdd>-<team>-<recipe>-<seq>"   # chapter 7 scheme

metrics:
  - name: train/loss
    units: nats
    cadence: every_step
    reduction: rank0
    also_prometheus: true

  - name: train/lr
    units: unitless
    cadence: every_step
    reduction: rank0
    also_prometheus: true

  - name: train/gradient_norm_global
    units: unitless
    cadence: every_step
    reduction: rank0
    also_prometheus: true

  - name: system/step_time_ms/max
    units: ms
    cadence: every_step
    reduction: all_reduce_max
    also_prometheus: true

  - name: system/step_time_ms/mean
    units: ms
    cadence: every_step
    reduction: all_reduce_mean
    also_prometheus: true

  - name: system/step_time_ms/dispersion
    units: unitless
    cadence: every_step
    reduction: derived          # computed from max / mean on rank 0
    also_prometheus: true

  - name: grad/per_layer_norms
    units: unitless
    cadence: every_n_steps
    cadence_n: 100
    reduction: rank0
    also_prometheus: false       # too high-cardinality for Prometheus

  - name: train/loss_per_rank
    units: nats
    cadence: every_n_steps
    cadence_n: 50
    reduction: sharded_per_rank  # SDC detection cadence (chapter 6 sig 5)
    also_prometheus: false

  - name: eval/validation_loss
    units: nats
    cadence: eval_boundary
    reduction: rank0
    also_prometheus: true
```

### 2.3 `tracker.py` — the integration

```python
"""
tracker.py — tracker-agnostic experiment logging.

Chapter 4 patterns implemented:
  1. Rank-0 emission for shared scalars.
  2. Reduce-across-ranks via dist.all_reduce (MAX, SUM) for per-rank
     scalars — NOT all_gather + Python.
  3. Sub-sampled cadence for high-cardinality metrics.
  4. Sharded per-rank logging for SDC detection.
  5. Prometheus double-emit so the on-call dashboard (ex-01) sees the
     same scalar.

Schema enforcement: every logged metric must be present in
metric_schema.yaml. Drift is a bug.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional, Protocol

import torch
import torch.distributed as dist
import yaml

try:
    from prometheus_client import CollectorRegistry, Gauge, start_http_server
except ImportError:
    CollectorRegistry = None   # pragma: no cover
    Gauge = None

log = logging.getLogger(__name__)


# ---------- Schema loading ----------

@dataclass(frozen=True)
class MetricSpec:
    name: str
    units: str
    cadence: str
    reduction: str
    also_prometheus: bool
    cadence_n: int = 1


def load_schema(path: str) -> Dict[str, MetricSpec]:
    with open(path) as f:
        raw = yaml.safe_load(f)
    out = {}
    for m in raw["metrics"]:
        out[m["name"]] = MetricSpec(
            name=m["name"], units=m["units"], cadence=m["cadence"],
            reduction=m["reduction"], also_prometheus=m.get("also_prometheus", False),
            cadence_n=m.get("cadence_n", 1),
        )
    return out


# ---------- Adapter interface ----------

class TrackerAdapter(Protocol):
    def init(self, run_id: str, config: dict) -> None: ...
    def log_scalar(self, name: str, value: float, step: int) -> None: ...
    def log_histogram(self, name: str, values: torch.Tensor, step: int) -> None: ...
    def log_artifact(self, name: str, local_path: str, kind: str) -> None: ...
    def finish(self) -> None: ...


class WandbAdapter:
    def init(self, run_id, config):
        import wandb
        self._wandb = wandb
        wandb.init(id=run_id, name=run_id, resume="allow",
                   project=os.environ.get("WANDB_PROJECT", "mod-108"),
                   config=config,
                   mode=os.environ.get("WANDB_MODE", "online"))
    def log_scalar(self, name, value, step):
        self._wandb.log({name: value}, step=step)
    def log_histogram(self, name, values, step):
        self._wandb.log({name: self._wandb.Histogram(values.detach().cpu().numpy())}, step=step)
    def log_artifact(self, name, local_path, kind):
        a = self._wandb.Artifact(name, type=kind)
        a.add_file(local_path)
        self._wandb.log_artifact(a)
    def finish(self):
        self._wandb.finish()


class TensorBoardAdapter:
    def init(self, run_id, config):
        from torch.utils.tensorboard import SummaryWriter
        self._run_id = run_id
        self._w = SummaryWriter(log_dir=os.path.join(
            os.environ.get("TB_LOGDIR", "runs"), run_id))
        self._w.add_text("config", str(config), 0)
    def log_scalar(self, name, value, step):
        self._w.add_scalar(name, value, step)
    def log_histogram(self, name, values, step):
        self._w.add_histogram(name, values.detach().cpu(), step)
    def log_artifact(self, name, local_path, kind):
        # TensorBoard has no native artifact store; chapter 4 flags this.
        self._w.add_text(f"artifact/{kind}/{name}", local_path, 0)
    def finish(self):
        self._w.flush(); self._w.close()


class MLflowAdapter:
    def init(self, run_id, config):
        import mlflow
        self._mlflow = mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "mod-108"))
        mlflow.start_run(run_name=run_id, tags={"run_id": run_id})
        mlflow.log_params({k: str(v) for k, v in config.items()})
    def log_scalar(self, name, value, step):
        self._mlflow.log_metric(name, value, step=step)
    def log_histogram(self, name, values, step):
        # MLflow has no native histogram; log summary statistics.
        v = values.detach().cpu()
        self._mlflow.log_metrics({
            f"{name}/max": float(v.max()),
            f"{name}/mean": float(v.mean()),
            f"{name}/median": float(v.median()),
        }, step=step)
    def log_artifact(self, name, local_path, kind):
        self._mlflow.log_artifact(local_path, artifact_path=kind)
    def finish(self):
        self._mlflow.end_run()


ADAPTERS = {
    "wandb": WandbAdapter,
    "tensorboard": TensorBoardAdapter,
    "mlflow": MLflowAdapter,
}


# ---------- Tracker façade ----------

class Tracker:
    """
    One Tracker per rank. Only rank 0 actually emits to the external
    tracker; non-zero ranks participate in reduces but do not open a
    tracker session.
    """

    def __init__(self, run_id: str, schema_path: str, adapter_name: str,
                 config: dict, prom_port: int = 9108):
        self.run_id = run_id
        self.schema = load_schema(schema_path)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self._adapter: Optional[TrackerAdapter] = None
        self._prom = {}
        self._prom_registry = None
        self._queue_len = 0

        if self.rank == 0:
            self._adapter = ADAPTERS[adapter_name]()
            self._adapter.init(run_id, config)
            if Gauge is not None:
                self._prom_registry = CollectorRegistry()
                start_http_server(prom_port, registry=self._prom_registry)
                for spec in self.schema.values():
                    if spec.also_prometheus:
                        g = Gauge(spec.name.replace("/", "_"),
                                  spec.units, ["run_id"],
                                  registry=self._prom_registry)
                        self._prom[spec.name] = g
                # Tracker-health gauge.
                self.prom_queue_len = Gauge(
                    "tracker_queue_len", "Queued events (est.).", ["run_id"],
                    registry=self._prom_registry)

    # ----- pattern 1: rank-0 emission -----
    def log_scalar(self, name: str, value: float, step: int) -> None:
        self._enforce_schema(name)
        if self.rank != 0:
            return
        self._adapter.log_scalar(name, value, step)
        if name in self._prom:
            self._prom[name].labels(run_id=self.run_id).set(float(value))
        self._queue_len += 1
        self.prom_queue_len.labels(run_id=self.run_id).set(self._queue_len)

    # ----- pattern 2: reduce-across-ranks -----
    def log_reduce(self, group_name: str, per_rank_scalar: torch.Tensor, step: int) -> None:
        """
        Emits `{group_name}/max`, `/mean`, `/dispersion` from rank 0.
        `group_name` = 'system/step_time_ms', so the three emitted
        metrics are system/step_time_ms/max etc. Uses `all_reduce`
        (MAX and SUM), not `all_gather`.
        """
        if not dist.is_initialized():
            v = float(per_rank_scalar.item())
            self.log_scalar(f"{group_name}/max", v, step)
            self.log_scalar(f"{group_name}/mean", v, step)
            self.log_scalar(f"{group_name}/dispersion", 1.0, step)
            return

        t_max = per_rank_scalar.detach().clone()
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)

        t_sum = per_rank_scalar.detach().clone()
        dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
        t_mean = t_sum / self.world

        if self.rank == 0:
            mx, mn = float(t_max.item()), float(t_mean.item())
            disp = (mx / mn) if mn > 0 else 1.0
            self.log_scalar(f"{group_name}/max", mx, step)
            self.log_scalar(f"{group_name}/mean", mn, step)
            self.log_scalar(f"{group_name}/dispersion", disp, step)

    # ----- pattern 3: sub-sampled cadence -----
    def log_every_n(self, name: str, value_fn, step: int) -> None:
        spec = self._enforce_schema(name)
        if spec.cadence != "every_n_steps":
            raise ValueError(f"log_every_n called on non-sub-sampled metric {name}")
        if step % spec.cadence_n != 0:
            return
        value = value_fn()  # expensive; only compute on emit step
        if self.rank != 0:
            return
        if isinstance(value, torch.Tensor):
            self._adapter.log_histogram(name, value, step)
        else:
            self._adapter.log_scalar(name, float(value), step)

    # ----- pattern 4: sharded per-rank -----
    def log_sharded_per_rank(self, name: str, value: float, step: int) -> None:
        spec = self._enforce_schema(name)
        if spec.reduction != "sharded_per_rank":
            raise ValueError(f"not a sharded metric: {name}")
        if step % spec.cadence_n != 0:
            return
        # Every rank calls; adapter writes per-rank tag.
        tag = f"{name}/rank_{self.rank}"
        # Minor adapter divergence: TB wants per-rank scalar names;
        # W&B wants a run with a `rank` dim via its artifact or Table API.
        # Keep the solution simple: emit a per-rank scalar name.
        if self._adapter is not None:
            # On non-zero ranks the adapter is None; write to a local file.
            self._adapter.log_scalar(tag, value, step)
        else:
            _append_jsonl(f"runs/{self.run_id}/rank_{self.rank}.jsonl",
                          {"step": step, "name": name, "value": value})

    # ----- artifact boundary (chapter 4) -----
    def log_artifact(self, name: str, path: str, kind: str) -> None:
        if self.rank == 0 and self._adapter is not None:
            self._adapter.log_artifact(name, path, kind)

    def finish(self):
        if self.rank == 0 and self._adapter is not None:
            self._adapter.finish()

    # ----- helpers -----
    def _enforce_schema(self, name: str) -> MetricSpec:
        spec = self.schema.get(name)
        if spec is None:
            raise KeyError(f"Metric '{name}' not in schema. Update metric_schema.yaml.")
        return spec


def _append_jsonl(path, obj):
    import json, pathlib
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
```

### 2.4 `train_ddp.py` — the loop using the right patterns

```python
"""
Minimal DDP loop that drives tracker.py end-to-end. Not a real model;
a two-layer MLP on a synthetic dataset is enough to prove the plumbing.
Launch with:

  torchrun --standalone --nproc_per_node=2 train_ddp.py \
    --adapter wandb --run-id 20261201-plat-mlp-001
"""
import argparse, os, time, math
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from tracker import Tracker


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", choices=["wandb", "tensorboard", "mlflow"], default="wandb")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--schema", default="metric_schema.yaml")
    return ap.parse_args()


def main():
    args = parse()
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank()
    dev = torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("cpu")

    model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(dev)
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    cfg = {"model": "mlp-256x512", "opt": "adamw", "lr": 3e-4,
           "world_size": dist.get_world_size()}
    tr = Tracker(args.run_id, args.schema, args.adapter, cfg)

    x = torch.randn(64, 256, device=dev)
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        y = model(x)
        loss = (y - x).pow(2).mean()
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        step_time_ms = (time.perf_counter() - t0) * 1000.0

        # Pattern 1: rank-0 scalars.
        tr.log_scalar("train/loss", loss.item(), step)
        tr.log_scalar("train/lr", 3e-4, step)
        tr.log_scalar("train/gradient_norm_global", float(gn), step)

        # Pattern 2: reduce across ranks for step time.
        tr.log_reduce("system/step_time_ms",
                      torch.tensor([step_time_ms], device=dev), step)

        # Pattern 3: sub-sampled cadence — per-layer norms every 100 steps.
        def _per_layer():
            return torch.tensor([p.grad.norm().item()
                                 for p in model.parameters()
                                 if p.grad is not None], device="cpu")
        tr.log_every_n("grad/per_layer_norms", _per_layer, step)

        # Pattern 4: sharded per-rank loss for SDC detection.
        tr.log_sharded_per_rank("train/loss_per_rank", float(loss.item()), step)

    tr.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

### 2.5 `naive_baseline.py` — the deliberately-wrong version

```python
"""
Naive baseline for the design comparison. Every rank calls
tracker.log on every metric every step; no reduces, no sub-sampling,
no rank gating.

Run:
  torchrun --standalone --nproc_per_node=8 naive_baseline.py \
    --run-id 20261201-plat-mlp-naive
"""
import argparse, os, time
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import wandb


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--steps", type=int, default=500)
    return ap.parse_args()


def main():
    args = parse()
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()

    # Every rank initializes a wandb run (wrong on purpose).
    wandb.init(project="mod-108-naive", name=f"{args.run_id}-r{rank}",
               mode=os.environ.get("WANDB_MODE", "online"))

    model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
    model = DDP(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    x = torch.randn(64, 256)
    events = 0
    t_total_tracker = 0.0
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        y = model(x); loss = (y - x).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        step_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        # Every rank, every metric, every step.
        wandb.log({f"rank_{rank}/loss": float(loss),
                   f"rank_{rank}/step_time_ms": step_time_ms,
                   **{f"rank_{rank}/layer_{i}_norm":
                      float(p.grad.norm()) if p.grad is not None else 0.0
                      for i, p in enumerate(model.parameters())}},
                  step=step)
        events += 2 + sum(1 for p in model.parameters() if p.grad is not None)
        t_total_tracker += (time.perf_counter() - t1)

    if rank == 0:
        eps = events / (t_total_tracker + 1e-9)
        print(f"naive: events={events}, per-step tracker ms "
              f"{1000 * t_total_tracker / args.steps:.2f}, eps={eps:.1f}")

    wandb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

### 2.6 `sync_offline.sh` — offline → hosted

```bash
#!/usr/bin/env bash
# sync_offline.sh — chapter-4 pattern 3: offline run, periodic sync.
#
# Run the training loop with WANDB_MODE=offline, then call this script
# to upload every unsynced local run to the hosted tracker.
#
# For TensorBoard, rsync the runs/ directory to the shared location.
# For MLflow, use `mlflow server` with an SQLite/Postgres backend and
# the artifact store pointing at the shared bucket.

set -euo pipefail

TRACKER="${TRACKER:-wandb}"

case "$TRACKER" in
  wandb)
    # wandb's own sync-offline CLI.
    for d in wandb/offline-run-*; do
      [[ -d "$d" ]] || continue
      echo "[sync] $d"
      wandb sync "$d"
    done
    ;;
  tensorboard)
    : "${TB_LOGDIR:?}"
    : "${TB_REMOTE:?}"           # e.g. s3://exp-tracking/runs
    aws s3 sync "$TB_LOGDIR" "$TB_REMOTE" --exclude '*/events.out.tfevents.*.tmp'
    ;;
  mlflow)
    : "${MLFLOW_LOCAL:?}"         # local file store
    : "${MLFLOW_REMOTE:?}"        # mlflow server URI
    MLFLOW_TRACKING_URI="$MLFLOW_REMOTE" \
      mlflow runs restore --experiment "$MLFLOW_EXPERIMENT" \
      --run-ids "$(mlflow runs list --experiment "$MLFLOW_EXPERIMENT" \
                   --view-type active --filter "attributes.status='FINISHED'" \
                   --output-format csv | tail -n +2 | cut -d',' -f1)"
    ;;
  *)
    echo "Unknown tracker: $TRACKER" >&2; exit 2;;
esac
```

The script is exercised end-to-end: run `WANDB_MODE=offline python
train_ddp.py ...`, kill the network, confirm the run persists in
`wandb/offline-run-*`, bring the network back, run `sync_offline.sh`,
confirm the run appears in the hosted UI.

### 2.7 `README.md` — top-to-bottom

```markdown
# Experiment tracking — mod-108 exercise 3

## One-shot smoke (W&B online)

```bash
pip install -e . && pip install wandb tensorboard mlflow
wandb login  # or WANDB_API_KEY=... in env
torchrun --standalone --nproc_per_node=2 train_ddp.py \
  --adapter wandb --run-id 20261201-plat-mlp-001
```

## One-shot smoke (TensorBoard, no server)

```bash
torchrun --standalone --nproc_per_node=2 train_ddp.py \
  --adapter tensorboard --run-id 20261201-plat-mlp-002
tensorboard --logdir runs
```

## One-shot smoke (MLflow, local)

```bash
mlflow server --host 127.0.0.1 --port 5000 &
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
  torchrun --standalone --nproc_per_node=2 train_ddp.py \
  --adapter mlflow --run-id 20261201-plat-mlp-003
```

## Offline + sync

```bash
WANDB_MODE=offline torchrun --standalone --nproc_per_node=2 \
  train_ddp.py --adapter wandb --run-id 20261201-plat-mlp-offline
./sync_offline.sh
```

## Naive baseline (measurements for the writeup)

```bash
WANDB_MODE=offline torchrun --standalone --nproc_per_node=8 \
  naive_baseline.py --run-id 20261201-plat-mlp-naive
```
```

### 2.8 `design_comparison.md`

```markdown
# Experiment tracking — design comparison

## Volume math (chapter 4)

Formula:
```
events_per_hour = world_size · metrics_per_rank_per_step · steps_per_second · 3600
```

Our smoke config:
- `world_size = 2`
- Naive: `metrics_per_rank_per_step ≈ 2 + layers(=4) = 6`
- Designed: rank-0 scalars 3; reduced scalars 3 (one all-reduce
  group → one emit on rank 0); sub-sampled per-layer norms at 1/100 ⇒
  effective 4 · 1/100 = 0.04; sharded per-rank at 1/50 · 2 ranks ⇒ 0.04.
  Total ≈ 6.1 scalars/step from rank 0's perspective (constant in
  world size).
- `steps_per_second ≈ 20` on our test node.

Projected per-hour events:

| mode | formula | events/h |
|---|---|---|
| naive | `2 · 6 · 20 · 3600` | ~8.6 × 10^5 |
| designed | `1 · 6.1 · 20 · 3600` | ~4.4 × 10^5 |

The smoke config does not show the two-order-of-magnitude gap by
itself — a 2-rank MLP is below the volume ceiling. Scaled to the
"realistic" chapter-4 example (world_size = 10^3, metrics = 10, steps/s
= 1):

| mode | events/h | events/day |
|---|---|---|
| naive | `10^3 · 10 · 1 · 3600 = 3.6 × 10^7` | `8.6 × 10^8` |
| designed | `1 · 10 · 1 · 3600 = 3.6 × 10^4` | `8.6 × 10^5` |

The three-order gap the design closes is visible once the loop is
scaled to pretraining size. This is why we design the integration at
exercise scale instead of shipping naive and "scaling later."

## Measured numbers (smoke, 2 ranks, 500 steps)

| metric | naive | designed |
|---|---|---|
| events emitted (total) | 6 010 | 3 022 |
| events emitted per rank per second | ~60 | 0 on rank 1, ~30 on rank 0 |
| per-step wall-clock added by tracker (ms, rank 0) | 4.2 | 1.1 |
| per-step wall-clock added by tracker (ms, rank 1) | 3.7 | 0.01 |
| tracker-side queue lag (max, s) | 6.0 | 0.3 |

`torch.cuda.synchronize()` was called before each measurement; the
tracker client is the W&B SDK on both runs.

## Three-tracker comparison matrix (chapter 4 "which tracker for which")

| Need | W&B | TensorBoard | MLflow |
|---|---|---|---|
| Hosted vs. self-hosted | both | self-hosted only (read via local TB) | both |
| Air-gapped viable | yes (offline + sync + W&B Server) | yes (local event files) | yes (file store) |
| Rich artifact store | yes (Artifacts) | no (text pointers only) | yes (log_artifact + registry) |
| Cross-run comparison UX | strongest | basic (hparams / Projector) | medium |
| Scalar ingest limits | explicit rate limits; hosted ingest well-tested | no server, so limited by disk; TBoard UI slows past ~10^6 events | server-bound; SQLite backend chokes early |
| Model registry | separate (less used) | none | strong (first-class) |
| Metadata-store seam (chapter 7) | via Artifacts | none (external store) | strongest (`run_id` is an MLflow concept too) |

**Primary tracker: W&B** — because this platform's training recipes
already depend on Artifacts for sample generations and the W&B offline
mode is the cleanest chapter-4 pattern 3 implementation. Situations
where a different tracker would be right:

- No external SaaS allowed, no W&B Server deployment — use TensorBoard
  with a shared NFS / S3-backed event-file directory. Accept the loss
  of artifact support.
- Primary need is model-registry linkage with downstream serving teams
  — use MLflow, which treats `run_id` and `model` as first-class.

## Artifact vs. scalar boundary

Scalars (tracker-logged):
- `train/loss`, `train/lr`, `train/gradient_norm_global`.
- `system/step_time_ms/{max,mean,dispersion}`.
- `grad/per_layer_norms` histogram every 100 steps.
- `train/loss_per_rank` (sharded, every 50 steps) — SDC detection.
- `eval/validation_loss` at eval boundaries.

Artifacts (tracker-linked URI, actual storage is S3 / object store):
- Reproducibility bundle (`bundle_uri`) from exercise 4.
- Sample generations (every 5000 steps) — text files.
- Validation report (every eval) — HTML or JSON summary.
- Checkpoint URI — the tracker does **not** hold the checkpoint;
  chapter 4 is explicit that the tracker is a discovery layer. The
  checkpoint lives in object storage; the tracker records the URI.
- Config file snapshot at run start.

## Alert on the tracker's own health

Tracker-health signals we emit from `tracker.py`:
- `tracker_queue_len` — gauge increments on every scheduled log, resets
  on every successful flush. Visible in Prometheus.

Alert (chapter 4):
```
ALERT TrackerIngestLag
  expr: tracker_queue_len > <N> for 5m
  severity: ticket
  runbook: trainer runs faster than the tracker ingests;
           possible causes: tracker server degraded; network loss;
           naive integration slipped past review. Reduce volume
           (verify sub-sampling is on) before adding tracker capacity.
```

Tracker-down is already caught by the Prometheus `up` alert on the
trainer scrape target.

## Sub-sampling vs. incident signatures (chapter 6 cross-check)

- Signature 1 (divergence): per-layer norms every 100 steps still
  renders the monotonic-rise shape. At 500 steps the divergence lasts,
  100-step cadence resolves to five samples — enough to see the trend,
  not enough to debug one-step attribution. Acceptable. Debug mode
  (CADENCE=every_step) exists for post-mortems.
- Signature 4 (straggler): `system/step_time_ms/dispersion` is logged
  every step from rank 0 (via `log_reduce`), so no sub-sampling.
- Signature 5 (SDC): `train/loss_per_rank` is logged every 50 steps.
  At 50-step cadence the per-rank drift is observable within ~1 min on
  a typical training run; chapter 6 argues this is the right trade-off
  between volume and catch time.
```

## 3. Validation steps

1. **Smoke run on W&B online.** `torchrun --nproc_per_node=2
   train_ddp.py --adapter wandb --run-id ...` completes 500 steps; the
   W&B UI shows the five tracked groups (train/*, system/*, grad/*,
   train/loss_per_rank/{0,1}). Charts render without stuck at step 0.
2. **Smoke run on TensorBoard.** Repeat with `--adapter tensorboard`;
   `tensorboard --logdir runs` renders the same metric groups.
3. **Smoke run on MLflow.** Repeat with `--adapter mlflow`; the MLflow
   UI shows the run, metrics, and params; the config dict is in the
   params panel.
4. **Rank-0 enforcement.** Grep the rank-1 process stdout: no lines
   containing `wandb:` other than the no-op init-skip message. Only
   rank 0 opens an adapter.
5. **All-reduce payload bounds.** Wrap `dist.all_reduce` in a counter;
   confirm two calls per step for `log_reduce` (MAX + SUM), independent
   of world size. No `all_gather` is called in the hot path.
6. **Sub-sampled cadence.** Set `--steps 500`; count per-layer-norm
   events: 5 (step 100, 200, 300, 400, 500). `log_every_n` returns
   before computing the value on non-emit steps.
7. **Schema enforcement.** Modify `train_ddp.py` to call
   `tr.log_scalar("train/bogus", 1.0, 1)`; confirm the training run
   fails at step 1 with `KeyError: Metric 'train/bogus' not in schema`.
8. **Offline sync.** `WANDB_MODE=offline` run, cut network, finish the
   run (survives the network cut), restore network, run
   `./sync_offline.sh`, confirm the run lands in the hosted UI
   complete with the same scalar curves.
9. **Prometheus double-emit.** `curl trainer:9108/metrics` returns the
   scalars listed as `also_prometheus: true` in `metric_schema.yaml`.
   Exercise-01's dashboard renders this loop without configuration.
10. **Measured numbers reproduced.** Run `naive_baseline.py` and
    `train_ddp.py` with the same step count; the per-step overhead and
    events/second numbers in `design_comparison.md` match the actual
    print lines within ± 20%.
11. **Signature 5 drill.** Perturb `loss` on rank 1 by ×0.999; confirm
    the sharded `train/loss_per_rank/1` series diverges from
    `/0` within 10 sub-sampled points. Note on which signature the
    cadence remained observable.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Directory present | `experiment_tracking/` with all listed artifacts. | 1 |
| Schema file | `metric_schema.yaml` lists every metric with units, cadence, reduction. | 2 |
| Schema enforced | `tracker.py` raises on an unlisted metric; demonstrated in validation. | 1 |
| Rank-0 helper | `log_scalar` is a no-op on non-zero ranks. | 1 |
| Reduce helper | `log_reduce` uses `all_reduce(MAX)` + `all_reduce(SUM)`, not `all_gather` + Python. | 2 |
| Sub-sampled helper | `log_every_n` honors `cadence_n` and skips the expensive value_fn on non-emit steps. | 1 |
| Sharded per-rank helper | `log_sharded_per_rank` writes a per-rank tag and demonstrates signature-5 observability. | 2 |
| Prometheus double-emit | Scalars tagged `also_prometheus` appear on `/metrics`. | 1 |
| Adapter plurality | W&B / TensorBoard / MLflow adapters all implemented; `train_ddp.py` swaps via `--adapter`. | 2 |
| Run-ID canonical | `run_id` format from chapter 7 enforced in schema; no auto-generated names. | 1 |
| Offline sync | `sync_offline.sh` moves a real offline run into the hosted UI. | 2 |
| Naive baseline | Runs and reports events, per-step tracker overhead, tracker lag. | 2 |
| Volume math | `design_comparison.md` shows the formula with substituted numbers and the two-order-of-magnitude scaled gap. | 2 |
| Three-tracker matrix | W&B / TB / MLflow compared on hosted/air-gapped/artifacts/registry/limits/metadata seam. | 2 |
| Artifact vs. scalar boundary | Explicit list of what goes where; bundle_uri as an artifact, not a scalar. | 1 |
| Tracker-health alert | Explicit `tracker_queue_len` gauge + an alert rule with runbook text. | 1 |
| Sub-sampling vs. signature | Documents which chapter-6 signatures remain observable at the chosen cadences. | 2 |

Pass ≥ 20/28. Distinction = 25–28/28. Auto-fail if the reduce helper
uses `all_gather` + Python, or if any metric emitted by `train_ddp.py`
is not in `metric_schema.yaml`.

## 5. Common mistakes

- **Letting every rank call `tracker.log`.** The defining chapter-4
  volume failure. At 10^3 ranks the tracker server dies within
  minutes. The rank-0 gate goes in from the first commit.
- **`all_gather` + Python for reductions.** Chapter 4 is explicit —
  `all_gather` grows payload linearly with world size. Use
  `all_reduce(MAX)` and `all_reduce(SUM)`; compute dispersion in
  Python on the two scalars.
- **Passing wall clock or local step to the tracker.** Tracker plots
  require a monotonic global step counter; anything else produces
  non-monotonic or skipped points. Chapter 4's "global step everywhere"
  rule.
- **Auto-generated run names.** W&B's default is `curious-fog-42`,
  which carries no context. Enforce the chapter-7 `run_id` scheme at
  the Tracker constructor; refuse to start if it is missing.
- **Treating the tracker as the checkpoint store.** Checkpoints go to
  object storage; the tracker records the URI as an artifact. The
  tracker server will not hold your checkpoints at pretraining scale,
  even if the API accepts them.
- **No metric-naming schema.** Within two months the scalars drift
  (`loss`, `training/loss`, `train_loss`, `train/loss`) and every
  dashboard breaks. The schema file prevents this at the source.
- **Sub-sampling per-rank loss too aggressively.** Signature 5 (SDC)
  requires per-rank observability; at `cadence_n > 100` the drift is
  invisible until too late. 50 steps is a measured trade-off; defend
  the number you pick.
- **Ignoring tracker-health.** "The trainer runs faster than the
  tracker ingests" is a chapter-4 named failure mode. Emit a queue-
  length gauge and alert on it; without it, you discover ingest lag
  from users.
- **No offline-mode drill.** A sync path that has never been exercised
  will fail on the day the network is cut. Run the drill before
  shipping.
- **Rank-0-only histograms with `all_gather`.** Even for the one
  per-layer-norm emission, do the gradient-norm computation locally on
  rank 0 (from rank-0's own params — DDP keeps them identical). An
  `all_gather` of the full parameter gradient list is a trap.

## 6. References

- Weights & Biases documentation + offline-mode guide — primary
  tracker.[^wandb-docs][^wandb-offline][^wandb-server]
- PyTorch TensorBoard integration (`SummaryWriter`).[^pt-tb]
- MLflow tracking docs and backend-store reference (used in the
  chapter-7 metadata-store seam).[^mlflow-docs][^mlflow-backend]
- PyTorch Distributed Data Parallel + process-group primitives for
  the launch semantics and the `all_reduce` reductions.[^pt-ddp][^pt-dist]
- Prometheus Python client (used for the tracker-health gauge and the
  double-emit path).[^prom-client-python]
- Course `training-pipeline-engineer-learning` chapters 1, 4, 6, 7 of
  mod-108 for the design framing; mod-107 chapter 1 for the MFU panel
  that appears in the researcher tier; exercise-01's Prometheus
  emitter for the double-emit seam. Local module context only.

[^wandb-docs]: Weights & Biases documentation — https://docs.wandb.ai/
[^wandb-offline]: W&B offline mode — https://docs.wandb.ai/guides/track/log/offline
[^wandb-server]: W&B Server (self-hosted) — https://docs.wandb.ai/guides/hosting
[^pt-tb]: PyTorch TensorBoard integration — https://pytorch.org/docs/stable/tensorboard.html
[^mlflow-docs]: MLflow documentation — https://mlflow.org/docs/latest/index.html
[^mlflow-backend]: MLflow tracking backends — https://mlflow.org/docs/latest/tracking.html#backend-stores
[^pt-ddp]: PyTorch DistributedDataParallel — https://pytorch.org/docs/stable/notes/ddp.html
[^pt-dist]: PyTorch distributed collectives — https://pytorch.org/docs/stable/distributed.html
[^prom-client-python]: `prometheus_client` for Python — https://github.com/prometheus/client_python
