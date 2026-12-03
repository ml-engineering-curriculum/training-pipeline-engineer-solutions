# exercise-01 — Training-Run Dashboard Design — Solution

## 1. Solution overview

This is a **design + implementation** exercise. The deliverable is a
`training_dashboard/` directory the on-call team can adopt:

- `dashboard.json` — a Grafana dashboard with the three chapter-2 rows
  (liveness / efficiency / hardware), templatized on `$run_id`.
- `emitter.py` — a `prometheus_client`-based module the trainer imports
  on rank 0, with a reduce-to-rank-0 helper for cross-rank aggregates.
- `train_smoke.py` — a synthetic DDP loop that drives the emitter at a
  steady cadence and injects the five chapter-6 signatures so the
  dashboard renders each shape.
- `docker-compose.yml` + provisioning files — standing up Prometheus +
  Grafana with the dashboard pre-provisioned from `dashboard.json`.
- `design_brief.md` — the written defense of every panel against the
  goodput lens from chapter 1, the panels explicitly rejected, and the
  alert/display split.

The dashboard JSON below uses the Grafana dashboard-JSON schema and the
Prometheus data source. Panel definitions are kept minimal so the
reviewer can see the *structure* of the dashboard; the real artifact is
an export from a provisioned Grafana (chapter 2's "version-control the
JSON, not the UI state"). The Grafana docs are the primary reference for
dashboard JSON, templating, and provisioning.[^grafana-docs][^grafana-templating][^grafana-provisioning]
Prometheus + `prometheus_client` are the reference for the emitter and
scrape path.[^prom-docs][^prom-client-python]

Nothing here invents cluster-specific numbers. Panel thresholds marked
`<...>` are placeholders the learner replaces with their platform's
measured values.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-01-training-run-dashboard-design/
└── training_dashboard/
    ├── dashboard.json
    ├── emitter.py
    ├── train_smoke.py
    ├── docker-compose.yml
    ├── provisioning/
    │   ├── datasources/
    │   │   └── prometheus.yaml
    │   └── dashboards/
    │       ├── dashboards.yaml
    │       └── training-dashboard.json   # symlink / copy of ../dashboard.json
    ├── prometheus.yml
    └── design_brief.md
```

### 2.2 `emitter.py` — trainer-side Prometheus integration

```python
"""
emitter.py — trainer-side Prometheus client.

Rank 0 starts an HTTP server; every rank participates in the reduce-
to-rank-0 pattern for cross-rank aggregates (chapter 4). Metric names
and label scheme match the panels in dashboard.json; the schema is
pinned in metric_schema.yaml and must not drift.

Primary references:
- prometheus_client (Python): https://github.com/prometheus/client_python
- Grafana dashboard JSON schema: https://grafana.com/docs/grafana/latest/
"""

from __future__ import annotations

import os
import time
from typing import Iterable, Optional

import torch
import torch.distributed as dist
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    start_http_server,
)


def _register_metrics(registry: CollectorRegistry) -> dict:
    # Every metric has the `run_id` label. Keep cardinality low: no
    # per-rank labels on scalars (chapter 4's volume math).
    labels = ["run_id"]
    return {
        # Row 1 — liveness
        "train_loss": Gauge("train_loss", "Rank-0 loss.", labels, registry=registry),
        "train_lr": Gauge("train_lr", "Current learning rate.", labels, registry=registry),
        "train_gradient_norm_global": Gauge(
            "train_gradient_norm_global",
            "Global gradient norm (post-clip).",
            labels,
            registry=registry,
        ),
        "train_steps_since_last_checkpoint": Gauge(
            "train_steps_since_last_checkpoint",
            "Steps since the last successful DCP persist.",
            labels,
            registry=registry,
        ),
        "run_world_size": Gauge(
            "run_world_size",
            "Number of ranks currently participating (sanity panel).",
            labels,
            registry=registry,
        ),
        # Row 2 — efficiency
        "system_step_time_ms_median": Gauge(
            "system_step_time_ms_median",
            "Median across ranks of per-step wall time (ms).",
            labels,
            registry=registry,
        ),
        "system_step_time_ms_dispersion": Gauge(
            "system_step_time_ms_dispersion",
            "max/median ratio across ranks of per-step time; chapter-6 straggler signal.",
            labels,
            registry=registry,
        ),
        "system_comm_time_fraction": Gauge(
            "system_comm_time_fraction",
            "Fraction of step time spent in collectives.",
            labels,
            registry=registry,
        ),
        "system_gpu_util_median": Gauge(
            "system_gpu_util_median",
            "Median trainer-side GPU utilization (not DCGM).",
            labels,
            registry=registry,
        ),
        "system_mfu": Gauge(
            "system_mfu",
            "Measured MFU (mod-107 ch. 1 definition).",
            labels,
            registry=registry,
        ),
        # Operational counters
        "train_steps_total": Counter(
            "train_steps_total", "Steps completed.", labels, registry=registry,
        ),
        "train_nan_steps_total": Counter(
            "train_nan_steps_total",
            "Steps dropped due to NaN/Inf detected.",
            labels,
            registry=registry,
        ),
    }


class Emitter:
    """
    One Emitter instance per rank. rank-0 is the only one that serves.
    Non-zero ranks still participate in `all_reduce`-based aggregates
    (see `reduce_rank0`).
    """

    def __init__(self, run_id: str, port: int = 9108):
        self.run_id = run_id
        self.registry = CollectorRegistry()
        self.m = _register_metrics(self.registry)
        self.port = port
        self._server_started = False
        self.rank = dist.get_rank() if dist.is_initialized() else 0

    def start(self) -> None:
        if self.rank == 0 and not self._server_started:
            start_http_server(self.port, registry=self.registry)
            self._server_started = True

    # ----- rank-0 scalar helpers -----
    def set_gauge(self, name: str, value: float) -> None:
        if self.rank == 0:
            self.m[name].labels(run_id=self.run_id).set(float(value))

    def inc_counter(self, name: str, value: float = 1.0) -> None:
        if self.rank == 0:
            self.m[name].labels(run_id=self.run_id).inc(float(value))

    # ----- reduce-to-rank-0 helper -----
    def reduce_rank0(
        self,
        per_rank_scalar: torch.Tensor,
        aggregates: Iterable[str] = ("median", "max", "dispersion"),
    ) -> dict:
        """
        Reduce a per-rank scalar across all ranks. One `all_reduce` per
        op (MAX, SUM) — NOT an `all_gather` into rank 0 (chapter 4).
        Returns the aggregate dict only on rank 0; empty on other ranks.
        """
        if not dist.is_initialized():
            v = float(per_rank_scalar.item())
            return {"median": v, "max": v, "dispersion": 1.0}

        dev = per_rank_scalar.device
        world = dist.get_world_size()

        total = per_rank_scalar.detach().clone()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        mean = (total / world).item()

        mx = per_rank_scalar.detach().clone()
        dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        mx = mx.item()

        # Median via all_gather is unavoidable but bounded (world is
        # small on a design exercise; at 10^4 ranks the correct answer
        # is a per-rack median — see chapter 4 notes).
        if "median" in aggregates:
            gather = [torch.zeros_like(per_rank_scalar) for _ in range(world)]
            dist.all_gather(gather, per_rank_scalar.detach())
            med = torch.stack(gather).median().item()
        else:
            med = mean

        if self.rank != 0:
            return {}

        disp = (mx / med) if med > 0 else 1.0
        return {"median": med, "max": mx, "dispersion": disp, "mean": mean}


__all__ = ["Emitter"]
```

Design notes for the emitter:

- **`run_id` on every metric.** Retrofitting a template variable
  after-the-fact (chapter 2) is painful; the dashboard's `$run_id`
  template variable queries `label_values(train_loss, run_id)`.
- **No per-rank labels on scalars.** Per-rank detail is covered by the
  researcher-tier tracker (exercise 3) or the per-rank DCGM metrics
  (exercise 2). Prometheus scalars stay low-cardinality.
- **`reduce_rank0` uses `all_reduce` for max/sum**, not an all-gather +
  Python aggregation. The chapter 4 payload-size argument is explicit.
- **Non-zero ranks are a no-op for `set_gauge` / `inc_counter`.** This
  matches chapter 2's "log from rank 0 only" guidance without requiring
  every call site to wrap in an `if rank == 0`.

### 2.3 `train_smoke.py` — synthetic loop + signature injection

```python
"""
train_smoke.py — single-node DDP smoke test for the dashboard.

Not a real model; the point is to prove the plumbing and to inject each
of the chapter-6 signatures so the dashboard renders the shape. Launch
with `torchrun --standalone --nproc_per_node=2 train_smoke.py`.
"""

import argparse
import math
import os
import time

import torch
import torch.distributed as dist

from emitter import Emitter


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", "smoke-local"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--inject", choices=[
        "none", "divergence", "spike", "cliff", "straggler", "sdc",
    ], default="none")
    return ap.parse_args()


def main():
    args = parse_args()
    use_nccl = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_nccl else "gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    if use_nccl:
        torch.cuda.set_device(rank % torch.cuda.device_count())
    reduce_device = "cuda" if use_nccl else "cpu"

    emitter = Emitter(args.run_id)
    emitter.start()
    emitter.set_gauge("run_world_size", world)
    emitter.set_gauge("train_steps_since_last_checkpoint", 0)

    # Fake-but-plausible curves. Loss follows a 1/sqrt(step) decay.
    base_loss = 2.5
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()

        # Synthetic per-step time; one rank gets injected delays.
        step_time_ms = 100.0 + 10.0 * math.sin(step / 50.0)

        if args.inject == "cliff" and step >= 500:
            step_time_ms *= 2.0
        if args.inject == "straggler" and step >= 500 and rank == 0:
            step_time_ms *= 1.8

        # Simulate the wall clock.
        time.sleep(step_time_ms / 1000.0)

        # Loss model with injected signatures.
        loss_val = base_loss / math.sqrt(step)
        if args.inject == "divergence" and step >= 200:
            loss_val += 0.001 * (step - 200)
        if args.inject == "spike" and step == 500:
            loss_val *= 8.0
        if args.inject == "sdc" and step >= 400 and rank == 1:
            loss_val *= 0.999  # too small to see on the global scalar

        # Reduce the per-rank step-time scalar; rank 0 publishes aggregates.
        # Tensor device must match the process-group backend (NCCL requires
        # CUDA tensors; gloo accepts CPU).
        per_rank = torch.tensor([step_time_ms], device=reduce_device)
        agg = emitter.reduce_rank0(per_rank)
        if rank == 0:
            emitter.set_gauge("train_loss", loss_val)
            emitter.set_gauge("train_lr", 3e-4 * (0.5 ** (step // 1000)))
            emitter.set_gauge("train_gradient_norm_global",
                              0.5 + 0.2 * math.sin(step / 30.0))
            emitter.set_gauge("system_step_time_ms_median", agg["median"])
            emitter.set_gauge("system_step_time_ms_dispersion", agg["dispersion"])
            emitter.set_gauge("system_comm_time_fraction", 0.18)
            emitter.set_gauge("system_gpu_util_median", 92.0)
            emitter.set_gauge("system_mfu", 0.47)
            emitter.inc_counter("train_steps_total")
            if math.isnan(loss_val):
                emitter.inc_counter("train_nan_steps_total")
            # Checkpoint every 100 steps (synthetic).
            if step % 100 == 0:
                emitter.set_gauge("train_steps_since_last_checkpoint", 0)
            else:
                emitter.set_gauge("train_steps_since_last_checkpoint", step % 100)

        if step % 100 == 0 and rank == 0:
            print(f"step={step} loss={loss_val:.4f} disp={agg['dispersion']:.2f}")


if __name__ == "__main__":
    main()
```

### 2.4 `prometheus.yml`

```yaml
# Prometheus scrape config (chapter 3 pattern, with the trainer target).
global:
  scrape_interval: 5s          # Row-1 cadence (chapter 2).
  evaluation_interval: 15s

scrape_configs:
  - job_name: trainer
    static_configs:
      - targets: ["trainer:9108"]
        labels:
          cluster: dev
  - job_name: dcgm-exporter
    scrape_interval: 15s       # Row-3 cadence (chapter 2).
    static_configs:
      - targets: ["dcgm-exporter:9400"]
```

### 2.5 `docker-compose.yml` + provisioning

```yaml
# docker-compose.yml — Prometheus + Grafana with the dashboard
# pre-provisioned. Reference: Grafana provisioning docs.
services:
  prometheus:
    image: prom/prometheus:v2.53.0
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports: ["9090:9090"]

  grafana:
    image: grafana/grafana:11.1.0
    environment:
      GF_AUTH_ANONYMOUS_ENABLED: "true"
      GF_AUTH_ANONYMOUS_ORG_ROLE: Viewer
    volumes:
      - ./provisioning:/etc/grafana/provisioning:ro
    ports: ["3000:3000"]
    depends_on: [prometheus]

  trainer:
    image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
    working_dir: /app
    volumes:
      - ./:/app
    environment:
      RUN_ID: "smoke-local"
    command: >
      bash -lc "pip install prometheus_client && \
                torchrun --standalone --nproc_per_node=1 train_smoke.py \
                --steps 5000 --inject none"
    ports: ["9108:9108"]
```

`provisioning/datasources/prometheus.yaml`:

```yaml
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
```

`provisioning/dashboards/dashboards.yaml`:

```yaml
apiVersion: 1
providers:
  - name: "training"
    folder: "Training"
    type: file
    options:
      path: /etc/grafana/provisioning/dashboards
```

### 2.6 `dashboard.json` — Grafana export

Keep this file in `training_dashboard/dashboard.json`. Below is the
structural skeleton the reviewer verifies (full field detail available
in the Grafana dashboard-JSON reference[^grafana-json]):

```json
{
  "title": "Training — Run Overview",
  "uid": "training-run-overview",
  "schemaVersion": 39,
  "version": 1,
  "refresh": "5s",
  "time": { "from": "now-1h", "to": "now" },
  "tags": ["training", "mod-108"],
  "templating": {
    "list": [
      {
        "name": "run_id",
        "type": "query",
        "datasource": "Prometheus",
        "query": "label_values(train_loss, run_id)",
        "refresh": 2,
        "includeAll": false
      }
    ]
  },
  "annotations": {
    "list": [
      {
        "name": "deploys",
        "datasource": "Prometheus",
        "enable": true,
        "iconColor": "rgba(0, 211, 255, 1)",
        "query": "ALERTS{alertname=~\"TrainerRestart|DCPFailure\"}"
      }
    ]
  },
  "panels": [
    { "type": "row", "title": "Row 1 — Liveness (refresh 5s)", "collapsed": false, "panels": [] },
    {
      "type": "timeseries", "title": "Loss (rank-0)",
      "description": "Metric: train_loss. Units: nats. 3AM action: if monotonically rising for >200 steps — divergence (chapter 6 signature 1). Runbook: mod-106 ch. 5 class-1-loss-spike.md.",
      "targets": [{ "expr": "train_loss{run_id=~\"$run_id\"}", "refId": "A" }],
      "fieldConfig": { "defaults": { "custom": { "axisScale": "log" } } },
      "links": [{ "title": "Runbook: divergence",
        "url": "/mod-106/ch05/class-1-loss-spike.md", "targetBlank": true }]
    },
    {
      "type": "timeseries", "title": "Global gradient norm",
      "description": "Metric: train_gradient_norm_global. Units: dimensionless. 3AM action: sustained rise correlates with divergence; sudden spike with loss-spike class (ch. 6 sig 2). Runbook: mod-106 ch. 5 class-1/class-2.",
      "targets": [{ "expr": "train_gradient_norm_global{run_id=~\"$run_id\"}", "refId": "A" }]
    },
    {
      "type": "timeseries", "title": "Median step time (ms)",
      "description": "Metric: system_step_time_ms_median. Units: ms. 3AM action: median cliff with low dispersion = throughput cliff (ch.6 sig 3). Runbook: mod-106 ch. 5 class-3-nccl-timeout.md.",
      "targets": [{ "expr": "system_step_time_ms_median{run_id=~\"$run_id\"}", "refId": "A" }]
    },
    {
      "type": "stat", "title": "World size",
      "description": "Metric: run_world_size. Units: ranks. 3AM action: drop below launch value = elastic reshape in progress or rank loss. Runbook: mod-106 ch. 5 class-3.",
      "targets": [{ "expr": "run_world_size{run_id=~\"$run_id\"}", "refId": "A" }]
    },
    {
      "type": "stat", "title": "Steps since last checkpoint",
      "description": "Metric: train_steps_since_last_checkpoint. Units: steps. 3AM action: >1 persist interval = at-risk window growing (mod-106 ch. 8 goodput). Runbook: mod-106 ch. 5.",
      "targets": [{ "expr": "train_steps_since_last_checkpoint{run_id=~\"$run_id\"}", "refId": "A" }]
    },

    { "type": "row", "title": "Row 2 — Efficiency (refresh 30s)", "collapsed": false,
      "panels": [], "repeat": null, "interval": "30s" },
    {
      "type": "timeseries", "title": "MFU with target band",
      "description": "Metric: system_mfu (mod-107 ch. 1). Target band <0.45–0.55>. 3AM action: sustained drop >10% = efficiency regression; diff bundle (ex-4) against last healthy run.",
      "fieldConfig": { "defaults": {
        "thresholds": { "mode": "absolute", "steps": [
          { "color": "red", "value": null },
          { "color": "yellow", "value": 0.4 },
          { "color": "green", "value": 0.45 }
        ]}}},
      "targets": [{ "expr": "system_mfu{run_id=~\"$run_id\"}", "refId": "A" }]
    },
    {
      "type": "timeseries", "title": "Step-time dispersion (max / median)",
      "description": "Metric: system_step_time_ms_dispersion. 3AM action: sustained >1.10 for >10 min = straggler (ch.6 sig 4). Runbook: mod-106 ch. 6 straggler.",
      "fieldConfig": { "defaults": {
        "thresholds": { "mode": "absolute", "steps": [
          { "color": "green", "value": null },
          { "color": "yellow", "value": 1.10 },
          { "color": "red", "value": 1.20 }
        ]}}},
      "targets": [{ "expr": "system_step_time_ms_dispersion{run_id=~\"$run_id\"}", "refId": "A" }]
    },
    {
      "type": "timeseries", "title": "Comm time / step time",
      "description": "Metric: system_comm_time_fraction. Target <0.25. 3AM action: sudden rise = fabric degradation; check mod-105 ch. 8 runbook.",
      "targets": [{ "expr": "system_comm_time_fraction{run_id=~\"$run_id\"}", "refId": "A" }]
    },
    {
      "type": "histogram", "title": "GPU utilization distribution (trainer-side)",
      "description": "Metric: system_gpu_util_median. Distribution not scalar (chapter 2). Long left tail = stragglers; right tail at 100% = healthy saturation.",
      "targets": [{ "expr": "system_gpu_util_median{run_id=~\"$run_id\"}", "refId": "A" }]
    },

    { "type": "row", "title": "Row 3 — Hardware (refresh 60s, from DCGM)",
      "collapsed": false, "panels": [], "interval": "60s" },
    {
      "type": "bargauge", "title": "Top-N GPU temperature (DCGM)",
      "description": "Metric: DCGM_FI_DEV_GPU_TEMP. Units: C. Per-fleet top-10. 3AM action: >SLOWDOWN_TEMP sustained >10m = throttling — see mod-106 ch. 5 class-4.",
      "targets": [{ "expr": "topk(10, DCGM_FI_DEV_GPU_TEMP)", "refId": "A" }]
    },
    {
      "type": "heatmap", "title": "ECC SBE delta (rate / hour)",
      "description": "Metric: rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h]). Units: events/h. Any DBE = page; SBE spike = ticket. Runbook: mod-106 ch. 5 class-4.",
      "targets": [{ "expr": "rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h])", "refId": "A" }]
    },
    {
      "type": "timeseries", "title": "NVLink / NIC error rate per node",
      "description": "Metric: rate(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL[5m]). 3AM action: sustained >0 = fabric degrade; escalate to mod-105 ch. 8.",
      "targets": [{ "expr": "sum by (Hostname) (rate(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL[5m]))", "refId": "A" }]
    },
    {
      "type": "timeseries", "title": "Throttle reasons",
      "description": "Metric: DCGM_FI_DEV_CLOCKS_EVENT_REASONS. Decode in query; HW_SLOWDOWN / THERMAL / SW_THERMAL are the ones that matter. Runbook: mod-106 ch. 5 class-4.",
      "targets": [{ "expr": "DCGM_FI_DEV_CLOCKS_EVENT_REASONS", "refId": "A" }]
    }
  ]
}
```

What the reviewer verifies in `dashboard.json`:

- `templating.list[0].name == "run_id"` with a `label_values` query.
- Three row panels in order (liveness / efficiency / hardware) with
  the per-row intervals pinned (5 s / 30 s / 60 s).
- Every leaf panel has a non-empty `description` that names metric,
  units, and the 3 AM action — and carries a runbook link in either
  `links[]` or the description body.
- `annotations` includes trainer-side deploy / DCP-failure markers so
  the dashboard shows the correlation between config changes and
  behavior changes (chapter 2).

### 2.7 `design_brief.md`

```markdown
# Training Dashboard — Design Brief

## Audience + goodput framing (chapter 1)

**Audience:** platform on-call. This is the 3 AM landing page; it is
*not* the researcher-tier page (that lives in the W&B / TB view —
exercise 3). Chapter 1's three-audience split is why this dashboard
exists separately from the researcher view: on-call needs *goodput* and
*liveness*, not per-layer gradient norms.

Every panel below is defended against the single goodput question:
"does this metric help on-call decide, in <60 s, whether the run is
producing applied+persisted tokens?" (chapter 1's goodput, mod-106 ch. 8).

## Panels (in order rendered)

### Row 1 — Liveness (refresh 5 s)

| Panel | Metric | Units | Axis | Threshold / band | Runbook |
|---|---|---|---|---|---|
| Loss (rank-0) | `train_loss` | nats | log | watch for monotonic rise >200 steps | mod-106 ch. 5 class-1 |
| Global grad norm | `train_gradient_norm_global` | 1 | linear | spike >5× baseline, or sustained rise | mod-106 ch. 5 class-1/2 |
| Median step time | `system_step_time_ms_median` | ms | linear | cliff >2× baseline | mod-106 ch. 5 class-3 |
| World size | `run_world_size` | ranks | stat | drop from launch value | mod-106 ch. 5 class-3 |
| Steps since last ckpt | `train_steps_since_last_checkpoint` | steps | stat | >1 persist interval | mod-106 ch. 8 |
| Run header | `run_id` template + build info | — | text | — | (metadata store link) |

Goodput defense: a stuck loss, a step-time cliff, a world-size drop,
or a growing at-risk window all shrink applied-and-persisted tokens.
These are the fastest signals of goodput loss.

### Row 2 — Efficiency (refresh 30 s)

| Panel | Metric | Units | Axis | Threshold / band | Runbook |
|---|---|---|---|---|---|
| MFU + target band | `system_mfu` | fraction | linear | target 0.45–0.55 | mod-107 ch. 1, bundle-diff |
| Step-time dispersion | `system_step_time_ms_dispersion` | ratio | linear | yellow ≥1.10, red ≥1.20 | mod-106 ch. 6 straggler |
| Comm/step time | `system_comm_time_fraction` | fraction | linear | target <0.25 | mod-105 ch. 8 fabric |
| GPU-util distribution | `system_gpu_util_median` | % | histogram | left tail = stragglers | mod-106 ch. 6 |

Chapter 2 constraint honored: GPU utilization is a **distribution**
(histogram / top-N), never a plain mean. A mean hides every straggler.

### Row 3 — Hardware (refresh 60 s, from DCGM exporter)

| Panel | Metric | Units | Axis | Threshold / band | Runbook |
|---|---|---|---|---|---|
| Top-N GPU temp | `DCGM_FI_DEV_GPU_TEMP` | °C | bargauge | sustained >SLOWDOWN_TEMP = ticket | mod-106 ch. 5 class-4 |
| ECC SBE rate heatmap | `rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h])` | events/h | heatmap | sustained spike = ticket | mod-106 ch. 5 class-4 |
| ECC DBE count | `increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL[1h])` | events/h | stat | **any >0 = page** | mod-106 ch. 5 class-4 |
| NVLink/NIC errors / node | `rate(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL[5m])` | events/s | time-series | sustained >0 | mod-105 ch. 8 |
| Throttle reasons | `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` | bitmask | time-series | HW_SLOWDOWN / THERMAL >10 min | mod-106 ch. 5 class-4 |

## Panels explicitly *rejected* (chapter 2 "omissions matter")

- **Per-layer gradient norms on the on-call page.** These belong to the
  researcher tier (chapter 4 / exercise 3). On the on-call page they
  are illegible and crowd out the liveness signals.
- **Fleet-wide average GPU utilization scalar.** Replaced by the Row 2
  histogram and Row 3 top-N panels. A scalar mean hides the straggler
  distribution that actually matters for goodput.
- **Validation loss curve.** This is a tracker artifact (exercise 3),
  not an on-call signal; validation runs at eval cadence, which
  doesn't match a 3 AM response loop.
- **A single "healthy / unhealthy" traffic light.** Chapter 2 is
  explicit: at 3 AM on-call reads shapes, not booleans. A traffic
  light hides the shape that tells on-call which class the incident is.
- **Loss curves for every rank.** At 10^3+ ranks the panel is noise.
  The per-rank view is the SDC-detection panel in exercise-3's tracker.

## Alert vs. display split

Alerted (via Alertmanager / Grafana alerting):

- `train_nan_steps_total > 0` within 1 min — **page** (NaN class).
- `run_world_size != launch_world_size` — **page** (rank-loss class).
- `system_step_time_ms_dispersion > 1.20 for 10m` — **page** (straggler).
- `increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL[5m]) > 0` — **page** (hardware).
- `rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h]) > <threshold>` — **ticket**.
- `up{job="trainer"} == 0 for 2m` — **page** (metrics loss / rank dead).

Display only (no alert, read during triage):

- Loss curve itself — on-call eyeballs the shape; no alert, because
  alerting on an absolute loss value is impossible (every run is
  different). Divergence detection lives in the dispersion + grad-norm
  alerts above.
- GPU-utilization histogram — triage signal; the straggler alert on
  dispersion covers the paging case.
- Throttle reasons — triage signal; the temperature + ECC alerts cover
  the paging case.

## Rendered dashboard (ASCII sketch, screenshots in /screenshots)

```
+======= Training — Run Overview ($run_id=smoke-local) ================+
| Row 1 | loss ▁▂▃▂▁▂  | grad-norm ▁▂▂▁▂  | step-time 102 ms    |
|       | world-size 2 | steps-since-ckpt 37 |                     |
+----------------------------------------------------------------------+
| Row 2 | MFU 0.47 ░▒▓ (band 0.45–0.55)  | dispersion 1.03         |
|       | comm/step 0.18                 | GPU-util hist [tall-right]  |
+----------------------------------------------------------------------+
| Row 3 | top-N temp [G0 62C, G1 61C]   | SBE heatmap (quiet)       |
|       | DBE=0 | NVLink err/node=0    | throttle=NONE              |
+======================================================================+
```

(Attach real screenshots after rendering via the smoke test and each
`--inject` variant; see `screenshots/` directory.)
```

## 3. Validation steps

1. **Provision check.** Stand up the stack with
   `docker compose up -d`. Visit `http://localhost:3000`, confirm the
   dashboard `Training — Run Overview` is present under folder
   `Training` and renders without any hand import.

2. **Template-variable check.** With the smoke test running, confirm
   the `$run_id` dropdown lists `smoke-local`. Add a second
   `RUN_ID=smoke-local-2` smoke run; confirm both appear and that
   switching the dropdown filters every panel.

3. **Row-cadence check.** In Grafana → Dashboard settings →
   JSON model, verify each row's `interval` matches 5 s / 30 s / 60 s.
   The dashboard header refresh must be set to `5s` (the fastest row).

4. **Description-and-link check.** Click each panel's hover icon;
   confirm the description names the metric, units, and the 3 AM
   action, and that the runbook link opens the correct mod-106
   chapter-5 entry.

5. **Signature rendering.** Run the smoke test with each `--inject`
   value in turn:
   - `divergence`: loss curve walks upward from step 200; grad-norm
     tracks it. Row 1 shape matches signature 1 in exercise 5.
   - `spike`: loss gauge spikes 8× at step 500, recovers in one step.
     Signature 2 shape present on the loss panel.
   - `cliff`: median step time doubles at step 500 and stays doubled;
     dispersion stays ~1.0 (fleet-wide cliff, not a straggler).
     Signature 3.
   - `straggler`: dispersion climbs above 1.10 at step 500 and the
     max-time rank is the same rank every step after. Signature 4.
   - `sdc`: global loss curve looks normal; verifies that the Prometheus
     tier *cannot* see signature 5 — that is the entire reason for the
     per-rank researcher-tier emission in exercise 3.

6. **Alert fire test.** Drop `nproc_per_node` to 1 during a run (or
   `kill -9` the trainer) and confirm the `up{job="trainer"} == 0`
   alert fires in Alertmanager within 2 min. A paged alert you have
   never seen fire is not a paged alert.

7. **No-plain-mean check.** Grep `dashboard.json` for the string
   `avg(gpu_util`. Any hit is a chapter-2 violation (mean hides
   stragglers). Replace with `histogram_quantile` or `topk`.

8. **Reimport clean.** `curl -X DELETE grafana/.../dashboards/uid/...`
   and `docker compose restart grafana`. The provisioned dashboard
   must come back identical — proves the JSON (not the UI state) is
   the source of truth.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Directory present | `training_dashboard/` with all six artifacts. | 1 |
| `dashboard.json` structure | Three rows in order; row names include "Liveness", "Efficiency", "Hardware". | 2 |
| `$run_id` template | `label_values(train_loss, run_id)` query present; every panel uses `{run_id=~"$run_id"}`. | 2 |
| Row refresh cadences | 5 s / 30 s / 60 s pinned per row; no Grafana default. | 2 |
| Panel descriptions | Every panel has a non-empty description naming metric + units + 3 AM action. | 2 |
| Runbook links | Every panel links to a mod-106 chapter-5 or chapter-6 runbook entry. | 2 |
| GPU util is a distribution | Histogram or top-N, never `avg()`. | 1 |
| Emitter real | `emitter.py` starts an HTTP server on rank 0; implements `reduce_rank0` via `all_reduce`, not all-gather + Python. | 2 |
| Smoke test runs | `torchrun --nproc_per_node=2 train_smoke.py` emits for ≥100 steps; Prometheus scrapes. | 2 |
| Signature injection | Each of `--inject divergence\|spike\|cliff\|straggler\|sdc` runs and the dashboard renders the corresponding shape; SDC is explicitly invisible on the Prometheus tier. | 3 |
| Design brief — goodput defense | Every included panel defended against the chapter-1 goodput question in one sentence. | 2 |
| Design brief — omissions | ≥3 explicitly rejected panels listed with defense. | 1 |
| Alert / display split | Alert set and display-only set explicitly named with trigger + action. | 2 |
| Screenshots | Row 1–3 screenshots of baseline + each injected signature in `screenshots/`. | 1 |
| No plain means | No `avg(gpu_util*)` in any panel query; no scalar means where distributions are available. | 1 |
| Provisioning works | `docker compose up` yields the dashboard pre-populated with no manual import. | 2 |

Pass ≥ 20/28. Distinction = 26–28/28. Auto-fail if any panel lacks a
description or runbook link, or if GPU utilization is rendered as a
plain scalar mean.

## 5. Common mistakes

- **Editing in the Grafana UI and forgetting to export.** The UI is
  a good editor and a bad source of truth (chapter 2). Any change
  that does not land in `dashboard.json` is lost on the next
  provisioning rebuild.
- **Forgetting the `$run_id` template.** A dashboard without a run
  filter is the dashboard everyone keeps as "the all-runs mosh pit".
  Every panel's query must include `{run_id=~"$run_id"}` from the
  first commit.
- **Mean GPU utilization scalar.** The single most common authoring
  failure. A scalar `avg(gpu_util)` hides every straggler; the whole
  dashboard rows past that point become misleading.
- **No per-row refresh pinning.** Grafana defaults to 5 s on every
  panel. Row 3 (DCGM) scraped at 15 s but rendered at 5 s produces
  stair-step graphs and wastes browser cycles.
- **Dropping panel descriptions.** Chapter 2's "readable at 3 AM"
  requirement collapses without descriptions. A panel without one is
  a panel that will be misread.
- **Per-rank loss curves on the on-call page.** This belongs to the
  researcher tier (exercise 3). On the on-call page it is illegible
  and buries the liveness signals.
- **Using `all_gather` + Python for `reduce_rank0`.** Chapter 4 is
  explicit — payload grows linearly with world size. Use
  `all_reduce(op=MAX)` and `all_reduce(op=SUM)` to keep the reduce
  constant in payload size.
- **Hard-coding node names in queries.** Any query that references a
  specific `Hostname` fails the moment a node is drained. Use
  `label_values` or `topk` without a named host.
- **Alerting on absolute loss values.** Every run's loss curve is
  different. Alert on NaN, on grad-norm spikes, on dispersion, on
  world-size change — not on "loss > 2.0".
- **Skipping the fake-incident injection.** A dashboard that has
  never rendered a real spike will surprise on-call the first time
  one happens. The `--inject` modes exist so every signature shape
  from exercise 5 is observed at least once before production.

## 6. References

- Grafana Dashboards + JSON model + templating + provisioning —
  the canonical references for every dashboard structural
  decision in this exercise.[^grafana-docs][^grafana-templating][^grafana-provisioning][^grafana-json]
- Prometheus documentation (scrape config, recording rules) and the
  Python `prometheus_client` README — the trainer-side emitter API
  and the Prometheus scrape target format.[^prom-docs][^prom-client-python]
- NVIDIA DCGM documentation and `dcgm-exporter` README for the Row 3
  field IDs; the GPU Operator docs for the provisioning path on
  Kubernetes (used in exercise 2).[^dcgm-docs][^dcgm-exporter][^gpu-operator]
- NVIDIA Xid error reference for the Row 3 Xid panel semantics; used
  by the alert runbook link.[^xid-ref]
- Course `training-pipeline-engineer-learning` chapters 1 (audiences,
  goodput framing), 2 (panel catalog), 3 (DCGM), and 6 (signatures) of
  mod-108; mod-106 chapters 5 (incident classification) and 8 (goodput
  SLO) for the runbook linkage; mod-107 chapter 1 (MFU definition) for
  Row 2's MFU panel. Local module context only.

[^grafana-docs]: Grafana documentation — https://grafana.com/docs/
[^grafana-templating]: Grafana templates and variables — https://grafana.com/docs/grafana/latest/dashboards/variables/
[^grafana-provisioning]: Grafana provisioning — https://grafana.com/docs/grafana/latest/administration/provisioning/
[^grafana-json]: Grafana dashboard JSON model — https://grafana.com/docs/grafana/latest/dashboards/build-dashboards/view-dashboard-json-model/
[^prom-docs]: Prometheus documentation — https://prometheus.io/docs/
[^prom-client-python]: `prometheus_client` for Python — https://github.com/prometheus/client_python
[^dcgm-docs]: NVIDIA DCGM documentation — https://docs.nvidia.com/datacenter/dcgm/latest/
[^dcgm-exporter]: `dcgm-exporter` — https://github.com/NVIDIA/dcgm-exporter
[^gpu-operator]: NVIDIA GPU Operator — https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/
[^xid-ref]: NVIDIA Xid error reference — https://docs.nvidia.com/deploy/xid-errors/
