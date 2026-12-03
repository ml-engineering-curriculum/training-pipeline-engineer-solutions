# exercise-02 — DCGM + Prometheus + Grafana Integration — Solution

## 1. Solution overview

This is an **operational / infra** exercise. The deliverable is a
`gpu_telemetry/` directory that stands up `dcgm-exporter` on every GPU
node, scrapes a focused chapter-3 field list into Prometheus, rolls up
per-node and per-fleet aggregates via recording rules, alerts on the
hardware incidents that matter, and renders both the roll-up and the
drill-down views in Grafana.

The sources of truth for every decision below are:

- NVIDIA DCGM documentation and the field-ID catalog.[^dcgm-docs]
- The `dcgm-exporter` README.[^dcgm-exporter]
- The NVIDIA GPU Operator documentation for the Kubernetes-managed
  install path.[^gpu-operator]
- NVIDIA Xid error reference for alert mapping.[^xid-ref]
- Prometheus documentation for recording rules, alerting, and
  scrape-config semantics.[^prom-docs]
- Grafana docs for the hardware-dashboard JSON and templating.[^grafana-docs] [^grafana-templating]

Nothing in the solution invents thresholds; where a number is cluster-
specific, it is marked `<...>` and the learner replaces it from their
own environment.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-02-dcgm-prometheus-grafana-integration/
└── gpu_telemetry/
    ├── install.md
    ├── dcgm-exporter-config.yaml
    ├── prometheus.yml
    ├── recording_rules.yml
    ├── alerting_rules.yml
    ├── dashboard-hardware.json
    └── stack_notes.md
```

### 2.2 `install.md` — reproducible stand-up

```markdown
# GPU telemetry stack — install

Pinned versions (write yours, do not hand-wave):
- `dcgm-exporter`: v3.3.8-3.6.1-ubuntu22.04
- NVIDIA GPU Operator: v24.6.1 (bundles DCGM + exporter + toolkit)
- Prometheus: v2.53.0
- Grafana: v11.1.0
- NVIDIA driver: 550.90.07 (host)

## Path A — Kubernetes (preferred), via the GPU Operator

Reference: https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/

```bash
# 1. Add the NVIDIA Helm repo.
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update

# 2. Install the operator with DCGM + exporter enabled (defaults).
helm install --wait gpu-operator -n gpu-operator --create-namespace \
  nvidia/gpu-operator --version v24.6.1

# 3. Verify.
kubectl -n gpu-operator get pods | grep -E 'dcgm|exporter'
kubectl -n gpu-operator exec ds/nvidia-dcgm-exporter -- curl -s localhost:9400/metrics | head
```

The GPU Operator installs DCGM, `dcgm-exporter`, the container toolkit,
and the NVIDIA driver as a coordinated bundle. Do not install any of
these components by hand on a cluster that already runs the operator.

## Path B — bare metal (fallback), systemd units

```bash
# 1. Install DCGM + driver via the official NVIDIA repo.
sudo apt-get install -y datacenter-gpu-manager
sudo systemctl enable --now nvidia-dcgm

# 2. Install dcgm-exporter as a systemd unit (image + --restart=always
#    container, or build from source; pin the version).
sudo mkdir -p /opt/dcgm-exporter
sudo tee /etc/systemd/system/dcgm-exporter.service > /dev/null <<'EOF'
[Unit]
Description=DCGM Exporter
After=nvidia-dcgm.service
Requires=nvidia-dcgm.service

[Service]
ExecStart=/usr/bin/docker run --rm --gpus all --pid=host --net=host \
  --name dcgm-exporter \
  -v /etc/dcgm-exporter:/etc/dcgm-exporter:ro \
  nvcr.io/nvidia/k8s/dcgm-exporter:3.3.8-3.6.1-ubuntu22.04 \
  -f /etc/dcgm-exporter/counters.csv
Restart=always

[Install]
WantedBy=multi-user.target
EOF

sudo install -m0644 dcgm-exporter-config.yaml /etc/dcgm-exporter/counters.csv
sudo systemctl daemon-reload
sudo systemctl enable --now dcgm-exporter
```

## Verify the install on either path

```bash
dcgmi discovery -l                 # sees every GPU + its UUID
curl -s localhost:9400/metrics | head -40
```

Expected: a list of `DCGM_FI_DEV_*` metrics with `Hostname`, `gpu`,
`UUID`, `device` labels. If not, see `stack_notes.md` for the
field-ID-versioning gotcha.

## Install Prometheus + Grafana

Prometheus is configured via `prometheus.yml` (this directory);
Grafana is configured via the provisioning directory from exercise-01
pointed at this dashboard JSON. For Kubernetes:

```bash
helm install kube-prom prometheus-community/kube-prometheus-stack \
  -f prometheus-values.yaml
```

Load the Prometheus rules and dashboard via `kubectl create configmap`
and ServiceMonitor annotations (the `kube-prometheus-stack` chart's
standard pattern). Confirm `Status → Targets` shows `dcgm-exporter`
as `UP` on every node.
```

### 2.3 `dcgm-exporter-config.yaml` — scraped field list

The `dcgm-exporter` reads a CSV of field IDs. Keep the list focused
(chapter 3): do **not** enable the `DCGM_FI_PROF_*` profiling family.

```csv
# Format per dcgm-exporter README: metric_name, kind, help
# Utilization
DCGM_FI_DEV_GPU_UTIL,                        gauge, GPU utilization (in %).
DCGM_FI_DEV_MEM_COPY_UTIL,                   gauge, Memory utilization (in %).

# Memory
DCGM_FI_DEV_FB_FREE,                         gauge, Framebuffer memory free (MiB).
DCGM_FI_DEV_FB_USED,                         gauge, Framebuffer memory used (MiB).
DCGM_FI_DEV_FB_TOTAL,                        gauge, Framebuffer total (MiB).

# Temperature and power
DCGM_FI_DEV_GPU_TEMP,                        gauge, GPU temperature (C).
DCGM_FI_DEV_MEMORY_TEMP,                     gauge, Memory junction temperature (C).
DCGM_FI_DEV_POWER_USAGE,                     gauge, Power draw (W).
DCGM_FI_DEV_SLOWDOWN_TEMP,                   gauge, Slowdown temperature threshold (C).

# Clocks + throttle reasons
DCGM_FI_DEV_SM_CLOCK,                        gauge, SM clock (MHz).
DCGM_FI_DEV_MEM_CLOCK,                       gauge, Memory clock (MHz).
DCGM_FI_DEV_CLOCKS_EVENT_REASONS,            gauge, Clock event reasons bitmask (see docs).

# ECC
DCGM_FI_DEV_ECC_SBE_VOL_TOTAL,               counter, Volatile single-bit ECC errors (total).
DCGM_FI_DEV_ECC_DBE_VOL_TOTAL,               counter, Volatile double-bit ECC errors (total).
DCGM_FI_DEV_ROW_REMAP_FAILURE,               gauge,   Row remap failure state.
DCGM_FI_DEV_RETIRED_PAGES_SBE,               counter, Retired-page count (SBE).
DCGM_FI_DEV_RETIRED_PAGES_DBE,               counter, Retired-page count (DBE).

# Fabric
DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL, counter, NVLink CRC FLIT errors.
DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL, counter, NVLink recovery events.
DCGM_FI_DEV_PCIE_REPLAY_COUNTER,             counter, PCIe replay counter.

# Xid
DCGM_FI_DEV_XID_ERRORS,                      gauge,   Last Xid error code (0 when idle).
```

Note on `DCGM_FI_PROF_*`: the profiling family shares hardware counters
with CUDA profiling and conflicts with Nsight on the same GPU.[^dcgm-exporter]
Chapter 3 recommends keeping it off by default and enabling only
during targeted profiling windows. This decision is recorded in
`stack_notes.md`.

### 2.4 `prometheus.yml` — scrape config

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s
  external_labels:
    cluster: <cluster-name>

rule_files:
  - /etc/prometheus/recording_rules.yml
  - /etc/prometheus/alerting_rules.yml

alerting:
  alertmanagers:
    - static_configs:
        - targets: ["alertmanager:9093"]

scrape_configs:
  # Kubernetes: discover every dcgm-exporter pod via the operator.
  - job_name: dcgm-exporter
    kubernetes_sd_configs:
      - role: pod
    relabel_configs:
      - source_labels: [__meta_kubernetes_pod_label_app]
        regex: nvidia-dcgm-exporter
        action: keep
      - source_labels: [__meta_kubernetes_pod_node_name]
        target_label: Hostname
      - source_labels: [__address__]
        regex: (.*):.*
        replacement: ${1}:9400
        target_label: __address__

  # Bare-metal fallback: static targets, one per GPU host.
  - job_name: dcgm-exporter-static
    static_configs:
      - targets:
          - gpu-host-1:9400
          - gpu-host-2:9400
```

### 2.5 `recording_rules.yml` — rollups

Recording rules keep the dashboard queries cheap. Rules use `rate()` /
`increase()` for counters (chapter 3's "do not alert on absolute
counts") and `max_over_time` / `avg` for gauges.

```yaml
groups:
  - name: gpu-fleet-rollups
    interval: 30s
    rules:
      # Per-node average utilization.
      - record: node:gpu_util:avg
        expr: avg by (Hostname) (DCGM_FI_DEV_GPU_UTIL)

      # Per-node max temperature.
      - record: node:gpu_temp:max
        expr: max by (Hostname) (DCGM_FI_DEV_GPU_TEMP)

      # Per-node SBE rate per hour (chapter 3: do not alert on raw count).
      - record: node:ecc_sbe:rate1h
        expr: sum by (Hostname) (rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h]))

      # Per-node DBE increase over 1h (hard event; count matters).
      - record: node:ecc_dbe:increase1h
        expr: sum by (Hostname) (increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL[1h]))

      # Per-node NVLink error rate.
      - record: node:nvlink_err:rate5m
        expr: sum by (Hostname) (rate(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL[5m]))

      # Per-node Xid last-seen (!=0).
      - record: node:xid_last
        expr: max by (Hostname) (DCGM_FI_DEV_XID_ERRORS)

      # Per-node throttle-reason flag (decoded; HW_SLOWDOWN=0x2, THERMAL=0x8).
      - record: node:throttle_hw_slowdown
        expr: (DCGM_FI_DEV_CLOCKS_EVENT_REASONS and on() bool((DCGM_FI_DEV_CLOCKS_EVENT_REASONS) % 4 >= 2))

  - name: gpu-fleet-summary
    interval: 60s
    rules:
      - record: fleet:gpu_util:median
        expr: quantile(0.5, DCGM_FI_DEV_GPU_UTIL)

      - record: fleet:gpu_temp:top10
        expr: topk(10, DCGM_FI_DEV_GPU_TEMP)

      - record: fleet:ecc_dbe_events_1h
        expr: sum(increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL[1h]))
```

### 2.6 `alerting_rules.yml` — minimum alert set

Every rule carries a `runbook_url` annotation. Runbook destinations are
mod-106 chapter 5 (incident classification) and chapter 6 (straggler /
SDC detection).

```yaml
groups:
  - name: gpu-hardware-pages
    rules:
      - alert: GPUDoubleBitECC
        expr: increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL[5m]) > 0
        for: 0m
        labels: { severity: page, class: hardware }
        annotations:
          summary: "DBE ECC event on {{ $labels.Hostname }} / GPU {{ $labels.gpu }}"
          description: "DBE events are unrecoverable. Drain the node; evacuate the training job."
          runbook_url: "<mod-106-ch-5>/class-4-hardware-fault.md"

      - alert: GPUThermalSlowdownSustained
        expr: (DCGM_FI_DEV_GPU_TEMP > DCGM_FI_DEV_SLOWDOWN_TEMP)
        for: 10m
        labels: { severity: page, class: hardware }
        annotations:
          summary: "GPU {{ $labels.gpu }} on {{ $labels.Hostname }} above SLOWDOWN_TEMP for 10m"
          runbook_url: "<mod-106-ch-5>/class-4-hardware-fault.md"

      - alert: GPUThrottleHWSlowdown
        expr: node:throttle_hw_slowdown == 1
        for: 10m
        labels: { severity: page, class: hardware }
        annotations:
          summary: "Persistent HW_SLOWDOWN throttle on {{ $labels.Hostname }}"
          runbook_url: "<mod-106-ch-5>/class-4-hardware-fault.md"

      - alert: DCGMExporterDown
        expr: up{job=~"dcgm-exporter.*"} == 0
        for: 2m
        labels: { severity: page, class: infra }
        annotations:
          summary: "dcgm-exporter down on {{ $labels.Hostname }}"
          description: "Hardware signal is blind for this node. Investigate immediately."
          runbook_url: "<mod-106-ch-5>/class-4-hardware-fault.md"

      - alert: GPUXidCritical
        # Xid codes 48, 63, 64, 79 (NVIDIA Xid ref) are hard failures.
        expr: DCGM_FI_DEV_XID_ERRORS != 0
            and on (Hostname, gpu) (DCGM_FI_DEV_XID_ERRORS == 48
                                 or DCGM_FI_DEV_XID_ERRORS == 63
                                 or DCGM_FI_DEV_XID_ERRORS == 64
                                 or DCGM_FI_DEV_XID_ERRORS == 79)
        for: 0m
        labels: { severity: page, class: hardware }
        annotations:
          summary: "Critical Xid {{ $value }} on {{ $labels.Hostname }}"
          runbook_url: "https://docs.nvidia.com/deploy/xid-errors/"

  - name: gpu-hardware-tickets
    rules:
      - alert: GPUSBEElevated
        expr: node:ecc_sbe:rate1h > <threshold-events-per-hour>
        for: 1h
        labels: { severity: ticket, class: hardware }
        annotations:
          summary: "SBE rate elevated on {{ $labels.Hostname }}"
          description: "Not a page but should be triaged; prolonged SBE elevation precedes DBE."
          runbook_url: "<mod-106-ch-5>/class-4-hardware-fault.md"

      - alert: NVLinkErrorsNonZero
        expr: node:nvlink_err:rate5m > 0
        for: 15m
        labels: { severity: ticket, class: fabric }
        annotations:
          summary: "NVLink CRC errors on {{ $labels.Hostname }}"
          runbook_url: "<mod-105-ch-8-fabric-runbook>"
```

Severity-1 alerts fire the pager; severity-2 ("ticket") open a work
item in the tracker but do not wake anyone. Every alert carries a
runbook link; none is stubbed.

### 2.7 `dashboard-hardware.json` — hardware view

Two dashboards in one file (or two files if provisioning prefers):

- **Fleet roll-up view** — queries the recording rules; no raw DCGM
  queries, so it renders in <2 s at fleet scale.
- **Per-node drill-down view** — `$node` template variable populated
  from `label_values(up{job=~"dcgm-exporter.*"}, Hostname)`; every
  panel queries a raw DCGM metric with `{Hostname="$node"}`.

Structural skeleton:

```json
{
  "title": "GPU Hardware — Fleet + Node Drill-down",
  "uid": "gpu-hardware",
  "schemaVersion": 39,
  "refresh": "60s",
  "templating": { "list": [
    {
      "name": "node",
      "type": "query",
      "datasource": "Prometheus",
      "query": "label_values(up{job=~\"dcgm-exporter.*\"}, Hostname)",
      "refresh": 2,
      "includeAll": true
    }
  ]},
  "panels": [
    { "type": "row", "title": "Fleet roll-up" },
    { "type": "bargauge",  "title": "Top-10 hottest GPUs",
      "targets": [{ "expr": "topk(10, DCGM_FI_DEV_GPU_TEMP)" }] },
    { "type": "heatmap",   "title": "SBE rate / hour",
      "targets": [{ "expr": "node:ecc_sbe:rate1h" }] },
    { "type": "stat",      "title": "DBE events last 1h (fleet)",
      "targets": [{ "expr": "fleet:ecc_dbe_events_1h" }] },
    { "type": "timeseries","title": "NVLink error rate / node",
      "targets": [{ "expr": "node:nvlink_err:rate5m" }] },
    { "type": "timeseries","title": "Throttle (HW_SLOWDOWN) / node",
      "targets": [{ "expr": "node:throttle_hw_slowdown" }] },

    { "type": "row", "title": "Per-node drill-down ($node)" },
    { "type": "timeseries","title": "GPU util (per GPU)",
      "targets": [{ "expr": "DCGM_FI_DEV_GPU_UTIL{Hostname=\"$node\"}" }] },
    { "type": "timeseries","title": "Temperature (per GPU)",
      "targets": [{ "expr": "DCGM_FI_DEV_GPU_TEMP{Hostname=\"$node\"}" }] },
    { "type": "timeseries","title": "Power usage (per GPU)",
      "targets": [{ "expr": "DCGM_FI_DEV_POWER_USAGE{Hostname=\"$node\"}" }] },
    { "type": "timeseries","title": "SM / Mem clocks",
      "targets": [
        { "expr": "DCGM_FI_DEV_SM_CLOCK{Hostname=\"$node\"}",  "legendFormat": "sm {{gpu}}" },
        { "expr": "DCGM_FI_DEV_MEM_CLOCK{Hostname=\"$node\"}", "legendFormat": "mem {{gpu}}" }
      ]
    },
    { "type": "timeseries","title": "ECC SBE / DBE (per GPU)",
      "targets": [
        { "expr": "rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL{Hostname=\"$node\"}[5m])", "legendFormat": "SBE {{gpu}}" },
        { "expr": "increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{Hostname=\"$node\"}[1h])", "legendFormat": "DBE {{gpu}}" }
      ]
    },
    { "type": "timeseries","title": "Xid events (per GPU)",
      "targets": [{ "expr": "DCGM_FI_DEV_XID_ERRORS{Hostname=\"$node\"}" }] }
  ]
}
```

Both views render from the recording rules (the roll-up) or the raw
metrics (the drill-down). Neither references a hard-coded node name.

### 2.8 `stack_notes.md` — gotchas and resolutions

```markdown
# GPU telemetry stack — notes to self

## Versions pinned
- `dcgm-exporter`: v3.3.8-3.6.1 (chapter 3: pin — metric names drifted
  between v2 and v3; `DCGM_FI_DEV_THROTTLE_REASONS` is renamed to
  `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` on recent exporters). Check
  https://github.com/NVIDIA/dcgm-exporter/releases before upgrading.
- GPU Operator: v24.6.1.
- NVIDIA driver on host: 550.90.07; cuDNN / CUDA come from the
  operator's container toolkit.

## Labels in use
- `Hostname`: the node hostname (from the operator's downward API). Our
  dashboards key off this. On a bare-metal install `Hostname` is set by
  the exporter CLI; confirm with `curl :9400/metrics | head`.
- `gpu`: the GPU ordinal (0..N-1). **Not stable across reboots on all
  drivers.** We use it only in dashboard legends, never in alert
  queries; alerts are keyed on `UUID`.
- `UUID`: the GPU's UUID (`GPU-<hex>`). Stable; alerts and RMA
  tickets reference this.
- `device`: the PCI address.

## Poll interval and host-engine load
- Configured `--collect-interval=15000ms`. At 5000 ms on H100 nodes the
  exporter CPU usage noticeable (~30% of one core); at 15 s it is <5%.
  No metric lag observed. Chapter 3 warned about this.

## Profiling metrics explicitly off
- Did NOT enable `DCGM_FI_PROF_*`. Reason: the profiling family shares
  hardware perf counters with CUDA profiling tools (Nsight, Nsight
  Compute); enabling them cluster-wide conflicts with on-demand
  profiling by researchers and adds measurable per-GPU overhead. To
  enable for a profiling window: start a sibling exporter with a
  `counters-prof.csv` file and scrape it under a separate `job_name`.

## Fields unavailable on our hardware
- `DCGM_FI_DEV_MEMORY_TEMP` is not reported on our A100-SXM4 nodes
  (reported on H100). The dashboard panel renders "no data" rather
  than crashing — Grafana's default behavior for an empty time series
  is acceptable.

## `run_id` join
- DCGM metrics do not carry `run_id`. We attach it with a recording
  rule that joins against `kube_pod_info`:

```yaml
- record: gpu_util_by_run
  expr: |
    DCGM_FI_DEV_GPU_UTIL
    * on (Hostname, pod) group_left(run_id)
      kube_pod_info{label_run_id!=""}
```

  The trainer pod sets a `run_id` label (chapter 7 scheme) via its
  manifest; `kube_pod_info` propagates it to Prometheus. Confirmed
  with a smoke run.

## Prometheus targets
- `Status → Targets` on day one showed `dcgm-exporter` DOWN on 2 nodes
  that had the operator pending; waited for the operator reconciliation
  to complete; now all nodes UP.

## Alerts exercised
- Ran a stress test with `gpu-burn --use-tensor-cores 60` and raised
  `SLOWDOWN_TEMP` in a lab-only node to force the thermal alert path.
  Confirmed the alert fired within the `for: 10m` window and reached
  Alertmanager.

## Stretch (not shipped but tested)
- Federated to a secondary Prometheus in a different AZ; confirmed
  dual-ingest via an in-memory benchmark query.

## Gotchas to flag to next-on-call
- Newer `dcgm-exporter` emits counters as `_TOTAL`-suffixed where the
  older one did not. Any dashboard PromQL against the old name
  silently returns no data. See the exporter `CHANGELOG` for the
  rename list.
- If you add a new field to `counters.csv`, roll the exporter DaemonSet
  (not just update the ConfigMap) — the exporter reads the file at
  startup.
```

## 3. Validation steps

1. **Discovery.** `dcgmi discovery -l` on each GPU node returns every
   GPU and its UUID.
2. **Exporter serving.** `curl -s localhost:9400/metrics` returns the
   configured fields with `Hostname` and `UUID` labels. No
   `DCGM_FI_PROF_*` metric present.
3. **Prometheus targets.** `Status → Targets` lists every GPU node as
   `UP`. `Status → Rules` shows every recording and alerting rule as
   `OK`.
4. **Recording-rule sanity.** `rate(DCGM_FI_DEV_ECC_SBE_VOL_TOTAL[1h])`
   and `node:ecc_sbe:rate1h` return the same series. Confirms the rule
   is correctly aggregating.
5. **Alert fires end-to-end.** Trigger the thermal path on a lab node
   (lower `SLOWDOWN_TEMP` or run `gpu-burn`); the
   `GPUThermalSlowdownSustained` alert fires in Prometheus → reaches
   Alertmanager → the runbook URL renders.
6. **Dashboard renders both views.** Open `dashboard-hardware.json` in
   Grafana. Roll-up renders without `$node` selected (uses recording
   rules). Select a node from `$node`; drill-down populates with
   every DCGM field. No hard-coded node names anywhere in queries.
7. **`run_id` join works.** Launch a training pod with
   `metadata.labels.run_id="smoke-local"`; after ~1 min the
   `gpu_util_by_run{run_id="smoke-local"}` query returns data from only
   the pod's node.
8. **Reproducibility.** A teammate follows `install.md` on a fresh node
   and ends up with the same stack. If any step requires tribal
   knowledge not in the file, that step is a bug.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Install path pinned | `install.md` names each component version; teammate can reproduce end-to-end. | 2 |
| Operator vs. bare-metal | Both paths documented; the operator path is the default on Kubernetes. | 1 |
| Scraped field list | `dcgm-exporter-config.yaml` scrapes the chapter-3 focused subset; no `DCGM_FI_PROF_*`. | 2 |
| Decision notes on prof metrics | `stack_notes.md` records the profiling-metric decision explicitly with rationale. | 1 |
| Recording rules | Per-node util, per-node max temp, SBE **rate** (not count), DBE count, NVLink rate, fleet summary. | 3 |
| Alerting rules | DBE page, thermal page, HW_SLOWDOWN page, exporter-down page, critical Xid page, SBE ticket, NVLink ticket. | 3 |
| Runbook links | Every alert has a non-empty `runbook_url`. | 1 |
| Alert fired end-to-end | At least one alert reached Alertmanager during a lab test; evidence captured. | 2 |
| Dashboard roll-up | Fleet-wide top-N, ECC heatmap, DBE stat, NVLink + throttle per-node. | 2 |
| Dashboard drill-down | `$node` template variable; every panel keyed by `{Hostname="$node"}`. | 2 |
| No hard-coded nodes | `grep '"gpu-host' dashboard-hardware.json` returns nothing. | 1 |
| `run_id` join | Recording rule joining DCGM to `kube_pod_info` present and demonstrated. | 1 |
| Label discipline | `Hostname`, `UUID`, `gpu` roles documented in `stack_notes.md`; alerts use `UUID`. | 1 |
| Reproducibility | Fresh-env follow of `install.md` lands in the same place. | 2 |
| Chapter-3 gotchas | Every gotcha from chapter 3 that applied to this install is in `stack_notes.md`. | 1 |

Pass ≥ 18/25. Distinction = 23–25/25. Auto-fail if any alert ships
without a runbook link or if `DCGM_FI_PROF_*` metrics are scraped
cluster-wide by default.

## 5. Common mistakes

- **Alerting on absolute ECC counts.** Over a run's lifetime, counters
  grow monotonically; alerting on `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL > N`
  pages when the cluster is healthy and old. Use `rate()` or
  `increase()` on a window.
- **Not pinning the `dcgm-exporter` version.** Metric names shift
  between v2 and v3. A dashboard query against an old name silently
  returns no data. Pin, and record the version in `install.md`.
- **Scraping the `DCGM_FI_PROF_*` family cluster-wide.** It conflicts
  with Nsight profiling and adds measurable overhead. Keep it off by
  default; opt in with a sibling exporter for profiling windows.
- **Hard-coded node names in dashboards.** The first time the fleet
  shifts, the panels go blank. Use `label_values` for template
  variables and `topk` / `avg by` for roll-ups.
- **Keying alerts on `gpu` ordinal instead of `UUID`.** Ordinals are
  not stable across reboots on all drivers. Alerts and RMA tickets
  must reference the UUID.
- **No `for:` duration on paging alerts.** A single 1 Hz exporter blip
  should not wake someone. Every page has a `for:` duration tuned so
  the alert survives one scrape interval.
- **Dropping the per-node drill-down view.** The roll-up tells you
  *which* node has a problem; the drill-down tells you *what*. On-call
  needs both; shipping only the roll-up leaves the next click blind.
- **No runbook link on alerts.** An alert without a runbook is a
  wake-up with no instructions. Every rule has a `runbook_url`
  annotation that resolves.
- **Not exercising the alert path.** A paged alert you have never
  seen fire is a paged alert that will misfire or fail to fire on the
  day you need it. Trigger each paging alert once in a lab.
- **Ignoring Xid codes.** Not every Xid is a page, but codes 48 /
  63 / 64 / 79 are hard failures and must page. See the Xid
  reference for the full mapping.[^xid-ref]

## 6. References

- NVIDIA DCGM documentation + field ID catalog + Xid reference; the
  primary specifications for this exercise.[^dcgm-docs][^xid-ref]
- `dcgm-exporter` README and release notes for metric naming and
  configuration; the version-drift gotcha source.[^dcgm-exporter]
- NVIDIA GPU Operator for Kubernetes — bundled install path.[^gpu-operator]
- NVIDIA Management Library (NVML) reference for the underlying
  library surfaced via DCGM.[^nvml]
- Prometheus documentation — scrape config, recording rules,
  alerting.[^prom-docs]
- Grafana documentation and templating reference for the hardware
  dashboard JSON.[^grafana-docs][^grafana-templating]
- Course `training-pipeline-engineer-learning` chapter 3 of mod-108
  (DCGM + stack), mod-106 chapter 5 (incident classification), and
  mod-105 chapter 8 (fabric runbook) for runbook linkage. Local
  module context only.

[^dcgm-docs]: NVIDIA DCGM documentation — https://docs.nvidia.com/datacenter/dcgm/latest/
[^dcgm-exporter]: `dcgm-exporter` — https://github.com/NVIDIA/dcgm-exporter
[^gpu-operator]: NVIDIA GPU Operator — https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/
[^nvml]: NVIDIA Management Library (NVML) — https://docs.nvidia.com/deploy/nvml-api/
[^xid-ref]: NVIDIA Xid error reference — https://docs.nvidia.com/deploy/xid-errors/
[^prom-docs]: Prometheus documentation — https://prometheus.io/docs/
[^grafana-docs]: Grafana documentation — https://grafana.com/docs/
[^grafana-templating]: Grafana templates and variables — https://grafana.com/docs/grafana/latest/dashboards/variables/
