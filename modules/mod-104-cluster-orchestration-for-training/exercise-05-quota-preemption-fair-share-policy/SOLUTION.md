# exercise-05 — Quota, Preemption, and Fair-Share Policy — Solution

## 1. Solution overview

The deliverable is a short written policy document plus the
configuration artifacts that implement it on at least one scheduler.
The policy must answer four questions that every multi-tenant training
cluster has to decide explicitly:

1. **Quota** — who is guaranteed how much, and in what units (GPU-hours,
   GPUs, GPU-RDMA pairs)?
2. **Over-quota borrowing** — may a tenant use idle capacity that
   another tenant owns, and if so, up to what cap?
3. **Preemption** — when a higher-priority job arrives and the
   borrower is in the way, who gets evicted, with how much notice, and
   what guarantees does the evicted job retain (requeue, checkpoint
   window)?
4. **Fair-share** — among tenants of equal priority, how is historical
   usage factored into current admission decisions?

A good answer is implementable on both Slurm and a Kubernetes stack
(Kueue or Volcano). The worked example below gives three artifacts
that express the same policy on all three.

## 2. Implementation (worked policy)

### 2.1 Policy document (narrative)

> **Cluster:** `train-shared` — 128 H100 GPUs (16 nodes × 8 GPUs).
>
> **Tenants:** three teams — `alpha`, `beta`, `gamma`.
>
> **Guaranteed quota** (summing to 100% of capacity):
>
> - `alpha`: 64 GPUs
> - `beta`: 32 GPUs
> - `gamma`: 32 GPUs
>
> **Priority tiers** (lowest to highest):
>
> | Tier | Name | Priority | Preemptible? | Typical use |
> |---|---|---|---|---|
> | T0 | `batch-low` | 100 | Yes | Hyperparameter sweeps, ablations |
> | T1 | `batch-normal` | 1000 | Yes, only by T2/T3 | Default production training |
> | T2 | `batch-high` | 5000 | Yes, only by T3 | Pre-production, deadline-driven |
> | T3 | `interactive` | 10000 | No | On-call debugging, demos |
>
> **Borrowing rule:** a tenant may consume up to **150%** of its
> quota if the extra capacity is idle, with every GPU above quota
> running at T0 (preemptible by any higher tier).
>
> **Preemption contract:**
>
> - A preemptable job receives **SIGUSR1 180 seconds** before
>   SIGTERM, matching the sbatch hardening pattern from
>   exercise-01.
> - A preempted job is **requeued** automatically with its priority
>   and age preserved; log files are append-opened.
> - A T3 interactive job may run **only** within its tenant's guaranteed
>   quota; it cannot burst into borrowed capacity and cannot be
>   preempted.
>
> **Fair-share:** among tenants of equal priority tier, admission
> order is driven by the scheduler's fair-share algorithm
> (Slurm fair-tree / Volcano DRF / Kueue priority queue with fair
> sharing), with a decay half-life of **7 days** on historical usage.
>
> **Reservation windows:** a tenant may create a reservation
> (`scontrol create reservation` / dedicated `ResourceFlavor`) for a
> planned large run; reservations are capped at the tenant's quota
> and expire within 72 hours.
>
> **Exit criteria** — this policy is correct when:
>
> - No tenant is starved for >15 minutes while it has demand at or
>   below its quota.
> - Every preemption is logged with job id, preempting job id,
>   notice-to-kill duration, and checkpoint success/failure.
> - 95th-percentile queue wait for `batch-normal` within quota is
>   under 10 minutes over any 24-hour window.

### 2.2 Slurm implementation

Slurm expresses the policy through *associations* (account → user →
partition), *QoS* definitions (priority, preemption), and the
*fair-share* algorithm.[^slurm-mt][^slurm-qos][^slurm-fairshare]

```ini
# slurm.conf (excerpt) ---------------------------------------
PriorityType=priority/multifactor
PriorityWeightAge=1000
PriorityWeightFairshare=10000
PriorityWeightQOS=100000
PriorityWeightJobSize=0
FairShareDampeningFactor=5
PriorityDecayHalfLife=7-00:00:00     # 7 days

PreemptType=preempt/qos
PreemptMode=REQUEUE
PreemptExemptTime=00:03:00           # 180 s grace matches §2.1

AccountingStorageEnforce=associations,limits,qos
```

```bash
# Create the QoS tiers (sacctmgr)
sacctmgr -i add qos name=batch-low       Priority=100   Preempt=batch-low \
    PreemptMode=requeue MaxWall=24:00:00

sacctmgr -i add qos name=batch-normal    Priority=1000  Preempt=batch-low \
    PreemptMode=requeue MaxWall=48:00:00

sacctmgr -i add qos name=batch-high      Priority=5000  Preempt=batch-low,batch-normal \
    PreemptMode=requeue MaxWall=72:00:00

sacctmgr -i add qos name=interactive     Priority=10000 Preempt=batch-low,batch-normal,batch-high \
    PreemptMode=cancel MaxWall=08:00:00

# Associations: per-team quota as GrpTRES on the account
sacctmgr -i add account alpha description="Team Alpha"
sacctmgr -i modify account alpha set GrpTRES=gres/gpu=64 GrpTRESMins=gres/gpu=0

sacctmgr -i add account beta  description="Team Beta"
sacctmgr -i modify account beta  set GrpTRES=gres/gpu=32 GrpTRESMins=gres/gpu=0

sacctmgr -i add account gamma description="Team Gamma"
sacctmgr -i modify account gamma set GrpTRES=gres/gpu=32 GrpTRESMins=gres/gpu=0

# Fair-share weights proportional to quota
sacctmgr -i modify account alpha set Fairshare=64
sacctmgr -i modify account beta  set Fairshare=32
sacctmgr -i modify account gamma set Fairshare=32

# 150% borrowing cap: allow each account to go up to 48 extra GPUs
sacctmgr -i modify account alpha set MaxTRES=gres/gpu=96
sacctmgr -i modify account beta  set MaxTRES=gres/gpu=48
sacctmgr -i modify account gamma set MaxTRES=gres/gpu=48
```

Pointers to the exact knobs:

- `PriorityType=priority/multifactor` turns on fair-share scoring;
  `PriorityWeight*` tune the mix.[^slurm-fairshare]
- `PreemptType=preempt/qos` with per-QoS `Preempt=` lists implements
  the tiered preemption matrix.[^slurm-preempt]
- `GrpTRES` is the hard quota; `MaxTRES` is the borrowing ceiling.
  Together they produce the "may burst to 150%" semantic.[^slurm-tres]
- `PreemptExemptTime` + `PreemptMode=REQUEUE` give the 180-second
  grace window and automatic re-queueing documented in the policy.[^slurm-preempt]

### 2.3 Kueue implementation

The same policy maps cleanly onto Kueue's `ClusterQueue` /
`ResourceFlavor` / `WorkloadPriorityClass` model.[^kueue-clusterqueue][^kueue-priority]

```yaml
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ResourceFlavor
metadata:
  name: nvidia-h100
spec:
  nodeLabels:
    nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: WorkloadPriorityClass
metadata: { name: batch-low }
value: 100
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: WorkloadPriorityClass
metadata: { name: batch-normal }
value: 1000
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: WorkloadPriorityClass
metadata: { name: batch-high }
value: 5000
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: WorkloadPriorityClass
metadata: { name: interactive }
value: 10000
---
# One ClusterQueue per tenant, all in cohort "train-shared" so they
# lend/borrow idle capacity.
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata: { name: cq-alpha }
spec:
  cohort: train-shared
  namespaceSelector:
    matchLabels: { team: alpha }
  queueingStrategy: StrictFIFO
  preemption:
    reclaimWithinCohort: Any            # evict borrowers to reclaim guaranteed quota
    withinClusterQueue: LowerPriority   # tiered preemption inside the tenant
  resourceGroups:
  - coveredResources: [nvidia.com/gpu, cpu, memory]
    flavors:
    - name: nvidia-h100
      resources:
      - { name: nvidia.com/gpu, nominalQuota: 64, borrowingLimit: 32, lendingLimit: 32 }
      - { name: cpu,            nominalQuota: 768 }
      - { name: memory,         nominalQuota: 6Ti }
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata: { name: cq-beta }
spec:
  cohort: train-shared
  namespaceSelector: { matchLabels: { team: beta } }
  queueingStrategy: StrictFIFO
  preemption:
    reclaimWithinCohort: Any
    withinClusterQueue: LowerPriority
  resourceGroups:
  - coveredResources: [nvidia.com/gpu, cpu, memory]
    flavors:
    - name: nvidia-h100
      resources:
      - { name: nvidia.com/gpu, nominalQuota: 32, borrowingLimit: 16, lendingLimit: 16 }
      - { name: cpu,            nominalQuota: 384 }
      - { name: memory,         nominalQuota: 3Ti }
# cq-gamma mirrors cq-beta
```

How the YAML implements the policy:

- `cohort: train-shared` groups all three tenants so lending/borrowing
  works. Idle quota on one `ClusterQueue` can be borrowed by another
  up to that queue's `borrowingLimit`.[^kueue-clusterqueue]
- `borrowingLimit: 32` on `cq-alpha` plus `nominalQuota: 64` is the
  150% rule (64 + 32 = 96 ≤ 1.5 × 64).
- `reclaimWithinCohort: Any` enables cross-tenant reclaim: when
  `alpha` has pending demand below its 64-GPU quota, Kueue preempts
  anyone in the cohort who is borrowing on the same flavor.[^kueue-clusterqueue]
- `withinClusterQueue: LowerPriority` + `WorkloadPriorityClass`
  implements the tiered preemption (T3 evicts T0/T1/T2 inside the
  tenant's own quota).
- Fair-share across equal-priority workloads is driven by
  `queueingStrategy: StrictFIFO` plus Kueue's cohort-level ordering;
  a strict DRF-style share is not Kueue's model, so this is a
  trade-off versus Volcano.

Workloads reference the priority class by setting
`metadata.labels["kueue.x-k8s.io/priority-class"]: batch-normal` on
the Job, and the queue by
`metadata.labels["kueue.x-k8s.io/queue-name"]: team-alpha-queue` on
the submitting namespace's `LocalQueue`.[^kueue-priority]

### 2.4 Volcano implementation (DRF variant)

When the cluster already runs Volcano (from exercise-02's gang
scheduling), the fair-share leg of the policy is expressed via the DRF
plug-in and per-`Queue` weights.[^volcano-queue][^volcano-plugins]

```yaml
apiVersion: scheduling.volcano.sh/v1beta1
kind: Queue
metadata: { name: alpha }
spec:
  reclaimable: true
  weight: 64
  capability:
    nvidia.com/gpu: "96"     # guarantee 64, burst to 96
---
apiVersion: scheduling.volcano.sh/v1beta1
kind: Queue
metadata: { name: beta }
spec:
  reclaimable: true
  weight: 32
  capability:
    nvidia.com/gpu: "48"
---
# scheduler-config: enable DRF, gang, preempt, reclaim, priority
apiVersion: v1
kind: ConfigMap
metadata:
  name: volcano-scheduler-configmap
  namespace: volcano-system
data:
  volcano-scheduler.conf: |
    actions: "enqueue, allocate, preempt, reclaim, backfill"
    tiers:
    - plugins:
      - name: priority
      - name: gang
      - name: conformance
    - plugins:
      - name: drf
      - name: predicates
      - name: proportion
      - name: nodeorder
      - name: binpack
```

`capability` is the 150% burst cap; `weight` is the DRF fair-share
weight; `reclaimable: true` lets higher-priority tenants reclaim
borrowed GPUs. The `preempt` and `reclaim` actions in the scheduler
config are what actually evict borrowers when a guarantee-holder has
pending demand.[^volcano-plugins]

### 2.5 Observability requirements

Regardless of scheduler, the policy must publish:

- Per-tenant GPU usage vs. quota, over time.
- Preemption events: timestamp, evicted job id, preempting job id,
  tenant pair, notice-to-kill, requeue outcome.
- Queue-wait histograms per priority class / QoS.

On Slurm, `sacct -X -S <start> -o JobID,Account,QOS,Priority,State,Reason
` plus the `sdiag` / `sreport` outputs are the source of truth; on
Kueue, `kueue_admitted_workloads_total`,
`kueue_pending_workloads`, and
`kueue_preemption_total` metrics drive the dashboard; on Volcano,
`pod_group_status` and `volcano_scheduler_queue_metrics`.[^slurm-sreport][^kueue-metrics][^volcano-metrics]

## 3. Validation steps

1. **Quota enforcement under contention.** All three tenants submit
   enough jobs to saturate the cluster. Measured steady-state GPU
   allocation per tenant must equal the policy guarantees (64/32/32)
   within ±2 GPUs.
2. **Borrowing works when capacity is idle.** `beta` and `gamma`
   submit no work; `alpha` submits a 96-GPU job. The job must admit
   (burst = 150% × 64 = 96). A 97-GPU job must stay pending with
   the scheduler reporting the quota ceiling.
3. **Reclaim fires on contention.** With `alpha` running 96 GPUs,
   `beta` submits a 32-GPU job within its guarantee. Within the
   reclaim interval, 32 GPUs on `alpha` are evicted; `alpha`'s evicted
   workloads must be requeued, not deleted.
4. **Grace window honored.** The evicted job must receive SIGUSR1 at
   least 180 s before SIGTERM/SIGKILL. Confirm via the training
   script's signal-trap log line (same trap pattern as exercise-01).
5. **Tier preemption inside a tenant.** `alpha` fills its 64-GPU
   quota with `batch-low`. A `batch-high` `alpha` job arrives
   demanding 16 GPUs. 16 GPUs of the `batch-low` workload are
   preempted; nothing in `beta` or `gamma` is touched.
6. **Interactive exemption.** A T3 (`interactive`) job must never
   appear in the preempted-job log. If one does, the policy is
   mis-encoded.
7. **Fair-share decay.** Over 7 days, a tenant that consistently
   over-uses its quota during idle windows should see its queue
   priority score decay; a tenant that under-uses should see its
   priority score climb. Confirm via `sshare -lU`
   (Slurm)[^slurm-sshare] or the equivalent Kueue/Volcano metrics.
8. **No starvation.** Across the week, the longest continuous period
   any tenant waits while under its quota must be <15 min
   (policy SLO).

## 4. Rubric / review checklist

| Dimension | Pass criterion |
|---|---|
| Quota table | Explicit per-tenant guarantee that sums to ≤100% of cluster capacity. |
| Borrowing cap | Numerical ceiling per tenant (not "unlimited"); matches policy narrative. |
| Priority tiers | At least three tiers, each with priority value, preempt-by list, and preemptable status. |
| Preemption contract | Grace duration, requeue behavior, and log-append semantics documented. |
| Interactive exemption | A tier that cannot be preempted exists and is bounded (max walltime, within guarantee only). |
| Fair-share algorithm | Names the algorithm (Slurm fair-tree, Kueue cohorts + priority, Volcano DRF) and the decay half-life. |
| Reservations | States whether they are allowed, the cap, and the expiry. |
| Scheduler artifacts | Policy is backed by actual config — QoS definitions, ClusterQueue YAML, or Volcano Queue YAML. |
| Observability | Lists at least three metrics / log fields that drive the SLO dashboards. |
| SLOs | At least one quantitative SLO (p95 queue wait, max starvation duration, etc.). |

Grading: 1 point per row. 8+/10 = pass; 10/10 = distinction.

## 5. Common mistakes

- **Over-allocating guaranteed quota.** Guaranteed quotas that sum to
  more than physical capacity make preemption the normal case instead
  of the exception, destroying the SLO.
- **Unbounded borrowing.** Without a `MaxTRES` / `borrowingLimit`
  cap, a single tenant can monopolize the cluster while others' quota
  is briefly idle. The policy must name the cap.
- **No grace period on preemption.** Killing workers without warning
  destroys the last N minutes of training. Always couple preemption
  with a `--signal` / `PreemptExemptTime` / Kueue
  `WithinClusterQueue` grace knob.[^slurm-preempt]
- **Interactive tier that can be preempted.** Users wire interactive
  debuggers to it; preempting them mid-stack-trace is a trust failure.
  Guarantee the tier its own capacity and cap walltime instead.
- **Equal weights across tenants with unequal quota.** Fair-share
  weights should be proportional to guaranteed quota, otherwise
  the share algorithm fights the quota math.[^slurm-fairshare]
- **Policy that exists only on one scheduler.** If the cluster adds a
  second scheduler (TorchX, Volcano alongside Slurm), the policy must
  translate; keep the policy expressed in scheduler-neutral terms
  first, then map to each system's primitives.
- **No reservation expiry.** Un-expired reservations become permanent
  quota and are a classic source of unused capacity.
- **Fair-share decay too short or too long.** A one-day half-life
  makes the share noisy; a one-year half-life makes it ignore
  reality. 7–14 days is the usual sweet spot documented in the
  Slurm fair-tree guide.[^slurm-fairshare]

## 6. References

- Slurm multi-tenant and association model.[^slurm-mt]
- Slurm QoS reference — priority, preemption, limits.[^slurm-qos]
- Slurm fair-share / multifactor priority.[^slurm-fairshare]
- Slurm preemption reference (`PreemptType`, `PreemptMode`,
  `PreemptExemptTime`).[^slurm-preempt]
- Slurm TRES configuration — `GrpTRES` vs. `MaxTRES`.[^slurm-tres]
- Slurm `sshare`, `sreport` usage.[^slurm-sshare][^slurm-sreport]
- Kueue `ClusterQueue` — quota, cohorts, preemption fields.[^kueue-clusterqueue]
- Kueue `WorkloadPriorityClass`.[^kueue-priority]
- Kueue metrics.[^kueue-metrics]
- Volcano `Queue` + scheduler-config plug-ins (DRF,
  reclaim, preempt).[^volcano-queue][^volcano-plugins]
- Volcano monitoring metrics.[^volcano-metrics]

[^slurm-mt]: SchedMD, "Multifactor Priority & Associations" — https://slurm.schedmd.com/accounting.html
[^slurm-qos]: SchedMD, "Quality of Service (QoS)" — https://slurm.schedmd.com/qos.html
[^slurm-fairshare]: SchedMD, "Classic Fair-Share & Fair-Tree" — https://slurm.schedmd.com/fair_tree.html
[^slurm-preempt]: SchedMD, "Preemption" — https://slurm.schedmd.com/preempt.html
[^slurm-tres]: SchedMD, "Trackable Resources (TRES)" — https://slurm.schedmd.com/tres.html
[^slurm-sshare]: SchedMD, `sshare(1)` — https://slurm.schedmd.com/sshare.html
[^slurm-sreport]: SchedMD, `sreport(1)` — https://slurm.schedmd.com/sreport.html
[^kueue-clusterqueue]: Kubernetes-SIGs, Kueue "ClusterQueue" — https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/
[^kueue-priority]: Kubernetes-SIGs, Kueue "WorkloadPriorityClass" — https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/
[^kueue-metrics]: Kubernetes-SIGs, Kueue "Metrics" — https://kueue.sigs.k8s.io/docs/reference/metrics/
[^volcano-queue]: Volcano, "Queue" — https://volcano.sh/en/docs/queue/
[^volcano-plugins]: Volcano, "Plugins" — https://volcano.sh/en/docs/plugins/
[^volcano-metrics]: Volcano, "Monitoring" — https://volcano.sh/en/docs/monitoring/
