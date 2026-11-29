# exercise-02 — Kueue vs. Volcano Queue Design — Solution

## 1. Solution overview

This is a **design** exercise: the deliverable is a short written
recommendation that picks between Kueue and Volcano as the batch /
queueing layer for a Kubernetes-based training cluster, and sketches
the queue hierarchy, admission policy, and gang-scheduling story on the
chosen system.

Both systems are official Kubernetes-adjacent projects:

- **Kueue** is a Kubernetes-SIGs project focused on job-queueing and
  quota admission; it does *not* replace the default scheduler. Jobs
  wait in a `LocalQueue` / `ClusterQueue` until there is enough
  `ResourceFlavor` quota, then are admitted and scheduled by
  `kube-scheduler` (or a plugin scheduler) like any other Pod.[^kueue-concepts]
- **Volcano** is a CNCF Sandbox project that *replaces* the scheduler
  with its own Deployment and adds `PodGroup` / `Queue` /
  `JobFlow` CRDs with gang scheduling, fair-share, and DRF plug-ins
  built in.[^volcano-arch][^volcano-podgroup]

The right choice depends on three questions:

1. Can the cluster tolerate a second scheduler alongside
   `kube-scheduler`?
2. Is gang scheduling a hard requirement, or only a nice-to-have?
3. Does the cluster need multi-tenant *quota* (fair-share across
   teams) or multi-tenant *isolation* (hard caps per team)?

The worked answer below produces an opinionated recommendation for
each cluster shape and gives the configuration skeleton that goes with
it.

## 2. Implementation (design artifact)

### 2.1 Side-by-side capability map

| Dimension | Kueue | Volcano |
|---|---|---|
| Scope | Admission + quota in front of existing workloads | Full scheduler replacement |
| Scheduler | Uses `kube-scheduler` (or any scheduler) once admitted | Ships its own scheduler Deployment |
| Workload types | `Job`, `JobSet`, `RayJob`, `MPIJob`, `PyTorchJob`, `TFJob` via *workload integrations* | Native `Job` (`batch.volcano.sh/v1alpha1`) + the same training CRDs via `PodGroup` |
| Gang scheduling | Yes, via workload-level admission (all-or-nothing admit) and `WaitForPodsReady` | Yes, first-class via `PodGroup` with `minMember` |
| Hierarchical quota | `ClusterQueue` → `LocalQueue`, with `cohorts` and `borrowingLimit`/`lendingLimit` | `Queue` with `weight`, `capability`, reclaimable actions |
| Fair-share | Cohort-based borrowing | DRF, proportion, binpack, priority plug-ins |
| Preemption | `withinClusterQueue` + `reclaimWithinCohort` | `reclaim` + `preempt` actions, driven by plug-ins |
| Resource flavors | First-class `ResourceFlavor` (e.g. `nvidia-a100`, `nvidia-h100`) | Modelled via node labels / affinity; no first-class flavor |
| Topology-aware scheduling | `TopologyAwareScheduling` (beta) with hierarchical topology hints | `task-topology` and `network-topology` plug-ins |
| Operator model | Add-on, no scheduler swap | Replace / augment default scheduler |
| Project status | Kubernetes-SIGs, GA core APIs | CNCF Sandbox |

Sources: Kueue concepts docs[^kueue-concepts], Kueue `ClusterQueue`
reference[^kueue-clusterqueue], Volcano architecture
overview[^volcano-arch], Volcano `Queue` /
`PodGroup`[^volcano-queue][^volcano-podgroup].

### 2.2 Decision rubric

Use this decision tree, in order. Stop at the first match.

1. **Do you need to keep the stock `kube-scheduler` (e.g. because of
   cluster-provider constraints, a service mesh with scheduler
   affinity, or a cost-aware third-party scheduler already in place)?**
   → **Kueue.** It stacks on top of whatever scheduler is already
   there.[^kueue-concepts]

2. **Is the primary workload HPC-style MPI with hard all-or-nothing
   gang semantics (barrier on `MPI_Init`, dead rank = dead job)?** →
   **Volcano.** Its `PodGroup.spec.minMember == replicas` is the
   simplest, most battle-tested way to express that constraint, and
   its scheduler can co-schedule the whole group atomically.[^volcano-podgroup]

3. **Is fair-share between teams the main problem you are trying to
   solve, with soft borrowing of idle capacity?** → **Kueue cohorts.**
   The `ClusterQueue` + cohort model with `borrowingLimit` is
   purpose-built for that.[^kueue-clusterqueue]

4. **Do you need DRF across heterogeneous resources (GPU + CPU + RDMA)
   with plug-in-level control?** → **Volcano.** Its DRF plug-in is
   first class.[^volcano-plugins]

5. **Do you need a hard separation between heterogeneous GPU types
   (A100 vs. H100 vs. L40S) with per-type quota?** → **Kueue
   `ResourceFlavor`.** It models flavors explicitly; in Volcano the
   same result is possible with affinity + labels but is more ad-hoc.[^kueue-resourceflavor]

6. **Everything else, greenfield cluster with mixed training +
   inference tenants.** → **Kueue** by default. Smaller operational
   surface (no scheduler swap), works with the standard training-op
   CRDs via official integrations.[^kueue-workloads]

### 2.3 Worked example — Kueue quota layout

Target: one shared training cluster, three teams, two GPU flavors.

```yaml
# ResourceFlavors
apiVersion: kueue.x-k8s.io/v1beta1
kind: ResourceFlavor
metadata:
  name: nvidia-h100
spec:
  nodeLabels:
    nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ResourceFlavor
metadata:
  name: nvidia-a100
spec:
  nodeLabels:
    nvidia.com/gpu.product: NVIDIA-A100-SXM4-80GB
---
# Cluster-wide pool
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata:
  name: training-shared
spec:
  namespaceSelector: {}
  cohort: training          # teams share idle capacity inside this cohort
  queueingStrategy: BestEffortFIFO
  preemption:
    reclaimWithinCohort: Any
    withinClusterQueue: LowerPriority
  resourceGroups:
  - coveredResources: [cpu, memory, nvidia.com/gpu]
    flavors:
    - name: nvidia-h100
      resources:
      - { name: cpu, nominalQuota: 384 }
      - { name: memory, nominalQuota: 3Ti }
      - { name: nvidia.com/gpu, nominalQuota: 32, borrowingLimit: 16 }
    - name: nvidia-a100
      resources:
      - { name: cpu, nominalQuota: 512 }
      - { name: memory, nominalQuota: 4Ti }
      - { name: nvidia.com/gpu, nominalQuota: 64, borrowingLimit: 32 }
---
# One LocalQueue per team namespace (one shown)
apiVersion: kueue.x-k8s.io/v1beta1
kind: LocalQueue
metadata:
  name: team-alpha-queue
  namespace: team-alpha
spec:
  clusterQueue: training-shared
```

A training `Job` targets Kueue by setting
`metadata.labels["kueue.x-k8s.io/queue-name"]: team-alpha-queue`. Kueue
holds it as a `Workload` until the `ClusterQueue` has quota; once
admitted, the Job's Pods go through `kube-scheduler`
normally.[^kueue-concepts]

### 2.4 Worked example — Volcano queue + gang

Same cluster shape, modelled with Volcano when gang scheduling is the
driver.

```yaml
apiVersion: scheduling.volcano.sh/v1beta1
kind: Queue
metadata:
  name: training
spec:
  reclaimable: true
  weight: 1
  capability:
    cpu: "896"
    memory: 7Ti
    nvidia.com/gpu: "96"
---
apiVersion: batch.volcano.sh/v1alpha1
kind: Job
metadata:
  name: llm-pretrain-7b
  namespace: team-alpha
spec:
  minAvailable: 16           # gang: all 16 pods must be schedulable
  queue: training
  schedulerName: volcano
  plugins:
    env: []
    svc: []
    ssh: []
  tasks:
  - name: worker
    replicas: 16
    template:
      spec:
        schedulerName: volcano
        containers:
        - name: worker
          image: trainer:latest
          resources:
            limits:
              nvidia.com/gpu: 8
              cpu: "96"
              memory: 1Ti
  policies:
  - event: PodEvicted
    action: RestartJob
```

`minAvailable` combined with the auto-generated `PodGroup` enforces
gang semantics: Volcano will not schedule any worker until it has slots
for all 16. The `svc`/`ssh` plug-ins publish headless-service hostnames
and SSH keys so the workers can rendezvous, and the `RestartJob` action
on `PodEvicted` is Volcano's answer to preemption recovery.[^volcano-plugins][^volcano-podgroup]

### 2.5 Hybrid pattern (allowed, with caveats)

Kueue can admit workloads whose Pods target `schedulerName: volcano`.
That lets Kueue own *quota and admission* while Volcano owns
*placement and gang*. The combination is supported by Kueue's generic
`Job` integration plus the Volcano scheduler, but adds two moving
parts; recommend it only when a team demonstrably needs both strict
quota and Volcano's gang/DRF guarantees, and document the admission
flow (Kueue first, then Volcano) in the runbook.

### 2.6 Rollout plan (either choice)

1. Install the controller/scheduler in its own namespace
   (`kueue-system` or `volcano-system`) with resource requests
   consistent with cluster quotas.
2. Create flavors / queues matching current team shapes; set quotas to
   observed last-30-day usage rather than aspirational targets.
3. Onboard one team first, in `queueingStrategy: BestEffortFIFO` /
   `enqueue` only — no preemption on week 1.
4. Add a *dry-run* preemption monitor (metrics only) in week 2; enable
   actual preemption after reviewing the simulated eviction list.
5. Document the queue → namespace → team mapping in the cluster's
   source-of-truth repo so quota changes are code-reviewed.

## 3. Validation steps

Nothing below requires real GPU workloads; a local `kind` cluster is
enough.

1. **Admission-only smoke test (Kueue).** Create the `ClusterQueue`
   and `LocalQueue` above with `nominalQuota: 0` on all resources.
   Submit a Job labeled with `kueue.x-k8s.io/queue-name`. The Job's
   `Workload` object must show
   `status.conditions[type=QuotaReserved].status=False` and no Pods
   should be created. Raising the quota to match the Job must flip the
   condition to `True` and spawn the Pods.[^kueue-concepts]
2. **Gang smoke test (Volcano).** Create the `Queue` above and a
   `vcjob` with `minAvailable: 4` on a cluster with capacity for only
   3. All 4 Pods must stay `Pending` (not 3 running, 1 pending). Add
   a node; all 4 should start together.[^volcano-podgroup]
3. **Flavor isolation test (Kueue).** Submit a Job that requests
   `nvidia.com/gpu: 1` in the `nvidia-h100` flavor on a cluster whose
   only GPU nodes are labeled A100. The Workload must remain pending
   with `Reason=Pending` referencing the H100 flavor quota — it must
   not fall back to A100.
4. **Fair-share test (Volcano DRF).** Submit N Jobs to two queues with
   equal weights. Measure the steady-state GPU share per queue over
   15 min. The ratio must be within ±10% of 1:1.
5. **Preemption contract (either).** Submit a low-priority `Job`
   filling the quota, then a high-priority one. The low-priority
   workload must be evicted/requeued within the eviction window and
   re-admitted when capacity frees up; its logs must survive the
   requeue (matches the hardening pattern in exercise-01).
6. **Metrics plumbing.** Confirm the controller exposes Prometheus
   metrics: Kueue publishes
   `kueue_pending_workloads`,
   `kueue_admitted_workloads_total`[^kueue-metrics]; Volcano publishes
   `volcano_scheduler_queue_metrics` and `pod_group_status`[^volcano-metrics].
   An alert should fire when pending workload age exceeds SLO.

## 4. Rubric / review checklist

A design submission passes when it answers all 9 rows. 7+/9 = pass,
9/9 = distinction.

| Dimension | Pass criterion |
|---|---|
| Decision statement | Picks one system and names the deciding factor from §2.2. |
| Queue topology | Diagrams or names the cluster-level queue, team-level queue, and resource flavor split. |
| Gang semantics | States whether gang is required; if yes, names the mechanism (Kueue `WaitForPodsReady` / Volcano `PodGroup.minMember`). |
| Quota math | Shows per-flavor quotas derived from observed usage, not guesses; names `borrowingLimit` / `capability`. |
| Preemption policy | States who can preempt whom; names the exact field (`reclaimWithinCohort` / `reclaimable`). |
| Workload integration | Names how the training CRD (PyTorchJob/MPIJob/RayJob/JobSet) flows through the chosen system. |
| Observability | Lists at least one Prometheus metric per system that feeds an SLO alert. |
| Migration path | Describes a staged rollout (one team first, no preemption week 1, etc.), not a big-bang switch. |
| Trade-offs named | Acknowledges at least two drawbacks of the chosen system (e.g., Kueue depends on `kube-scheduler`'s decisions; Volcano adds a scheduler to operate). |

## 5. Common mistakes

- **"Kueue schedules Pods."** It does not. Kueue holds `Workload`
  objects and admits them when quota is available; the actual Pod
  placement is still `kube-scheduler`'s job.[^kueue-concepts]
- **"Volcano is a drop-in `kube-scheduler`."** It is a *replacement*
  scheduler; cluster operators must either run both and pick per-Pod
  via `schedulerName`, or route all workloads through Volcano. Only
  Pods with `schedulerName: volcano` are scheduled by Volcano.[^volcano-arch]
- **Setting `ClusterQueue.nominalQuota` to the physical cluster
  capacity.** Leaves no headroom for daemonsets, networking overhead,
  or in-flight evictions; admissions stall. Subtract ~10% from
  physical capacity.
- **Mixing Volcano gang + Kueue admission without `WaitForPodsReady`.**
  Kueue admits the Workload but Volcano is the gang-scheduler; if
  `WaitForPodsReady` is off, Kueue may re-admit a stuck workload that
  Volcano then gang-blocks again. Enable `WaitForPodsReady` on the
  `ClusterQueue` with a sane timeout.[^kueue-waitforpodsready]
- **Omitting `ResourceFlavor` and relying on node selectors.** Works
  until two teams both want H100s; without flavors, Kueue cannot
  express "team-alpha may borrow 16 H100s but not more."
- **Ignoring preemption semantics in the SLA.** Users assume their job
  is safe once admitted. Both systems can evict admitted workloads
  when a higher-priority job arrives; the SLA must say so.
- **Treating Kueue cohorts as namespaces.** A cohort is a free-form
  string that groups `ClusterQueue`s for lending/borrowing; it is not
  a security boundary and does not imply RBAC.[^kueue-clusterqueue]

## 6. References

- Kueue concepts (ClusterQueue, LocalQueue, Workload, Cohort).[^kueue-concepts]
- Kueue `ClusterQueue` reference — quota, borrowing, preemption
  fields.[^kueue-clusterqueue]
- Kueue `ResourceFlavor` — expressing heterogeneous
  hardware.[^kueue-resourceflavor]
- Kueue workload integrations (Job, JobSet, RayJob, MPIJob,
  PyTorchJob).[^kueue-workloads]
- Kueue `WaitForPodsReady` — admission with gang semantics.[^kueue-waitforpodsready]
- Kueue metrics reference.[^kueue-metrics]
- Volcano architecture overview.[^volcano-arch]
- Volcano `Queue` reference.[^volcano-queue]
- Volcano `PodGroup` and gang scheduling.[^volcano-podgroup]
- Volcano plugin reference (DRF, gang, binpack, task-topology).[^volcano-plugins]
- Volcano metrics reference.[^volcano-metrics]

[^kueue-concepts]: Kubernetes-SIGs, "Kueue — Concepts" — https://kueue.sigs.k8s.io/docs/concepts/
[^kueue-clusterqueue]: Kubernetes-SIGs, "ClusterQueue" — https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/
[^kueue-resourceflavor]: Kubernetes-SIGs, "ResourceFlavor" — https://kueue.sigs.k8s.io/docs/concepts/resource_flavor/
[^kueue-workloads]: Kubernetes-SIGs, "Supported workloads" — https://kueue.sigs.k8s.io/docs/tasks/run/
[^kueue-waitforpodsready]: Kubernetes-SIGs, "WaitForPodsReady" — https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/
[^kueue-metrics]: Kubernetes-SIGs, "Kueue metrics" — https://kueue.sigs.k8s.io/docs/reference/metrics/
[^volcano-arch]: Volcano, "Architecture" — https://volcano.sh/en/docs/architecture/
[^volcano-queue]: Volcano, "Queue" — https://volcano.sh/en/docs/queue/
[^volcano-podgroup]: Volcano, "PodGroup / Gang Scheduling" — https://volcano.sh/en/docs/podgroup/
[^volcano-plugins]: Volcano, "Plugins" — https://volcano.sh/en/docs/plugins/
[^volcano-metrics]: Volcano, "Monitoring" — https://volcano.sh/en/docs/monitoring/
