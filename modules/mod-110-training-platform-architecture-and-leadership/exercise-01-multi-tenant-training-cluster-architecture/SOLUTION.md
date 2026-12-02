# exercise-01 — Multi-Tenant Training-Cluster Architecture — Solution

## 1. Solution overview

The deliverable is an architecture document for a GPU training cluster
that will be shared by several product teams. The document must answer
four questions that a multi-tenant platform has to decide on day one:

1. **Who are the tenants, and how are they isolated?** — namespaces,
   projects, accounts, or whatever primitive the chosen scheduler
   offers. The answer must cover compute, storage, network, and
   identity.
2. **How is capacity shared?** — guaranteed quota, borrowing cap,
   preemption contract, fair-share decay. This part reuses the policy
   from `mod-104` exercise-05 and should link back to it rather than
   re-derive it.
3. **Where does data live, and who can read it?** — hot tier,
   archival tier, who-can-read-whose-dataset, and the tamper-evident
   boundary around training artefacts. This part reuses the staging
   patterns from `mod-105` exercise-05.
4. **How do tenants observe their own runs without observing each
   other's?** — per-tenant dashboards, log scoping, cost attribution,
   and the single shared platform dashboard the operator sees.

A good answer is **boring**: it picks obvious, well-documented
primitives (SLURM associations or Kubernetes namespaces + Kueue
cohorts; Lustre/WekaFS/VAST + S3; DCGM + Prometheus) and spends its
budget on the *contracts* between tenants and the platform. A bad
answer invents new abstractions.

The document must name three risk surfaces and point at the governance
anchors that cover them:

- **Cross-tenant data access** — OWASP Machine Learning Security
  Top 10 (data-poisoning, model-inversion surfaces) and MITRE ATLAS
  (training-data and model-file tampering techniques).[^owasp-ml] [^atlas]
- **Model-weight tampering** — NIST AI RMF `Manage` function on
  training-artefact integrity.[^nist-rmf]
- **Capacity abuse / noisy neighbour** — covered by the quota
  policy; `Govern` function in NIST AI RMF.[^nist-rmf]

---

## 2. Worked implementation

### 2.1 Reference cluster

The worked example uses a small shared cluster so the architecture
fits on one page. Numbers are illustrative; swap in the learner's own
scale before shipping.

- **Compute.** 16 GPU nodes × 8 GPUs = 128 GPUs, interconnected with
  400 Gbps RDMA (either InfiniBand NDR or RoCEv2) on a non-blocking
  fabric. One management plane node, three storage nodes (with
  separate scratch). See `mod-105` exercise-01 for the fabric
  teardown.
- **Tenants.** Three product teams — `alpha`, `beta`, `gamma`. Each
  runs 1–3 large training jobs per week plus ad-hoc sweeps.
- **Platform team.** One team owns the cluster; they do not run
  production models themselves.

### 2.2 The four isolation axes

Fill in a table of this shape. Every row names the primitive on the
chosen scheduler and the primitive on the chosen Kubernetes stack so
the design is portable.

| Axis | SLURM primitive | Kubernetes primitive | What tenants must not be able to do |
|---|---|---|---|
| Identity | account / association[^slurm-acct] | Namespace + ServiceAccount[^k8s-ns] | Submit jobs under another tenant's identity |
| Compute quota | `GrpTRES`, `MaxTRES`, QoS[^slurm-qos] | Kueue `ClusterQueue` + `LocalQueue` + `WorkloadPriorityClass`[^kueue-cq] [^kueue-prio] | Exceed guaranteed quota without being borrowable / preemptable |
| Network | Fabric-level — usually shared; RoCE PFC tuned once per cluster[^nccl] | CNI + NetworkPolicy; shared RDMA device plug-in[^k8s-netpol] | Snoop other tenants' RDMA traffic; drive PFC storms (`mod-105` ex-03) |
| Storage (hot) | POSIX ownership + ACLs; tenant subtrees on the parallel FS[^posix-acls] | CSI volumes scoped per namespace; subtree mounts | Read another tenant's dataset shards or checkpoints |
| Storage (cold / S3) | IAM policies on the bucket; one bucket per tenant | Same | Cross-tenant S3 reads or deletes |
| Observability | Logs scoped by `--account`; DCGM job-id labels; Prometheus relabelling | Namespaces propagate to log labels and Prometheus `kubernetes_namespace` | See another tenant's loss curves, prompts, or dataset names |
| Cost attribution | `sreport` by account[^slurm-sreport] | GPU-hours by namespace from DCGM exporter + Prometheus `kube_pod_info` | Have their spend attributed to someone else (or vice versa) |

The column that trips people up is **network**. On a shared RDMA
fabric the primitive is usually "trust every rank on the fabric";
the design must note that the chosen fabric is a *shared trust
domain*, and the compensating control is who-can-schedule-jobs, not
network isolation.

### 2.3 Capacity policy (reuse)

Reference `mod-104` exercise-05 — do not restate it. The design doc
should include a paragraph like:

> Capacity sharing is governed by `mod-104` exercise-05's quota,
> preemption, and fair-share policy, materialised here as:
>
> - `alpha`: 64 GPU guaranteed, 150 % borrowing cap, 180 s preemption
>   grace.
> - `beta`: 32 GPU guaranteed, 150 % cap, 180 s grace.
> - `gamma`: 32 GPU guaranteed, 150 % cap, 180 s grace.
> - Four priority tiers `batch-low / batch-normal / batch-high /
>   interactive`, where only `interactive` is non-preemptable and
>   must fit within the tenant's quota.
>
> Fair-share decay half-life: 7 days. Starvation SLO: no tenant
> waits > 15 min while under its quota.

### 2.4 Storage topology (reuse)

Reference `mod-105` exercise-05. The design doc names the hot tier
(parallel FS), the cold tier (S3-compatible), the staging pattern
(A/B/C/D), and the per-tenant subtree layout:

```
hot-tier:/
  tenants/
    alpha/
      datasets/     (ro for alpha; 0750 alpha:alpha)
      checkpoints/  (rw for alpha jobs)
      scratch/      (rw; auto-cleaned after job)
    beta/
      ...
    gamma/
      ...
  platform/
    shared-datasets/     (ro for every tenant that opts in)
    system/              (platform team only)
```

Cross-tenant dataset sharing is **opt-in**: a shared dataset lands in
`platform/shared-datasets/` with a `DATASET.md` manifest naming
owner, provenance, retention, and the OWASP ML / ATLAS risk notes
for anyone using it. Private datasets never leave the tenant's
subtree.

### 2.5 Identity and access

- **AuthN**: cluster SSO (SAML / OIDC) against the corporate IdP. No
  per-tenant local accounts on login nodes.
- **AuthZ**: SLURM accounts map 1:1 to IdP groups; Kubernetes
  namespaces map 1:1 to the same groups. Kueue `LocalQueue` in each
  namespace references a tenant-specific `ClusterQueue`.[^kueue-cq]
- **Service accounts for automation**: separate identity per CI/CD
  system; scoped RBAC that forbids reading other tenants' secrets
  or logs.
- **Secrets**: per-tenant Kubernetes `Secret`s (or SLURM credential
  files) with `DATA` encrypted at rest. No cluster-wide secrets
  containing per-tenant credentials.

### 2.6 Observability topology

Per the Golden Rules, operators see everything, tenants see
themselves.

- **Platform dashboard.** Single Grafana board — fleet GPU
  utilisation, queue depths per tenant, preemption rate, fabric
  errors (`ibdiagnet`, port counters), goodput over 24 h.
- **Per-tenant dashboards.** Each tenant gets a provisioned Grafana
  org scoped to their namespace or SLURM account. Loss curves, step
  time, MFU, DCGM counters filtered by their job IDs, cost-to-date
  for the current month.
- **Isolation at the data-source boundary, not the dashboard.**
  Grafana folder / dashboard permissions only hide panels; a Viewer
  can still issue arbitrary PromQL / LogQL against any data source
  they can reach, so dashboard-level filtering is **not** a tenancy
  control. The design uses multi-tenant backends (Grafana Mimir for
  metrics, Loki in multi-tenant mode for logs) where every request
  carries an `X-Scope-OrgID` header set from the tenant's Grafana
  org, and the gateway rewrites or rejects requests that omit or
  spoof it. Each tenant's Grafana org is provisioned with its own
  data-source entry pinned to that tenant ID; the shared Prometheus
  / Loki data source is available only inside the platform-SRE org.
- **Logs.** Central log aggregator (Loki, OpenSearch) with tenant
  label mandatory on every log line; Loki multi-tenant mode enforces
  the label at ingest and read — the gateway drops any read without
  a matching `X-Scope-OrgID`, so "you see your tenant's logs" is
  enforced by the data source, not by Grafana.
- **Cost attribution.** Monthly roll-up: `sreport` (SLURM) and
  Kueue-metrics + DCGM-hours (K8s) → GPU-hours → dollars using the
  rates from `mod-109` exercise-02.

### 2.7 Security and governance surfaces

The design must name three surfaces explicitly, with the control that
covers each:

| Surface | Threat frame | Control |
|---|---|---|
| Cross-tenant dataset read | OWASP ML Top 10 — data poisoning upstream + confidentiality downstream;[^owasp-ml] ATLAS "access the training data" techniques[^atlas] | POSIX ACLs + per-tenant S3 buckets + IdP-scoped RBAC. No shared read mount by default. |
| Checkpoint / weight tampering | NIST AI RMF `Manage` on training artefacts;[^nist-rmf] ATLAS TTPs on model file tampering[^atlas] | Checkpoint integrity hash in the run manifest (`mod-108` ex-04); S3 object-lock on the archival copy; writes to another tenant's checkpoint path denied at the FS layer. |
| Noisy-neighbour abuse | OWASP ML — model DoS; NIST AI RMF `Govern` on allocation policy[^owasp-ml] [^nist-rmf] | Quota + borrowing cap + preemption contract from `mod-104` ex-05; fair-share with 7-day decay; starvation alarm. |

The design must say **what is explicitly out of scope** and why:

- Full network isolation across the RDMA fabric (would re-architect
  the fabric; PFC tuning is in `mod-105` ex-03).
- Confidential-compute GPUs (not available at this scale yet).
- Trusted-model-supply-chain signing (future work; linked to NIST AI
  RMF `Map` on provenance).

### 2.8 One-page architecture diagram (textual)

```
                           +------------------------+
                           |  Corporate IdP (SAML)  |
                           +-----------+------------+
                                       |
                        +--------------v--------------+
                        |     Login / submit nodes    |
                        |    (SLURM sbatch + kubectl) |
                        +------+----------------+-----+
                               |                |
                      +--------v---+     +------v------+
                      | SLURM ctld |     |  K8s API +  |
                      |  slurmdbd  |     |  Kueue      |
                      +------+-----+     +------+------+
                             |                  |
                   +---------v----------+ +-----v--------------+
                   |  64× GPU nodes     | |  64× GPU nodes     |
                   |  owner=slurm       | |  owner=k8s         |
                   |  (slurmd only;     | |  (kubelet only;    |
                   |   no kubelet)      | |   slurmd absent)   |
                   |  400 Gb RDMA       | |  400 Gb RDMA       |
                   +---------+----------+ +-----+--------------+
                             |                  |
                             +--------+---------+
                                      | (static partition — see §2.9;
                                      |  pool moves require drain +
                                      |  label flip, not auto-balance)
             +------------------------v---------------------------+
             |                   Shared services                  |
             +---+---------------------+---------------------+----+
                 |                     |                     |
         +-------v-------+     +-------v-------+     +------ v------+
         | Hot parallel  |     |  Prometheus / |     |  Log store   |
         | FS (per-     |     |  DCGM / Grafana|    |  (Loki /     |
         | tenant trees) |     |  (tenant-     |     |   OpenSearch)|
         +-------+-------+     |   scoped)     |     +------+------+
                 |             +-------+-------+            |
         +-------v-------+             |                    |
         |  S3 cold tier |     +-------v-------+            |
         |  (per-tenant  |     |  Platform SRE |            |
         |   bucket)     |     |  dashboards   |<-----------+
         +---------------+     +---------------+
```

The two GPU pools are disjoint on purpose: a given GPU node runs
either slurmd or kubelet, never both. Without that boundary the two
schedulers' node-local views of free GPUs would drift and
double-allocate, breaking the tenant quotas and preemption contract
in §2.3. The pool split is expressed as a node label (`owner=slurm`
/ `owner=k8s`); re-balancing between pools is an operator action
(drain → relabel → restart the other scheduler's agent), not an
auto-balancer. §2.9 covers the trade-off and what it would take to
share a single node between both schedulers (an external
resource-ownership broker — explicitly out of scope).

### 2.9 Decision rationale

Why these choices over the obvious alternatives:

- **SLURM + Kubernetes together, not one or the other.** Many sites
  pick a single scheduler; the trade-off is: SLURM is the lingua
  franca for HPC-style training jobs and talent pool, Kubernetes is
  the lingua franca for inference and platform tooling. Running
  both on the same nodes is possible (slurmd + kubelet) but doubles
  the operational surface; teams with one strong on-call rotation
  are typically better served by picking one. The worked example
  shows both because the exercise asks the learner to be able to
  map the policy either way.
- **Exclusive GPU ownership between the two schedulers.** slurmd
  and kubelet are not allowed to co-schedule the same GPU — without
  a single arbiter, each scheduler's node-local view of free GPUs
  can drift and double-allocate, which nullifies the tenant quotas
  and preemption contract in §2.3. The worked example statically
  partitions the fleet: every GPU node carries an `owner=slurm` or
  `owner=k8s` label, slurmd runs only on `owner=slurm` nodes, the
  kubelet is cordoned (or absent) on them, and vice versa. Moving a
  node between pools requires draining its current owner (SLURM
  `scontrol update NodeName=... State=DRAIN` or `kubectl drain`),
  flipping the label, and restarting the other scheduler's agent;
  the handoff is an operator action, not an auto-balancer. Sharing
  a single GPU node between both schedulers simultaneously is
  explicitly out of scope — it would require an external
  resource-ownership broker (e.g., a cgroup/MIG-slice daemon that
  leases devices to one scheduler at a time), which this design
  does not take on.
- **Namespaces as the tenant primitive on K8s.** Kueue cohorts and
  `ClusterQueue` consume namespaces naturally,[^kueue-cq] and most
  CNIs and CSIs scope cleanly to them.
- **One S3 bucket per tenant, not prefixes in a shared bucket.**
  Simpler IAM, cleaner billing, easier to delete at end-of-life.
- **No cross-tenant RDMA isolation.** Explicit non-goal — see §2.7.

### 2.10 Roll-out plan (phased)

| Phase | What ships | Exit criterion |
|---|---|---|
| 0 | Platform-team-only cluster; SLURM + Kueue stood up; identity wired; dashboards per §2.6 | Operator can submit, observe, cancel, and attribute cost for a test job |
| 1 | One tenant (`alpha`) with full quota; no preemption (quota ≤ capacity) | `alpha` has run production training for two weeks, no tenant-support pages |
| 2 | Second tenant (`beta`) with guaranteed quota; preemption enabled; shared dataset path live | No cross-tenant incident; starvation SLO met; cost report delivered |
| 3 | Third tenant (`gamma`); fair-share decay enabled; borrowing cap raised to 150 % | Starvation SLO still met; borrowing is being exercised |
| 4 | Confidential datasets onboarded; checkpoint integrity hashing enforced in CI | OWASP ML / ATLAS review done; no data-residency gap |

Explicitly re-visit the design at phase 3 — if borrowing never fires,
the quotas are miscalibrated; if preemption fires on `interactive`,
the policy is buggy.

---

## 3. Validation steps

1. **Submit from each tenant, in parallel, and verify isolation.**
   `alpha` submits a job; `beta` and `gamma` try to read its dataset
   path, its checkpoint path, and its S3 bucket. All three reads must
   deny.
2. **Exercise preemption.** From `batch-low`, saturate the cluster
   above `alpha`'s quota. Submit a `batch-high` job for `beta`.
   Observe (a) preemption notice fired at the configured grace, (b)
   evicted job requeued, (c) metric increments.
3. **Verify observability scope.** From `alpha`'s Grafana org, try
   to query `beta`'s loss series; must return no data.
4. **Run `sreport` for the week; reconcile with Kueue + DCGM-hours**
   for Kubernetes jobs. Numbers must match within 1 %.
5. **Rehearse the data-poisoning scenario** (table-top). `alpha`
   accidentally writes to `platform/shared-datasets/`. Incident
   response: the control that caught it, the control that will
   prevent recurrence, the OWASP ML / ATLAS entries that classify
   it.
6. **Rehearse the checkpoint-tampering scenario** (table-top). An
   insider writes to `beta`'s checkpoint directory. Verify the FS
   ACL denies it; if denial fails, document the gap.
7. **Review the design with each tenant's lead.** The hand-off
   contract from `mod-110` exercise-03 covers this; the sign-off
   lives there.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Tenant primitive | "Tenants are teams" with no primitive named | Names SLURM account / K8s namespace mapping | Also wires IdP group → tenant 1:1 with service-account scoping |
| Quota policy | Vague "we'll share fairly" | References `mod-104` ex-05 with numeric guarantees and preemption contract | Also names fair-share decay and starvation SLO |
| Storage isolation | One shared filesystem, "trust tenants" | Per-tenant subtrees + per-tenant S3 buckets | Also opt-in shared-dataset path with provenance manifest |
| Network stance | Claims full isolation on shared RDMA | Explicitly names the fabric as a shared trust domain and the compensating control | Also names the fabric-storm risk from `mod-105` ex-03 |
| Observability | "Grafana works" | Platform dashboard + tenant-scoped dashboards + logs scoped by tenant | Also cost attribution reconciled against `sreport` / DCGM |
| Governance surfaces | None listed | Three surfaces each tied to OWASP ML / ATLAS / NIST AI RMF[^owasp-ml] [^atlas] [^nist-rmf] | Also names what is explicitly out of scope and why |
| Roll-out plan | Big-bang launch | Phased with exit criteria per phase | Each phase has a measurable re-visit trigger |
| Honesty | Over-claims isolation | Names at least one accepted limitation | Explicitly flags what would change the design |

Pass bar: ≥ 11 / 16, no 0 in "Storage isolation" or "Governance surfaces."

---

## 5. Common mistakes

- **Treating "multi-tenant" as "SSO works."** A shared cluster with
  one SSO and no per-tenant quota / storage boundary is a
  single-tenant cluster with multiple logins.
- **Inventing a new abstraction.** The schedulers already have
  association / namespace / project primitives. Learners who invent
  a "Group" that wraps them pay the design tax without the benefit.
- **Full-isolation promise on a shared RDMA fabric.** The fabric is
  a shared trust domain. Say so, and name the compensating control
  (who can schedule, not who can route). Lying about this is a
  security review failure.
- **Omitting cost attribution.** Without per-tenant GPU-hours and
  dollar cost, finance has no view, and the quota policy has no
  feedback loop.
- **No opt-in sharing path.** Every real platform ends up needing a
  "common datasets" directory. Either design it in (manifest,
  provenance, OWASP ML / ATLAS risk notes) or it will emerge
  unmanaged.
- **Missing the three governance anchors.** OWASP ML Top 10, MITRE
  ATLAS, and NIST AI RMF are the frames your security team will
  review against. Not referencing them means re-doing the review.
- **Preemption contract that kills interactive jobs.** Interactive
  tier must be bounded and non-preemptable; otherwise `mod-104`
  ex-05's "trust failure" manifests here.
- **No roll-out plan.** A design that goes to prod in one step
  cannot be rolled back. Phases with exit criteria are the
  minimum viable plan.

---

## 6. References

Standards and governance (primary):

- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>
- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>

Scheduler and orchestration (primary):

- SchedMD, SLURM accounting and associations — <https://slurm.schedmd.com/accounting.html>
- SchedMD, SLURM QoS — <https://slurm.schedmd.com/qos.html>
- SchedMD, `sreport(1)` — <https://slurm.schedmd.com/sreport.html>
- Kubernetes namespaces — <https://kubernetes.io/docs/concepts/overview/working-with-objects/namespaces/>
- Kubernetes NetworkPolicy — <https://kubernetes.io/docs/concepts/services-networking/network-policies/>
- Kueue `ClusterQueue` — <https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/>
- Kueue `WorkloadPriorityClass` — <https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/>

Data path and fabric (primary):

- NVIDIA DCGM — <https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/index.html>
- NVIDIA NCCL (fabric tuning references) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
- POSIX ACL manpage — <https://man7.org/linux/man-pages/man5/acl.5.html>
- Amazon S3 Object Lock — <https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html>

Cross-references inside this track:

- `mod-104` exercise-05 — quota, preemption, fair-share policy.
- `mod-105` exercise-01 — fabric teardown.
- `mod-105` exercise-03 — InfiniBand / RoCEv2 PFC tuning.
- `mod-105` exercise-05 — hot-tier and S3 staging.
- `mod-108` exercise-04 — reproducibility bundle (manifest).
- `mod-109` exercise-02 — GPU-hours → dollars.

[^owasp-ml]: OWASP ML Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
[^atlas]: MITRE ATLAS — <https://atlas.mitre.org/>
[^nist-rmf]: NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
[^slurm-acct]: SchedMD, accounting and associations — <https://slurm.schedmd.com/accounting.html>
[^slurm-qos]: SchedMD, QoS — <https://slurm.schedmd.com/qos.html>
[^slurm-sreport]: SchedMD, `sreport(1)` — <https://slurm.schedmd.com/sreport.html>
[^k8s-ns]: Kubernetes namespaces — <https://kubernetes.io/docs/concepts/overview/working-with-objects/namespaces/>
[^k8s-netpol]: Kubernetes NetworkPolicy — <https://kubernetes.io/docs/concepts/services-networking/network-policies/>
[^kueue-cq]: Kueue `ClusterQueue` — <https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/>
[^kueue-prio]: Kueue `WorkloadPriorityClass` — <https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/>
[^nccl]: NVIDIA NCCL — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
[^posix-acls]: `acl(5)` — <https://man7.org/linux/man-pages/man5/acl.5.html>
