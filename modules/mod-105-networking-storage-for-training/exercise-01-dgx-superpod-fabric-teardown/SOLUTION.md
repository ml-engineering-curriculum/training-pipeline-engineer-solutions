# exercise-01 — DGX SuperPOD Fabric Teardown — Solution

A teardown exercise that asks the learner to read the NVIDIA DGX SuperPOD
reference architecture and reconstruct, from first principles, *why* the
fabric is wired the way it is: what every network actually carries, how the
rails line up with the GPUs inside a node, and where the cost / failure
boundaries fall.

The deliverable is a short annotated diagram plus a written walkthrough.
This is a **design / reading** exercise, not a build exercise — the point is
that a learner can look at a rack elevation and a switch count and recover
the intent, not that they stand up a fabric.

---

## 1. Solution overview

The reference answer separates the fabric into **four physically distinct
networks**, each with a single job, and shows why collapsing any two of them
is almost always a mistake:

1. **Compute fabric** — GPU-to-GPU RDMA for collectives (the one people
   mean when they say "the IB fabric").
2. **Storage fabric** — GPU-to-storage RDMA (GPUDirect Storage reads /
   checkpoint writes), kept separate so a hot shard scan does not collide
   with an all-reduce.
3. **In-band management / Ethernet** — host OS traffic, image pulls, SSH,
   scheduler control plane.
4. **Out-of-band (BMC) management** — IPMI / Redfish to the baseboard
   controllers; must stay up when the host is down.

The second idea the teardown must produce is the **rail-aligned** topology
of the compute fabric: each GPU inside a node is pinned to its own HCA /
NIC and its own leaf-switch port, so a ring-order collective at scale uses
the same rail (GPU 0 → rail-0 switch → GPU 0 of the next node, GPU 1 →
rail-1 switch → GPU 1 of the next node, ...). The rails are
cross-stitched only at the spine layer. This is the design choice that
makes NCCL's ring and tree algorithms land on short, uncongested paths.

All factual claims below come from the current NVIDIA DGX SuperPOD and
DGX BasePOD reference architecture documents.[^superpod-ra][^superpod-h100]
[^superpod-gh200] Where a specific number (port count, HCA count, cable
plan) depends on the exact SuperPOD generation, the solution cites the
reference architecture by name and version.

---

## 2. Implementation

### 2.1 The four networks, by job

Build a table like the following in your teardown. The point is that each
row has a *different* traffic pattern, *different* failure mode, and
*different* SLO — and therefore must be a *different* network:

| Network | Primary traffic | Transport | Why it is separate |
|---|---|---|---|
| Compute fabric | NCCL all-reduce / all-gather / reduce-scatter between GPU buffers | RDMA (InfiniBand on SuperPOD, or RoCEv2 if the design calls it out) | Micro-bursts fill every link during a step; mixing storage I/O here would push tail latency into the critical path. |
| Storage fabric | GPUDirect Storage reads from the parallel filesystem; checkpoint writes | RDMA | Checkpoint writes are long, bulk flows. Co-located with collectives, they would poison PFC / congestion state for everyone. |
| In-band Ethernet | Host OS, scheduler (Slurm / Kubernetes), container image pulls, monitoring exporters, user SSH | TCP/IP over Ethernet | Shares a MAC-visible layer-2 with the rest of the DC; cannot be allowed near the lossless RDMA fabrics. |
| Out-of-band (BMC) | IPMI / Redfish, serial console, chassis power/thermal | TCP/IP over Ethernet, physically separate switches | Must survive host OS crash, hypervisor rollback, firmware update. The whole *point* is that it is untouchable from the compute plane. |

Learners should also note, in prose, that the DGX SuperPOD reference
architecture explicitly recommends this separation and provides a
reference port count per DGX node for each role.[^superpod-ra] A teardown
that says "one big Ethernet carries everything" has missed the design.

### 2.2 Rail-aligned compute fabric

The compute fabric is the one that most needs the annotated diagram. The
teardown should show, at minimum:

- **Inside the node.** 8 GPUs on an NVLink / NVSwitch domain; each GPU is
  paired with one compute HCA (ConnectX-class), via its own PCIe root
  complex / switch. This pairing is what the NVIDIA docs call a "rail." On
  DGX H100 class nodes there are 8 compute HCAs, one per GPU, in addition
  to the storage HCAs.[^superpod-h100]
- **Leaf tier.** Each GPU-k HCA from every node goes into the **rail-k**
  leaf switch — not an arbitrary leaf switch. So leaf switch 0 is the
  "GPU 0" switch, leaf switch 1 is the "GPU 1" switch, etc.
- **Spine tier.** The leaves of different rails are cross-connected at the
  spine so inter-rail traffic has a path, but the common case (ring and
  tree collectives on a single communicator) stays within a rail.
- **Cable plan.** Fat-tree (or dragonfly, on GH200-class SuperPODs) with
  full bisection at the intended scale; counts and oversubscription ratios
  are given per reference architecture.[^superpod-gh200]

A teardown diagram that merges the rails into one undifferentiated leaf
layer **loses the main property the fabric was designed for.** Make this
explicit when grading.

### 2.3 Why rail alignment, in one paragraph each

The teardown should name all three of these reasons:

- **NCCL wins.** NCCL's ring and tree algorithms allocate per-channel
  traffic along the "same GPU index across nodes" axis. If GPU-0 on every
  node is physically one hop from GPU-0 on every other node (via its rail
  leaf), the ring is a straight line across the leaf switch, not a tour of
  the spine. Latency and effective bandwidth both improve. The NCCL User
  Guide's description of multi-rail and the `NCCL_IB_HCA` configuration
  variable is the authoritative reference.[^nccl-ug][^nccl-env]
- **Blast radius is predictable.** A rail-k leaf outage degrades one GPU
  per node — collectives on that rail degrade; the other rails keep
  running. On a non-rail-aligned fabric, a single leaf outage silently
  degrades a random subset of GPUs across the pod and is much harder to
  reason about from the job's perspective.
- **The HCA is already on the right PCIe root.** Each GPU and its paired
  HCA sit under the same PCIe root complex on the DGX baseboard, so
  GPUDirect RDMA traffic between GPU and NIC never has to cross the CPU
  socket boundary. This is a hardware precondition for GPUDirect RDMA;
  violating it costs memory bandwidth and burns host CPU cycles on
  copies.[^gdr]

### 2.4 Storage fabric, separately

The storage fabric exists so that:

- GPUDirect Storage (GDS) reads from the parallel filesystem can bypass
  the host bounce buffer and land directly in GPU memory.[^gds-docs]
- Checkpoint writes — which on a large job are *bursty gigabytes-per-rank*
  — do not interleave with per-step collectives.

On DGX SuperPOD, storage HCAs live on separate ports from the compute
HCAs and connect to a separate set of storage leaves provided by the
filesystem vendor (DDN, VAST, WekaIO, etc., per the reference
architecture).[^superpod-storage] The teardown should mark these as a
distinct colour in the diagram and note which filesystem vendor is
assumed; a run that "uses the compute fabric for storage" is either a
non-SuperPOD topology (which should be stated) or a misreading of the
reference architecture.

### 2.5 In-band and out-of-band management

Keep these short in the teardown; they are included so the learner shows
they *didn't forget*:

- **In-band Ethernet.** Each node has one or two Ethernet NICs on the
  shared datacentre fabric. Carries scheduler traffic, image pulls, DNS,
  NTP, monitoring. Standard 100/200/400 GbE per the reference
  architecture.[^superpod-mgmt]
- **Out-of-band BMC.** Physically distinct 1/10 GbE to each node's BMC.
  Powers, resets, consoles the box. Must be reachable when the host OS is
  dead; typically on a different VLAN, different switch fabric, and
  different credential set. Its traffic never touches the compute or
  storage fabrics.

### 2.6 What the teardown must *not* hand-wave

Three things that frequently appear in student teardowns as a single box
labelled "network" and should be called out explicitly:

- Which **PCIe generation** the HCAs sit on, and the resulting line-rate
  ceiling per HCA. The compute fabric's advertised bandwidth is only
  achievable if the HCA has enough PCIe lanes; the reference architecture
  is explicit about the required slot.[^superpod-h100]
- Which **congestion control** the fabric uses — subnet management +
  Adaptive Routing on InfiniBand; PFC + DCQCN on RoCEv2 if the design
  substitutes an Ethernet-based build. See exercise-03 for the matched
  measurement.
- How **subnet management** is run (the IB subnet manager, SM) and how it
  fails over. The SM is the control plane of an IB SuperPOD; students
  often draw the data plane and forget it.[^nccl-ib]

---

## 3. Validation steps

1. **Count the HCAs per node from the diagram, not from memory.** The
   teardown must reproduce the per-node count — compute HCAs, storage
   HCAs, management NICs, BMC port — matching the referenced DGX node
   model. A node with "one NIC" means the learner is working from a
   generic server reference, not a DGX.[^superpod-h100][^superpod-gh200]
2. **Trace one collective end-to-end.** Pick GPU 3 on node A → GPU 3 on
   node B; follow the physical path in the diagram. It should be:
   GPU 3 → paired HCA 3 → rail-3 leaf → (spine only if inter-rail) →
   rail-3 leaf → HCA 3 → GPU 3. If the path crosses an Ethernet switch,
   the diagram is wrong.
3. **Trace one storage read end-to-end.** GPU 0 → GDS → storage HCA →
   storage leaf → filesystem gateway. It must not share a leaf switch
   with the compute fabric.
4. **Trace one SSH session end-to-end.** User → jump host → in-band
   Ethernet → node host OS. It must not land anywhere near the IB /
   storage fabric.
5. **Pull out the subnet manager story.** The learner must be able to
   name which host(s) run the SM, how it fails over, and what the
   failure mode looks like on the job (new communicator creation
   stalls; established communicators keep running).[^nccl-ib]
6. **Name the oversubscription ratio.** The teardown should state the
   leaf-to-spine oversubscription (often 1:1 full bisection in a
   SuperPOD, lower in a BasePOD) with the reference architecture
   citation.[^superpod-ra]

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Four-network separation | Treats "the network" as one thing | Names all four networks and their jobs | Explains *why* collapsing any two is a mistake, with a concrete failure mode |
| Rail alignment | Draws a single leaf layer without rails | Shows rail-k leaves and the GPU-k → HCA-k → leaf-k pairing | Also ties rail alignment to NCCL ring order *and* PCIe root locality |
| GPUDirect path | Doesn't mention GDS / GPUDirect RDMA | Mentions that storage reads land directly in GPU memory | Ties the path to `NCCL_IB_HCA` / `NCCL_IB_GID_INDEX` and GDS requirements |
| Management planes | Omits BMC or in-band | Draws both and keeps them physically separate | Explains the SM / BMC failure independence requirements |
| Oversubscription | Not mentioned | States leaf-to-spine ratio | States ratio *and* ties it to the scale the pod is designed for |
| Citations | Generic sources | Reference architecture cited | RA cited *and* version / generation pinned |

Pass bar: ≥ 8 / 12, with no 0 in "Four-network separation" or "Rail
alignment".

---

## 5. Common mistakes

- **Collapsing compute and storage onto one fabric.** The SuperPOD
  reference architecture explicitly keeps them separate so that
  checkpoint and dataset flows do not share PFC / congestion state with
  collectives. A teardown that merges them has described a cheaper
  build, not the reference.
- **Drawing one leaf switch instead of per-rail leaves.** This is the
  single most common error and it hides the whole point of the design.
- **Forgetting the BMC network.** Students who skip out-of-band
  management often also do not know how a node is power-cycled after a
  host hang. The teardown is incomplete without it.
- **Guessing HCA counts.** The HCA count per node is **not** interpretive
  — it is specified by the reference architecture for the DGX model.
  Cite the RA; do not infer from memory.
- **Treating the subnet manager as "something InfiniBand just does."**
  The SM is a host process with failover semantics and a defined failure
  mode; any teardown aimed at a production platform must account for
  where it runs.
- **Saying "InfiniBand" when you mean "RoCEv2."** DGX SuperPOD is spec'd
  on InfiniBand; some DGX BasePODs and third-party reference designs use
  RoCEv2 instead. They are different enough — congestion control, flow
  control, management plane — that labelling them interchangeably
  undermines everything downstream (see exercise-03).

---

## 6. References

Primary — NVIDIA DGX SuperPOD / DGX BasePOD reference architectures:

- NVIDIA DGX SuperPOD Reference Architecture (landing page) — <https://docs.nvidia.com/dgx-superpod/>
- NVIDIA DGX SuperPOD with DGX H100 Systems — <https://docs.nvidia.com/https:/docs.nvidia.com/dgx-superpod/reference-architecture-dgx-h100/latest/index.html>
- NVIDIA DGX SuperPOD with DGX GH200 Systems — <https://docs.nvidia.com/dgx-superpod/reference-architecture-dgx-gh200/latest/index.html>
- NVIDIA DGX BasePOD Reference Architecture — <https://docs.nvidia.com/dgx-basepod/index.html>

Primary — NCCL and GPUDirect:

- NVIDIA NCCL User Guide — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
- NCCL environment variables (incl. `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`, `NCCL_SOCKET_IFNAME`) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- NVIDIA GPUDirect RDMA — <https://docs.nvidia.com/cuda/gpudirect-rdma/index.html>
- NVIDIA GPUDirect Storage overview — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>

Governance / risk anchors to cite in the teardown's operational-risk
section (the four networks are also four failure domains):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (Use the `Map` and `Measure` functions to document who owns each
  network, how outages are detected, and how training jobs degrade.)
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (A flat management network that reaches the BMC fabric is an
  authorization boundary violation; the teardown's network separation is
  also a security property.)
- MITRE ATLAS — <https://atlas.mitre.org/>
  (Adversary access to the management or storage fabric is on-path to
  the training pipeline; the teardown should name which fabric an
  adversary would have to compromise to tamper with a checkpoint.)

[^superpod-ra]: NVIDIA DGX SuperPOD Reference Architecture — <https://docs.nvidia.com/dgx-superpod/>
[^superpod-h100]: NVIDIA DGX SuperPOD with DGX H100 Reference Architecture — <https://docs.nvidia.com/dgx-superpod/reference-architecture-dgx-h100/latest/index.html>
[^superpod-gh200]: NVIDIA DGX SuperPOD with DGX GH200 Reference Architecture — <https://docs.nvidia.com/dgx-superpod/reference-architecture-dgx-gh200/latest/index.html>
[^superpod-storage]: Storage subsystem section of the DGX SuperPOD RA (vendor-specific chapters for DDN, VAST, WekaIO, NetApp) — <https://docs.nvidia.com/dgx-superpod/>
[^superpod-mgmt]: Management-network chapter of the DGX SuperPOD RA — <https://docs.nvidia.com/dgx-superpod/>
[^nccl-ug]: NVIDIA NCCL User Guide — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
[^nccl-env]: NCCL environment variables — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
[^nccl-ib]: NCCL InfiniBand transport notes — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html>
[^gdr]: NVIDIA GPUDirect RDMA documentation — <https://docs.nvidia.com/cuda/gpudirect-rdma/index.html>
[^gds-docs]: NVIDIA GPUDirect Storage overview — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>
