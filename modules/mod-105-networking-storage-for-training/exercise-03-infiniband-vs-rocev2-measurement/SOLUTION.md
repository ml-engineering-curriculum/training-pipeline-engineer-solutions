# exercise-03 — InfiniBand vs. RoCEv2 Measurement — Solution

A measurement exercise that asks the learner to compare an InfiniBand
fabric against a RoCEv2 (RDMA over Converged Ethernet, version 2) fabric
carrying the *same* training collectives, and to produce a defensible
recommendation.

The deliverable is a short written comparison with a matched-runs table,
a per-fabric configuration appendix, and a scale-conditional
recommendation. This exercise is a sibling of exercise-01 (teardown) and
exercise-02 (tuning drill); use the drill harness from exercise-02 to
collect the numbers.

All transport-level claims below are tied to IBTA, IETF, and IEEE
standards; vendor-specific claims are tied to NVIDIA networking
documentation.[^ibta][^rocev2-annex][^rfc5040][^dcqcn][^pfc]

---

## 1. Solution overview

InfiniBand and RoCEv2 both expose RDMA verbs, and both run NCCL happily.
They differ in **where the lossless property comes from** and **who owns
the control plane**. The exercise is designed to make those differences
measurable rather than theoretical:

- **InfiniBand (IB)** is a single standard — link, transport, and
  management — defined by the InfiniBand Trade Association (IBTA).
  Losslessness is a property of the credit-based link layer; the
  management plane is a subnet manager (SM) that owns routing, service
  levels, and partition keys.[^ibta]
- **RoCEv2** is RDMA verbs encapsulated in **UDP over IP over Ethernet**
  (UDP dest port 4791), defined in the IBTA RoCE Annex.[^rocev2-annex]
  Losslessness is **not inherent** — it must be engineered on the
  Ethernet underlay with IEEE 802.1Qbb Priority Flow Control (PFC),
  typically paired with DCQCN (DC Quantized Congestion Notification) or
  an equivalent RoCE congestion control profile so that explicit
  congestion notification (ECN) throttles senders *before* PFC pause
  frames build up.[^pfc][^dcqcn][^ecn-rfc3168]

The correct output of the exercise is **not** a winner. It is a matched
table, a clearly stated set of operational trade-offs, and a decision
rule the learner's team can apply to new clusters.

---

## 2. Implementation

### 2.1 Matched-run design

The two fabrics must be measured under the same training workload at the
same scale. Fix everything that is not the fabric:

| Dimension | Pinned value | Why pin it |
|---|---|---|
| Hardware | Same GPU model, same per-node GPU count, same HCA/NIC model pair | Removes "different hardware" as an explanation for any gap |
| GPU count | Same per fabric (e.g., 16 nodes × 8 GPUs = 128 ranks) | Collective time scales with world size |
| NCCL version | Identical across both runs | Tuning tables and defaults change between versions |
| Collective | `all_reduce`, matched via `nccl-tests` from exercise-02 | Same algorithm and protocol knobs applied |
| Message sizes | Small (16 KiB), medium (16 MiB), large (1 GiB), very-large (8 GiB) | Covers latency, crossover, and bandwidth regimes |
| Protocol / Algo | `NCCL_PROTO=Simple`, `NCCL_ALGO=Ring` for the large-message run; leave auto for the full sweep | Algorithm differences on each fabric are a separate axis |
| Warm-up / iters | `-w 20 -n 100` | Steady-state regime, not startup |

Where the two fabrics **cannot** be matched (e.g., SHARP exists only on
IB with Quantum-class switches; CollNet only engages where SHARP is
available), document the asymmetry rather than hiding it.[^nccl-ug]

### 2.2 Per-fabric configuration (minimum spec)

**Fabric A — InfiniBand**

- HCA class: ConnectX (NDR / HDR / EDR, as the test fabric runs).
- Subnet manager: one host running `opensm` (or NVIDIA UFM), with
  failover peer; confirm the SM election with `sminfo` /
  `ibstat`.[^opensm]
- Routing: SM-managed; service level and partition keys untouched for
  the test.
- NCCL: `NCCL_IB_HCA=mlx5_0,mlx5_1,...` listing the per-rail HCAs;
  `NCCL_IB_GID_INDEX` **unset** (default handling on IB).[^nccl-env]
- SHARP (if present): leave at NCCL default — if the SM has SHARP
  enabled, NCCL will discover and may use `CollNet`; the run report must
  record whether it did.[^nccl-ug]

**Fabric B — RoCEv2 on lossless Ethernet**

- NIC class: ConnectX / equivalent, same generation as fabric A.
- Underlay: Ethernet with PFC enabled on the RoCE priority (typical
  deployment: priority 3 for RoCE, PFC enabled only on that priority),
  ECN enabled end-to-end, DCQCN or equivalent RoCE CC profile enabled on
  the NICs. Document which priority carries RoCE and which carries
  non-RDMA traffic; mixing them on one priority is the single biggest
  source of PFC storms.[^pfc][^dcqcn]
- Routing: standard IP + ECMP; verify RoCE UDP flows hash on the
  five-tuple so a single flow does not polarise to one path.
- NCCL: `NCCL_IB_HCA=mlx5_0,...` restricted to the RoCE NICs.
  `NCCL_IB_GID_INDEX` must be set to the GID that corresponds to the
  **routed RoCEv2 GID** (not the link-local one); the exact index is
  reported by `show_gids`. Getting this wrong produces either a fall
  back to TCP or a hard connection failure.[^nccl-env][^nccl-ib]
- Optional: `NCCL_IB_TC` to set the DSCP that the Ethernet underlay uses
  to map to the RoCE priority queue.[^nccl-env]

### 2.3 Metrics to report

Pre-register these before the runs start — adding metrics after seeing
results is forbidden:

1. **`busbw` by message size.** Same curve as the baseline sweep from
   exercise-02, one curve per fabric. This is the headline.
2. **Latency floor.** Smallest-message `time(us)`; this is the (α) in
   the (α, β) cost model (see mod-101 exercise-03). On a matched
   generation, IB usually has the lower α; the RoCEv2 α rises if PFC
   makes the slowest-path transit variable.[^rocev2-annex]
3. **Tail latency in production-like load.** Run two concurrent jobs
   (`nccl-tests` + a background large-message `all_reduce_perf`) on each
   fabric. Record the P50 and P99 completion time of the foreground
   small-message job. This is where RoCEv2 under-engineered PFC
   typically shows up.
4. **Error and retransmit counters.** For IB: `ibqueryerrors` /
   `perfquery` counters (`SymbolErrorCounter`, `LinkErrorRecoveryCounter`,
   etc.).[^ibtools] For RoCE, split the counters into two groups so a
   working DCQCN fabric is not mistaken for a broken one:
   - **Hard errors / retransmits (must be zero or stable during the
     run):** `out_of_sequence`, `qp_rnr_retries`, and any CRC / symbol-
     error counter exposed by the NIC or switch. Non-zero deltas here
     mean the fabric is dropping or corrupting frames and the
     comparison is invalid.
   - **Congestion-control activity (expected to move under load, not
     an error):** `ecn_marked_packets` and the `rx_pause` / `tx_pause`
     pair. ECN marking is the normal feedback path DCQCN uses to
     throttle senders, so a correctly operating lossless RoCEv2 fabric
     *will* increment `ecn_marked_packets` during the background-load
     measurement.[^dcqcn] Record the rate; treat it as a fault signal
     only if PFC pauses persist at the switch queue level (a
     "storm" — see validation §3.3) or if `ecn_marked_packets` is zero
     on a fabric that is also dropping throughput, which usually
     indicates ECN is not actually configured end-to-end.
5. **Operability notes (qualitative).** How many knobs each fabric
   requires to come up cleanly; what the error looks like when one HCA
   fails. Record literally — no fluff.

### 2.4 Example report (template)

```
# IB vs. RoCEv2, matched: 16 nodes × 8 GPUs, ConnectX-<gen>, NCCL <ver>

Size           IB busbw (GB/s)   RoCEv2 busbw (GB/s)   Δ
16 KiB         <fill>            <fill>                <fill>
16 MiB         <fill>            <fill>                <fill>
1 GiB          <fill>            <fill>                <fill>
8 GiB          <fill>            <fill>                <fill>

Latency floor  <fill> µs          <fill> µs

P99 under bg   <fill>             <fill>

Error counters <clean/dirty>      <clean/dirty>
```

> Do not publish synthetic numbers. Placeholder cells read as
> "measurement still owed."

### 2.5 Decision rule

Interpret the completed table, **in order**:

1. **Are both fabrics clean?** "Clean" means the hard-error counters
   from §2.3 (`SymbolErrorCounter` / `LinkErrorRecoveryCounter` on IB;
   `out_of_sequence` / `qp_rnr_retries` / CRC on RoCE) have zero or
   stable deltas across the measurement window. Congestion-control
   activity — ECN marks, bounded PFC pauses within the configured
   threshold — is *expected* on a correctly tuned RoCEv2 fabric under
   load and does not fail this check.[^dcqcn] What does fail it: a PFC
   pause storm (persistent pauses at switch queue level), or
   `ecn_marked_packets` climbing with throughput visibly collapsing,
   which indicates the CC loop is not actually throttling the senders.
2. **Does the small-message latency gap matter for the workload?** For
   training workloads dominated by large collectives (dense foundation
   model training), the small-message regime is almost irrelevant. For
   latency-bound workloads (tiny-tensor pipeline-parallel stages,
   distributed reinforcement learning) the latency floor dominates.
3. **What is the operational cost at your scale?** IB brings a subnet
   manager (one more thing to run, failover, monitor) and vendor
   coupling at the switch tier. RoCEv2 sits on commodity Ethernet, which
   is familiar — but *correctly tuned* RoCEv2 at scale is a
   buffers-and-queues engineering project in its own right; a badly
   tuned PFC domain is worse than a vanilla IB fabric.[^pfc]
4. **What does the fleet look like?** A fleet that is 95 % Ethernet
   already has operational muscle memory on Ethernet. A greenfield AI
   buildout can pick either.

The right answer is of the form **"(fabric, scale, workload)"** with a
named failure mode on the loser side. "IB is better" is **not** a
passing answer.

---

## 3. Validation steps

1. **Replay both baselines.** Run the sweep twice on each fabric. Both
   curves must agree within a few percent. Divergence means ambient
   traffic is polluting the measurement.
2. **Cross-check the fabric is the fabric you think it is.** `ibstat` /
   `show_gids` should confirm IB mode and link speed on fabric A, and
   RoCEv2 GID presence on fabric B. If `show_gids` lists only
   RoCEv1-style GIDs, the run is on the wrong RoCE version.[^show-gids]
2. **Confirm no fallback.** Look for `NCCL INFO ... [send] via NET/IB`
   (or equivalent). If NCCL logs `NET/Socket`, RDMA failed and the run
   is TCP — not a fair test of either fabric.
3. **Watch PFC on fabric B.** Enable PFC counter polling during the
   RoCE run. A PFC pause surge during the measurement window
   invalidates the latency floor claim; a PFC pause *storm* means the
   test was never actually running lossless RoCE. Either fix it or
   mark the run invalid.[^pfc]
4. **Error counters at start and end.** Snapshot IB counters
   (`perfquery -a`) before and after each run; deltas must be zero (or
   stable). Same for RoCE NIC and switch counters.
5. **Repeat at a different scale.** Even 2 × the world size changes
   which regime dominates; a recommendation that holds only at one
   scale is not a recommendation, it is a data point.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Matched runs | Different hardware or different NCCL versions | Hardware, NCCL version, GPU count, collective, message sizes all matched | Also matched protocol/algo override, warm-up, measurement window |
| Fabric correctly configured | RoCE run on wrong GID index, or PFC off | Both fabrics confirmed with `ibstat` / `show_gids` and NCCL log | Also includes `NCCL_IB_TC` DSCP mapping and PFC priority call-out |
| Metrics pre-registered | Added rows after seeing results | 5 metrics defined up front | 5 metrics *and* tail latency measured under background load |
| Counter hygiene | Didn't check counters | `ibqueryerrors` / NIC counters snapshotted pre/post | Also records PFC pause counters time-series during the run |
| Decision rule | "IB is better" or similar | Scale- and workload-conditional recommendation | Names the failure mode on the losing side |
| Honesty | Hides asymmetries | Documents known asymmetries (SHARP, CollNet, etc.) | Says what could have changed the result |

Pass bar: ≥ 8 / 12, with no 0 in "Fabric correctly configured" or
"Decision rule."

---

## 5. Common mistakes

- **Treating RoCEv2 as "IB on Ethernet."** It is RDMA verbs over UDP
  over IP. Losslessness is an underlay engineering problem; forgetting
  PFC + ECN turns the fabric into a lossy one that silently
  retransmits.[^rocev2-annex][^pfc]
- **Comparing an untuned RoCE fabric against a tuned IB fabric.** A
  RoCE deployment without DCQCN (or an equivalent CC profile) and with
  mis-sized switch buffers will lose on tail latency for reasons that
  have nothing to do with "RoCE vs IB."[^dcqcn]
- **Measuring with a quiet fabric when production is noisy.** Tail
  latency on a lightly loaded cluster is not the number you want. The
  background-load variant of the test is the one that discriminates.
- **Forgetting to check the GID index.** On RoCEv2, the routable GID is
  usually not GID 0. Picking the wrong index gives you a working
  connection that is *not* on the routed path, so your results tell you
  nothing about the production path.[^show-gids]
- **Ignoring the subnet manager.** IB without an SM failover story is
  not a production-equivalent fabric. The SM is part of the test.
- **Over-generalising from one workload.** A dense LLM all-reduce
  profile is not a sparse MoE all-to-all profile. The RoCE / IB gap on
  one does not predict the other; the report must state which it
  measured.
- **Reporting a single number.** The answer is a **curve** (busbw vs.
  size), a **floor** (small-message µs), and a **tail** (P99 under
  background load). Reducing to one scalar hides the trade-off that is
  the whole point of the exercise.

---

## 6. References

Primary — standards and specifications:

- InfiniBand Trade Association — <https://www.infinibandta.org/ibta-specification/>
- IBTA, "Supplement to InfiniBand Architecture Specification Volume 1
  Release 1.2.1, Annex A17: RoCEv2" — <https://www.infinibandta.org/wp-content/uploads/2018/08/Annex-A17_RoCEv2_1_01_01.pdf>
- IETF RFC 5040, "A Remote Direct Memory Access Protocol Specification"
  — <https://www.rfc-editor.org/rfc/rfc5040>
- IETF RFC 3168, "The Addition of Explicit Congestion Notification
  (ECN) to IP" — <https://www.rfc-editor.org/rfc/rfc3168>
- IEEE Std 802.1Qbb — Priority-based Flow Control (PFC) — <https://standards.ieee.org/standard/802_1Qbb-2011.html>
- IEEE Std 802.1Qau — Congestion Notification — <https://standards.ieee.org/standard/802_1Qau-2010.html>
- IETF RFC 8257, "Data Center TCP (DCTCP): TCP Congestion Control for
  Data Centers" (the congestion-control concept RoCE DCQCN builds on)
  — <https://www.rfc-editor.org/rfc/rfc8257>

Primary — NVIDIA networking:

- NVIDIA NCCL User Guide — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
- NCCL environment variables (`NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`,
  `NCCL_IB_TC`, `NCCL_NET_GDR_LEVEL`) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- NVIDIA DGX SuperPOD Reference Architecture — <https://docs.nvidia.com/dgx-superpod/>
- NVIDIA MLNX_OFED documentation — <https://network.nvidia.com/products/infiniband-drivers/linux/mlnx_ofed/>
- NVIDIA DCQCN overview (Mellanox RoCE CC profile) — <https://network.nvidia.com/pdf/whitepapers/WP_Mellanox_Multi-Host_Direct_IO.pdf>

Governance / risk anchors (brief, relevant mentions in the report):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (The RoCE underlay is a governed, observable system; counter hygiene
  is a `Measure` activity. An IB SM is a governed service with its own
  failure domain that the risk framework must enumerate.)
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (A RoCE fabric that terminates on a shared Ethernet VLAN is a
  cross-tenant exposure surface; the fabric choice affects the
  authorization boundary.)
- MITRE ATLAS — <https://atlas.mitre.org/>
  (Training-time denial-of-service via PFC storm, or SM takeover, are
  realistic adversary moves; name the mitigation.)

[^ibta]: InfiniBand Trade Association specifications — <https://www.infinibandta.org/ibta-specification/>
[^rocev2-annex]: IBTA RoCEv2 Annex — <https://www.infinibandta.org/wp-content/uploads/2018/08/Annex-A17_RoCEv2_1_01_01.pdf>
[^rfc5040]: IETF RFC 5040 — RDMA Protocol — <https://www.rfc-editor.org/rfc/rfc5040>
[^pfc]: IEEE Std 802.1Qbb — Priority-based Flow Control — <https://standards.ieee.org/standard/802_1Qbb-2011.html>
[^dcqcn]: NVIDIA RoCE congestion control (DCQCN) overview — <https://network.nvidia.com/products/adapter-software/>
[^ecn-rfc3168]: IETF RFC 3168 — ECN — <https://www.rfc-editor.org/rfc/rfc3168>
[^nccl-ug]: NVIDIA NCCL User Guide — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
[^nccl-env]: NCCL environment variables — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
[^nccl-ib]: NCCL InfiniBand transport notes (communicators) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html>
[^opensm]: OpenSM / NVIDIA UFM subnet-management overview — <https://network.nvidia.com/related-docs/MLNX_OFED/MLNX_OFED_Linux_User_Manual_v5.8-3.0.7.0.pdf>
[^ibtools]: `perfquery`, `ibqueryerrors`, etc. — part of `infiniband-diags` — <https://github.com/linux-rdma/infiniband-diags>
[^show-gids]: `show_gids` is part of `rdma-core` and prints the GID table; see `rdma-core` docs — <https://github.com/linux-rdma/rdma-core>
