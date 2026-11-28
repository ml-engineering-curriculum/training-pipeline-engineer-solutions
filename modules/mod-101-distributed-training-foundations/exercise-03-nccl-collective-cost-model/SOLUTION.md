# exercise-03 — NCCL Collective Cost Model — Solution

## 1. Solution overview

The exercise asks the learner to build a first-order cost model for NCCL's
collective operations — enough to answer questions like "how long should a
1 GiB all-reduce take across 32 GPUs?" and "why does doubling the world size
*not* double the all-reduce time?"

The model is the classical (α, β) latency-bandwidth model from the MPI
collectives literature,[^thakur] specialized to the ring and tree algorithms
that NCCL actually implements.[^nccl-ug][^nccl-collectives] All formulas
below are stated in symbols; concrete bandwidth numbers must come from a
`nccl-tests` run on the target cluster, not from guesswork.

## 2. Implementation

The subsections below implement the cost model: the (α, β, n, P) form, the
ring and tree all-reduce specializations, the other collectives, and a worked
example tying the formulas back to parallelism-shape decisions.

### 2.1 The (α, β, n, P) model

For a collective on `n` bytes over `P` ranks, model the time as:

```
T(n, P) = α · L(P)  +  β · B(n, P)
```

- `α` — per-hop (or per-step) latency; dominated by link-level RTT and
  kernel-launch overhead. Independent of `n`.
- `β` — inverse bandwidth of the slowest link on the path; seconds per byte.
- `L(P)` — number of latency-bound steps the algorithm takes.
- `B(n, P)` — bytes that must traverse the slowest link on the critical
  path.

NCCL treats `α` and `β` as per-link; the wall-clock is the max over the
ring/tree steps, not the sum over ranks.

### 2.2 Ring all-reduce (NCCL's default for large messages)

NCCL's ring all-reduce is a reduce-scatter followed by an all-gather around
the same ring,[^nccl-collectives][^baidu-ring] so for a message of `n` bytes
divided into `P` chunks of size `n / P`:

- Reduce-scatter: `P − 1` steps, each rank sends one `n/P` chunk.
- All-gather: `P − 1` steps, each rank sends one `n/P` chunk.
- Total: `2(P − 1)` steps.

Critical-path bytes per link:

```
B_allreduce_ring(n, P) = 2 · (P − 1) / P · n
```

Latency term:

```
L_allreduce_ring(P) = 2 · (P − 1)
```

Two useful takeaways fall out of this:

- **Per-link bandwidth is independent of P in the limit.** As `P → ∞`,
  `2(P − 1)/P → 2`. The all-reduce becomes bandwidth-bound at 2n bytes per
  link; this is why NCCL's bandwidth plateau at large world size is ~½ of
  the per-link bandwidth — the famous "algorithmic bandwidth" of all-reduce
  is at best `B_link / 2` (bus bandwidth) or stated per rank, `B_link`.
  [^nccl-perf]
- **Latency grows linearly in P.** The ring has `2(P-1)` steps; small-message
  all-reduce is latency-dominated, which is where NCCL switches to a
  **tree** algorithm.[^nccl-collectives]

### 2.3 Tree all-reduce (small messages)

For small `n`, NCCL uses a double binary tree. The critical path has
`O(log P)` latency-bound steps and traverses the entire message:

```
B_allreduce_tree(n, P) ≈ 2 · n          (reduce up, broadcast down)
L_allreduce_tree(P)    ≈ 2 · log2(P)
```

The crossover point between tree and ring depends on `α` and `β` and the
cluster's `n` sweet spot; NCCL picks it at runtime based on tuning
tables.[^nccl-ug]

### 2.4 Other collectives

Using the same model:

| Collective | Ring per-link bytes | Steps | Notes |
|---|---|---|---|
| Broadcast (ring/pipeline) | `(P − 1)/P · n` | `P − 1` + chunk pipelining | NCCL pipelines chunks so bandwidth → `B_link`.[^nccl-collectives] |
| Reduce (ring) | `(P − 1)/P · n` | `P − 1` | Same shape as broadcast in reverse. |
| All-gather (ring) | `(P − 1)/P · n` | `P − 1` | Half the all-reduce traffic. |
| Reduce-scatter (ring) | `(P − 1)/P · n` | `P − 1` | Half the all-reduce traffic. |
| All-to-all | `(P − 1)/P · n` | `P − 1` or `log P` depending on algo | NCCL supports a pairwise exchange; see [^nccl-collectives]. |

Rule of thumb that falls out of the table: **all-reduce costs twice
all-gather or reduce-scatter**. This is why FSDP (reduce-scatter + all-gather)
is not a 2× win over DDP (all-reduce) on comm alone — FSDP's traffic equals
DDP's.[^fsdp2]

### 2.5 Worked example

Compute the ring all-reduce time for `n = 1 GiB`, `P = 32` GPUs, using a
benchmarked per-link bandwidth of `B_link` = 100 GB/s (illustrative — a
learner should measure on their own cluster).

- `β = 1 / B_link = 1e-11 s/B = 10 ps/byte`
- Per-link bytes = `2 · (31 / 32) · 2^30 ≈ 2.08 GiB`
- Bandwidth-term time = `β · 2.08e9` = **~20.8 ms**
- Latency term = `2 · 31 · α`. For α ≈ 5 µs (typical intra-node NVLink
  per-step launch), that is **~310 µs**, negligible.

Prediction: ~21 ms for the ring all-reduce. A `nccl-tests all_reduce_perf -b
1G -e 1G -g 32` run should land close to this, with discrepancies pointing
to tree-vs-ring selection, chunking overhead, or mismatched link bandwidth.

### 2.6 How to use this model when picking parallelism shapes

- **DDP**: one all-reduce per bucket per step → `2 (P−1)/P · n_bucket` bytes.
- **FSDP2 per block**: one all-gather (fwd) + one all-gather (bwd recompute,
  if kept) + one reduce-scatter (bwd) → `≤ 3 · (P-1)/P · n_shard` bytes.
  With bwd reshard enabled, the recompute all-gather is avoided.[^fsdp2]
- **TP all-reduce in every linear's `g`/`f`**: the inner loop collective
  (see exercise-05). The model justifies keeping TP on NVLink.

## 3. Validation steps

1. **Run `nccl-tests`.** Clone `NVIDIA/nccl-tests`[^nccl-tests] and run
   `all_reduce_perf`, `reduce_scatter_perf`, and `all_gather_perf` at
   message sizes from 8 B to 8 GiB, sweeping `-g 1 … 8` and then across
   nodes. Compare the reported `busbw` (bus bandwidth) against the model.
2. **Fit `α` and `β`.** From the small-message regime, derive `α` as the
   zero-intercept of time vs `n`. From the large-message regime, derive
   `β = 1 / B_link`. Both should be stable across repeated runs.
3. **Confirm algorithm switch.** Set `NCCL_DEBUG=INFO` and look for lines
   like `Trees/Rings` or `Algo = ...` to see when NCCL switches between
   tree and ring.[^nccl-ug]
4. **Sanity check the all-reduce = 2 × all-gather identity.** Benchmarks
   should show the ratio holding up to constant factors; large deviations
   mean one of the collectives is latency-bound and you need a smaller
   message size.
5. **Cross-check in a real DDP step.** Use `torch.profiler` with
   `activities=[CPU, CUDA]` to get the NCCL kernel duration, and verify the
   model predicts it to within ~20 %.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| (α, β) model | Learner writes `T = α L(P) + β B(n, P)` or an algebraic equivalent. | 1 |
| Ring formulas | Correct `2(P-1)/P · n` for all-reduce; `(P-1)/P · n` for gather/scatter. | 2 |
| Tree regime | Mentions logarithmic latency for small messages. | 1 |
| Algorithmic bandwidth cap | States that ring all-reduce bandwidth → `B_link / 2` bus, or `B_link` per-rank. | 1 |
| 2× identity | Notes all-reduce = 2 · all-gather (= 2 · reduce-scatter) in traffic. | 1 |
| Worked example | Numerical answer within 2× of a real `nccl-tests` run, with method shown. | 2 |
| Validation plan | References `nccl-tests` and/or `NCCL_DEBUG=INFO` for empirical check. | 1 |
| Design implication | Connects the model to at least one parallelism choice (e.g., keep TP on NVLink). | 1 |

Pass ≥ 7/10; distinction = 10/10.

## 5. Common mistakes

- **Treating all-reduce as "one message of size n crossing the slowest link
  once."** The correct per-link traffic is `2(P-1)/P · n`, not `n`.
- **Assuming NCCL always uses ring.** NCCL picks tree for small messages;
  a model that predicts ring time at `n = 1 KiB` will overestimate by orders
  of magnitude at large `P`.[^nccl-collectives]
- **Comparing wall-clock across heterogeneous links without accounting for
  the slowest hop.** Inter-node runs are bottlenecked by the IB / RoCE
  link, not by NVLink; use the slower `β`.
- **Confusing bus bandwidth vs algorithmic bandwidth.** `nccl-tests`
  reports both. `busbw` is the hardware-level per-link bandwidth;
  `algbw = n / T` is the user-visible throughput. They differ by the ring
  factor.[^nccl-perf]
- **Ignoring kernel-launch overhead.** For messages below ~1 MiB,
  per-collective launch latency dominates. The remedy is bucketing (DDP) or
  fusion (FSDP's `backward_prefetch`), not a bigger fabric.
- **Expecting FSDP to be cheaper than DDP on comm.** Same total bytes
  (reduce-scatter + all-gather = 1× all-reduce); the model is clear about
  this.

## 6. References

- NCCL User Guide — authoritative description of collectives, ring/tree
  selection, chunking, and tuning environment variables.[^nccl-ug]
- NCCL Collectives reference (API docs).[^nccl-collectives]
- NCCL Performance page — defines `busbw` vs `algbw`.[^nccl-perf]
- `NVIDIA/nccl-tests` — the standard benchmark harness.[^nccl-tests]
- Thakur et al., *Optimization of Collective Communication Operations in
  MPICH*, 2005 — origin of the (α, β) model used here.[^thakur]
- Baidu / Patarasuk & Yuan, *Bandwidth-Optimal Ring All-Reduce*, 2009 — the
  ring algorithm's optimality proof.[^baidu-ring]

[^nccl-ug]: NVIDIA NCCL User Guide — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html
[^nccl-collectives]: NCCL Collectives — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html
[^nccl-perf]: NCCL Performance — https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/performance.html
[^nccl-tests]: NVIDIA, `nccl-tests` — https://github.com/NVIDIA/nccl-tests
[^thakur]: Thakur, Rabenseifner, Gropp, "Optimization of Collective Communication Operations in MPICH", IJHPCA 2005 — https://www.mcs.anl.gov/~thakur/papers/ijhpca-coll.pdf
[^baidu-ring]: Patarasuk and Yuan, "Bandwidth Optimal All-Reduce Algorithms for Clusters of Workstations", JPDC 2009 — https://doi.org/10.1016/j.jpdc.2008.09.002
[^fsdp2]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
