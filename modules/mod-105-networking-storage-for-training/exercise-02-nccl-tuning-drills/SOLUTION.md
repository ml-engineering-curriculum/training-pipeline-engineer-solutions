# exercise-02 — NCCL Tuning Drills — Solution

A hands-on exercise that asks the learner to run `nccl-tests` against a
small training cluster, interpret the results, and then **change one knob
at a time** to understand what each NCCL tuning variable actually does.

The deliverable is a short sweep report plus the SLURM / `torchrun`
scripts that produced it. This is an **implementation** exercise, so the
solution below is organised around runnable artifacts — scripts, expected
output shape, and the one-line "what changed" interpretation per knob.

All environment-variable semantics come from the NCCL User Guide and the
NCCL environment-variable reference.[^nccl-ug][^nccl-env] Benchmark
methodology comes from the `nccl-tests` README.[^nccl-tests]

---

## 1. Solution overview

The drill has four parts, each building on the last:

1. **Baseline.** Measure `all_reduce_perf`, `all_gather_perf`, and
   `reduce_scatter_perf` on the target cluster across message sizes.
   Capture `busbw` and `algbw`. This is the number every subsequent drill
   is compared against.
2. **Algorithm and protocol selection.** Vary `NCCL_ALGO` (Ring vs. Tree
   vs. CollNet, where supported) and `NCCL_PROTO` (Simple, LL, LL128) and
   see where the crossover message sizes actually sit on *this* cluster
   rather than relying on NCCL's internal tuning table.
3. **Transport knobs.** Vary `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`,
   `NCCL_SOCKET_IFNAME`, and `NCCL_P2P_DISABLE` to see what happens when
   rail selection, GID indexing, and intra-node P2P break.
4. **Buffering and concurrency.** Vary `NCCL_BUFFSIZE` and
   `NCCL_MAX_NCHANNELS` / `NCCL_MIN_NCHANNELS` to see how channel count
   and buffer sizing trade off latency against bandwidth.

The point of the drill is **not** to find a magical config. The point is
that the learner can read `NCCL_DEBUG=INFO` output, map each knob to one
observable change in the measurement, and then **leave NCCL's auto-tuner
alone unless they can show a win**.

---

## 2. Implementation

### 2.1 Pre-flight

```bash
# Clone and build nccl-tests against the same NCCL the training job uses.
git clone https://github.com/NVIDIA/nccl-tests.git
cd nccl-tests
make MPI=1 \
     NCCL_HOME=/usr/local/nccl \
     CUDA_HOME=/usr/local/cuda
```

Confirm `./build/all_reduce_perf --help` runs. Build against the **same
NCCL version** the training job links to — a drill run against a newer
NCCL than the training cluster will mis-predict which algorithm the job
actually picks.[^nccl-tests]

### 2.2 Baseline sweep (drill 1)

`run_baseline.sh`:

```bash
#!/usr/bin/env bash
# run_baseline.sh — baseline all_reduce / all_gather / reduce_scatter sweep
set -euo pipefail

export NCCL_DEBUG=INFO
# TUNING is the subsystem that emits per-collective Algo/Proto selection
# lines; without it in NCCL_DEBUG_SUBSYS the sweep cannot verify which
# algorithm NCCL actually ran. Keep the NCCL default filter
# (INIT,BOOTSTRAP,ENV) and add TUNING on top so bootstrap/env dumps are
# still available for rail- and version-pinning evidence.
export NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,ENV,TUNING
export NCCL_DEBUG_FILE=./nccl_baseline.%h.%p.log

NODES=${NODES:-2}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
WORLD=$((NODES * GPUS_PER_NODE))

# Sweep 8 B to 8 GiB; -f 2 is the "doubling" factor.
BENCH_FLAGS="-b 8 -e 8G -f 2 -g 1 -w 20 -n 100 -c 0"

for bench in all_reduce_perf all_gather_perf reduce_scatter_perf; do
  srun --ntasks="$WORLD" --ntasks-per-node="$GPUS_PER_NODE" \
       ./build/"$bench" $BENCH_FLAGS \
       | tee results_baseline_"$bench".log
done
```

Record `size`, `time(us)`, `algbw(GB/s)`, and `busbw(GB/s)` for each row.
These are the four columns the NCCL performance guide treats as the
headline metrics.[^nccl-perf]

**Expected shape.**

- Small messages (< ~64 KiB): time is dominated by per-collective
  launch latency; `busbw` far below the fabric line rate.
- Large messages (≥ ~16 MiB): `busbw` plateaus near the achievable
  per-link bandwidth. For all-reduce, `algbw ≈ busbw / 2` because the
  ring algorithm sends ~2 bytes per per-link byte.[^nccl-perf]
- Crossover: somewhere in the KiB–MiB range depending on `α` and `β`
  (see mod-101 exercise-03 for the cost model).

### 2.3 Algorithm and protocol (drill 2)

`sweep_algo.sh`:

```bash
#!/usr/bin/env bash
# sweep_algo.sh — fix message size, sweep NCCL_ALGO x NCCL_PROTO.
set -euo pipefail

export NCCL_DEBUG=INFO
# TUNING must be in NCCL_DEBUG_SUBSYS to see the per-collective
# `Algo = ... / Proto = ...` lines used to confirm the override;
# NCCL's default filter (INIT,BOOTSTRAP,ENV) drops them. Keep the
# default entries and add TUNING on top.
export NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,ENV,TUNING

SIZES=(16K 1M 128M 1G)

for sz in "${SIZES[@]}"; do
  for algo in Ring Tree; do
    for proto in Simple LL LL128; do
      echo "=== size=$sz algo=$algo proto=$proto ==="
      NCCL_ALGO="$algo" NCCL_PROTO="$proto" \
        srun ./build/all_reduce_perf -b "$sz" -e "$sz" -g 1 -w 20 -n 100 -c 0
    done
  done
done
```

What the learner should observe and record:

- **Tree wins at small sizes.** For `n` well below the crossover, `Tree`
  beats `Ring` because `2 · log2(P)` latency steps beat `2 · (P − 1)`.
- **Ring wins at large sizes.** Ring is bandwidth-optimal — this is the
  point of the (α, β) model.[^nccl-ug]
- **LL / LL128 win in the latency regime.** The "low-latency" protocols
  pack the payload into cache lines so that fewer round-trips are
  needed. They lose bandwidth for very large payloads because of the
  per-flit overhead.
- **`CollNet` is only available on fabrics with in-network aggregation**
  (NVIDIA SHARP on an IB fabric with Quantum switches). If the learner's
  cluster does not have SHARP enabled they will see "CollNet not
  available" in the debug output; that is a feature of the fabric, not
  a bug.[^nccl-ug]

Interpretation rule: **every change that improves one regime regresses
another.** The sweep should produce a plot (or table) where each knob's
win is scoped to a message-size band.

### 2.4 Transport knobs (drill 3)

The drill asks the learner to pick each of the knobs below and change
*only* that one, keeping everything else at baseline. Record the
observed `busbw` and a one-line interpretation.

| Knob | What the drill varies | What should change | What it tells you |
|---|---|---|---|
| `NCCL_IB_HCA` | Restrict to a single HCA, e.g. `NCCL_IB_HCA=mlx5_0` | Effective bandwidth drops by the number of rails you had (8 → 1) | Multi-rail is doing real work — this is the floor if a rail fails. |
| `NCCL_IB_GID_INDEX` | Wrong GID index on a RoCEv2 fabric | Connection fails or falls back to TCP | The GID index must match the routed RoCE GID; drill shows what the misconfig looks like in logs. |
| `NCCL_SOCKET_IFNAME` | Force the control plane to use the management NIC | Bootstrap slows, data-plane unaffected | The control-plane interface is separate from the data-plane transport; drill makes that observable. |
| `NCCL_P2P_DISABLE=1` | Turn off intra-node GPU P2P | Intra-node bandwidth collapses to PCIe host-staged copies | Shows how much NVLink/NVSwitch is contributing on the current node. |
| `NCCL_NET_GDR_LEVEL` | Lower the GDR level, forcing host-staged RDMA | Inter-node bandwidth drops; host CPU use rises | Shows what happens when GPUDirect RDMA is unavailable (e.g., misconfigured kernel module). |

The references for every one of these variables are the NCCL env-var
reference page and the transport-specific notes in the User Guide;
cite the specific variable, not just the guide landing page.[^nccl-env]
[^nccl-ug]

### 2.5 Buffer and concurrency knobs (drill 4)

```bash
# Varying channel count.
for nch in 2 4 8 16; do
  NCCL_MIN_NCHANNELS="$nch" NCCL_MAX_NCHANNELS="$nch" \
    srun ./build/all_reduce_perf -b 1G -e 1G -g 1 -w 20 -n 100 -c 0
done

# Varying buffer size.
for buf in 1048576 4194304 8388608 16777216; do
  NCCL_BUFFSIZE="$buf" \
    srun ./build/all_reduce_perf -b 1G -e 1G -g 1 -w 20 -n 100 -c 0
done
```

Expected readings:

- **More channels** improves large-message throughput up to the point
  where per-channel queue depth exceeds the fabric's ability to drain;
  beyond that it is pure overhead. Watch for diminishing returns, not
  monotone gains.
- **Larger buffers** help pipeline chunks on long flows but hurt
  small-message latency (bigger buffers = longer post / completion
  cycles). Changing `NCCL_BUFFSIZE` is rarely the right lever at the
  application level; it is in the drill to show *why* you should not
  move it in production without a measured win.[^nccl-ug]

### 2.6 Reading `NCCL_DEBUG=INFO`

The drill must include a worked example of reading the log. Minimum
items to pull from the log of a baseline run:

- `NCCL INFO Channel ...` lines — one per channel; confirms the channel
  count.
- `NCCL INFO Trees` / `Rings` lines — which topology NCCL built for each
  collective.
- `NCCL INFO Algo = ...` / `Proto = ...` lines (version-dependent) —
  which algorithm it actually ran at each message size. If this
  disagrees with the `NCCL_ALGO` env override, a tuning table is still
  winning. These lines come from the `TUNING` subsystem; if
  `NCCL_DEBUG_SUBSYS` is left at its default (`INIT,BOOTSTRAP,ENV`)
  they will not appear and the override cannot be audited — the drill
  scripts above set `NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,ENV,TUNING`
  (the default entries plus `TUNING`) for exactly this reason.[^nccl-env]
- `NCCL INFO ... IB HCA(s) used` — confirms which HCAs on each rank the
  job is using; this is the ground truth for rail alignment.
- Any `WARN` line — treat as blocking. The drill's write-up must
  explain what it means or mark the sweep invalid.

---

## 3. Validation steps

1. **Replay the baseline.** Run `run_baseline.sh` twice in the same
   session; the two `busbw` curves must agree within a few percent at
   every size. If they do not, the drill environment is not quiet
   enough and the other numbers cannot be trusted.
2. **Sanity-check against the cost model.** Pick one size in the ring
   regime (e.g. 1 GiB) and verify the measured ring all-reduce time
   matches the `T ≈ β · 2(P − 1)/P · n` prediction from mod-101
   exercise-03 to within ~20 %. A larger gap means either the
   algorithm chose tree (check the log) or `β` is wrong (check the HCA).
3. **Confirm the algorithm override took effect.** When `sweep_algo.sh`
   runs the `algo=Tree` iteration at a size where NCCL would otherwise
   have picked `Ring`, the per-collective log line must show `Algo =
   Tree`. That line only appears because `sweep_algo.sh` exports
   `NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,ENV,TUNING` — NCCL's default filter
   is `INIT,BOOTSTRAP,ENV` and emits no `TUNING` output, so any run
   without `TUNING` in the subsys filter will silently fail to produce
   the override evidence even when the override itself worked. If the
   log still says `Algo = Ring` with `TUNING` enabled, the override
   syntax is wrong (common cause: spelling or version).
4. **Check that `-c` (correctness) runs clean at least once.** Run
   `all_reduce_perf -c 1 -b 1G -e 1G` and verify no correctness
   mismatches. A silent correctness failure invalidates the entire
   performance sweep.
5. **Publish the exact NCCL, CUDA, driver, and OFED versions.** These
   must appear in the sweep report; NCCL tuning tables and default
   algorithms change between minor versions and the sweep is not
   interpretable without them.[^nccl-ug]
6. **Confirm one failure case.** Deliberately set `NCCL_IB_HCA` to a
   non-existent HCA name; the job must fail with a comprehensible error,
   not hang. This is the rehearsal for "what does a dead HCA look like?"

---

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Baseline captured | `all_reduce_perf`, `all_gather_perf`, `reduce_scatter_perf` across 8 B → 8 GiB with `busbw` + `algbw` | 2 |
| Algorithm sweep | At least two message sizes × `{Ring, Tree}` × `{Simple, LL, LL128}` recorded | 2 |
| Transport knobs | All five knobs from §2.4 varied; one-line effect written per knob | 2 |
| Log reading | Shows the specific `NCCL_DEBUG=INFO` lines that confirm each override took effect | 1 |
| Model crosscheck | Compares at least one ring-regime point against the (α, β) prediction | 1 |
| Versions pinned | Report lists NCCL, CUDA driver, and OFED versions | 1 |
| Honesty | Reports the regression cases, not just the wins | 1 |

Pass bar: ≥ 7 / 10; distinction = 10 / 10 with the regression-case row scored.

---

## 5. Common mistakes

- **One-size sweep.** Running only at 1 GiB makes `Ring` always look
  best and hides the whole tree-vs-ring story. Use at least one
  latency-regime point and one bandwidth-regime point.
- **Not rebuilding `nccl-tests` against the training NCCL.** Mismatched
  NCCL versions make the learner's conclusions unapplicable to the
  actual training job. Build against the same NCCL the trainer uses.
- **Changing more than one knob at a time.** The drill is explicitly
  about isolating each knob. A sweep with `NCCL_ALGO=Tree` *and*
  `NCCL_PROTO=LL` *and* `NCCL_BUFFSIZE` changed in one run is
  uninterpretable.
- **Treating `algbw` as throughput.** `algbw = n / T` is the user-visible
  throughput; `busbw` is the per-link bandwidth used. Ring all-reduce
  `busbw ≈ 2 · algbw`. Confusing them leads to "my fabric is only half
  the advertised bandwidth" when actually it is fine.[^nccl-perf]
- **Leaving tuning overrides in the production job.** Overrides that
  won in the drill may not win on the real workload; a 1 GiB
  `all_reduce_perf` is not a 400 MiB FSDP reduce-scatter. Any override
  that moves to production must be justified by an on-workload
  measurement, not by a `nccl-tests` result.
- **Not reading `NCCL_DEBUG=INFO`.** Without the log, the learner is
  measuring a black box and attributing changes to the wrong knob. The
  log is the single most important tool in this exercise.
- **Warming up for too few iterations.** On JIT-compiled or MIG-sliced
  systems, the first 10–20 iterations are warm-up; use `-w 20` or more.

---

## 6. References

Primary — NCCL:

- NVIDIA NCCL User Guide — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
- NCCL environment variables — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- NCCL Collectives reference — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>
- NCCL Performance (`algbw` vs `busbw`) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/performance.html>
- `NVIDIA/nccl-tests` — <https://github.com/NVIDIA/nccl-tests>

Related:

- NVIDIA GPUDirect RDMA — <https://docs.nvidia.com/cuda/gpudirect-rdma/index.html>
- NVIDIA MLNX_OFED (OpenFabrics Enterprise Distribution) — <https://network.nvidia.com/products/infiniband-drivers/linux/mlnx_ofed/>

Governance / risk anchors (brief, relevant mentions in the report):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (NCCL tuning changes are one of the "Measure / Manage" surfaces where
  a silent config drift can produce an unreproducible run.)
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (A job that hardcodes `NCCL_IB_HCA` or `NCCL_SOCKET_IFNAME` to a
  name an attacker can create is a lateral-movement surface.)
- MITRE ATLAS — <https://atlas.mitre.org/>
  (Training-time denial-of-service via misconfigured collectives is in
  scope of the "ML Model" tactics; a drill that establishes a known-good
  baseline is also a detection baseline.)

[^nccl-ug]: NVIDIA NCCL User Guide — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
[^nccl-env]: NCCL environment variables — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
[^nccl-perf]: NCCL Performance — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/performance.html>
[^nccl-tests]: NVIDIA `nccl-tests` — <https://github.com/NVIDIA/nccl-tests>
