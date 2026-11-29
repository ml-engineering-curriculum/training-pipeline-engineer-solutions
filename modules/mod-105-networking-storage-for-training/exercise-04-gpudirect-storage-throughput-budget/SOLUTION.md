# exercise-04 — GPUDirect Storage Throughput Budget — Solution

A budget exercise. The learner is given a training workload (model size,
sequence length, global batch, step time, checkpoint cadence) and is
asked to derive the **read and write throughput the storage path must
sustain** for GPU utilisation to stay above a target MFU, then decide
whether GPUDirect Storage (GDS) is required to meet that budget.

The deliverable is a one-page sheet of arithmetic plus a decision. This
is a **design / calculation** exercise, so the solution below is organised
around the formula, a worked example, and the specific questions that
the budget must answer.

All claims about the GPUDirect Storage data path come from the NVIDIA
GPUDirect Storage overview and the `cuFile` (GDS user-space API)
documentation.[^gds-overview][^gds-cufile]

---

## 1. Solution overview

The budget has three sides:

1. **Steady-state read bandwidth** — bytes/second of training-data the
   parallel filesystem must deliver into GPU memory to keep every GPU
   fed. Driven by batch size × tokens per sample × bytes per token,
   divided by step time. This is the number the input pipeline must
   sustain *on average*.
2. **Checkpoint write bandwidth** — bytes/second during the write window
   when a checkpoint is being flushed, and the implied *burst* bandwidth
   required to finish the flush inside the write window you have
   allowed.
3. **Checkpoint read bandwidth** (restart / warm-start) — bytes/second
   needed to restart the job in under the team's incident-recovery
   budget.

The GDS decision follows from the sum: if the aggregate read + write
bandwidth is below the host memory bandwidth you have to spare after
every other job on the node, you can afford to go through a host bounce
buffer, and plain POSIX / kernel-mounted filesystems are fine. If it is
not, GDS is required — not as a throughput win but as a **CPU and host
memory bandwidth cost avoidance** mechanism.[^gds-overview]

---

## 2. Implementation

### 2.1 Model the read side

Define the quantities, in SI units, before plugging in anything:

- `N_gpu` — number of GPUs in the job.
- `B_global` — global batch size, in samples.
- `S` — sequence length, in tokens (for LLMs; for vision, tokens per
  sample is the pixel count divided by patch size squared, etc.).
- `b_token` — bytes per token on disk after tokenization; typically
  2 bytes for 16-bit token IDs, 4 bytes for 32-bit.
- `t_step` — mean step wall time, seconds.
- `η_overlap` — fraction of the step during which input prefetch can
  overlap compute (practically 0.5–0.9 for well-tuned pipelines).

Steady-state aggregate read bandwidth required, bytes per second:

```
R_read = (B_global · S · b_token) / (t_step · η_overlap)
```

Per-GPU read bandwidth:

```
r_read = R_read / N_gpu
```

Interpretation: `r_read` is the floor the per-GPU input path must hit.
If `r_read` exceeds what the host NIC + PCIe + filesystem client can
sustain for *one* GPU, the input pipeline is the bottleneck, not the
training step.

**Worked read example.**

Suppose `N_gpu = 128`, `B_global = 2 048` sequences of `S = 8 192`
tokens, `b_token = 2` (uint16 token IDs), `t_step = 2 s`, overlap
`η_overlap = 0.8`.

- Bytes per step = `2 048 · 8 192 · 2 = 33 554 432` ≈ **32 MiB per step
  globally**.
- `R_read = 32 MiB / (2 · 0.8) = 20 MiB/s` aggregate, or
  `r_read ≈ 160 KiB/s per GPU`.

That is trivially met from any filesystem — including a remote object
store — because tokenised text is tiny relative to the step time. The
read side is **almost always** oversized in LLM pretraining; it is the
*image / video / 3D tensor* workloads where the read side matters.

**Vision workload example.** Images at 2 048² RGB-fp16, `S` → 1, bytes
per sample = `2048 · 2048 · 3 · 2 = 25 MiB`. `B_global = 8 192`,
`t_step = 0.4 s`, `η_overlap = 0.8`.

- Bytes per step = `8 192 · 25 MiB ≈ 200 GiB`.
- `R_read ≈ 200 GiB / (0.4 · 0.8) = 625 GiB/s` aggregate.
- `r_read ≈ 5 GiB/s per GPU` at `N_gpu = 128`.

That is non-trivial. On a modern HCA pair this is feasible, but only if
**decode and resize are offloaded** (GPU decode via NVJPEG / DALI) so
that the bytes landing in GPU memory are the *compressed* ones, not the
decoded ones.[^dali][^nvjpeg] A naive pipeline that decodes on the host
needs 10–20 × more host memory bandwidth.

### 2.2 Model the checkpoint write side

Define:

- `P` — total parameter count, in parameters.
- `b_ckpt` — bytes stored per parameter (common: `2` for bf16 weights
  alone, `4` for fp32 weights, `12` for weights + Adam m + Adam v in
  fp32 full-precision states, `6` for weights + bf16 Adam states).
- `R` — DP replication factor of the checkpoint (1 for sharded DCP; the
  world size if every rank writes the full state).
- `T_write` — allowed checkpoint write window, seconds.

Aggregate write bandwidth:

```
R_write = (P · b_ckpt · R) / T_write
```

Per-rank write bandwidth:

```
r_write = R_write / N_gpu    # (if every rank writes its shard)
```

**Worked write example (sharded distributed checkpoint).**

`P = 70e9` parameters, `b_ckpt = 12` (fp32 weights + fp32 Adam states —
DCP-style full training state), `R = 1` (DCP sharded, each rank owns a
unique shard), `T_write = 60 s` (target: a checkpoint should be
flushable inside one minute so the job can take one every 15 minutes
without destroying throughput).

- Total bytes = `70e9 · 12 = 840 GB` ≈ **782 GiB**.
- `R_write ≈ 840 GB / 60 s = 14 GB/s` aggregate.
- Per-rank `r_write ≈ 14 GB/s / 128 ≈ 110 MB/s`.

Per-rank 110 MB/s is small. The aggregate 14 GB/s is the number the
filesystem must sustain for 60 s. On a parallel filesystem designed for
this (Lustre, GPFS, DAOS, WekaFS, VAST) the number is comfortable;
through a kernel-mounted NFS or an object-store gateway it is not.

**Worked write example (non-sharded — every rank writes a full copy).**

Same job, but every rank writes the full state (which almost no modern
framework does, but shows the cost of getting this wrong): `R = N_gpu =
128`. Aggregate = `128 · 840 GB = 107.5 TB` in 60 s ≈ 1.79 TB/s. This
is physically impossible on most clusters; the exercise should flag the
`R` term as the single biggest lever.

### 2.3 Restart read budget

Restart reads are not covered by `η_overlap` — the job cannot do anything
useful until the state is loaded. So:

```
R_restart = (P · b_ckpt) / T_restart
```

Where `T_restart` is the maximum acceptable restart time. For a typical
"preemption + requeue" SLO of ~90 s on a 70 B job:

- Bytes = 840 GB, `T_restart = 90 s`, `R_restart ≈ 9.3 GB/s`
  aggregate.

Per-rank this maps to the sharded read; same shape as the write
side.

### 2.4 Do you need GDS?

GDS is specifically a **path** optimisation: it lets `cuFile` reads land
in GPU memory without going through a host bounce buffer and without
burning host CPU cycles doing the copy.[^gds-overview][^gds-cufile]
Decide by the following rule set:

1. **Count the byte path.** For each byte of read and write, trace
   whether it needs to pass through host DRAM. In a non-GDS path, every
   byte is copied: NIC → host RAM → PCIe → GPU, and the reverse on
   write. That consumes host memory bandwidth *per byte transferred*.
2. **Compute the host memory bandwidth tax — per node.** `R_read` and
   `R_write` above are job-wide aggregates; host DRAM is a per-node
   resource, so the comparison has to be done per node. For a job on
   `N_node` nodes, the per-node host-staged demand is
   `(R_read + R_write) / N_node + anything-else-on-host`. Compare that
   against the DRAM bandwidth of **one** dual-socket training node
   (typically a few hundred GB/s combined). If the per-node demand
   exceeds a comfortable fraction of per-node DRAM (~30–40 %),
   host-staged I/O becomes a competing load with training state
   movement and starts stealing from training throughput. Example:
   the 625 GiB/s vision workload above, spread across 16 eight-GPU
   nodes, lands at ~39 GiB/s per node on the read path alone — well
   under per-node DRAM, so the tax is small; the same aggregate on 2
   nodes would be ~313 GiB/s per node and absolutely require GDS.
3. **Compute the CPU core tax.** Host-staged RDMA costs real CPU cycles
   because the kernel driver mediates the copy. In a node whose CPUs
   are already busy running data loaders (decode, resize, augmentation)
   there may not be headroom for the copy.
4. **Decide.** If either tax is a non-trivial fraction of its budget,
   and the filesystem exposes a GDS-capable client (WekaIO, DDN
   EXAScaler, VAST, DAOS, or an NVMe-oF-fronted direct-attached
   setup),[^gds-overview] move the hot read / write path through
   `cuFile`. If neither tax is meaningful (the LLM-pretraining-with-
   token-ids case above), GDS is not required.

**Anti-pattern.** Enabling GDS "because it is faster" without the
budget. GDS has real setup cost — kernel module pinning, filesystem
client support, PCIe peer configuration — and can *hurt* latency for
tiny reads if the `cuFile` path is longer than the kernel path on your
hardware. Measure first.

### 2.5 The "GPU is idle on I/O" check

Independent of GDS, the budget must answer one more question: **during
the write window, do GPUs do useful work or stall?**

- Modern frameworks (PyTorch DCP, DeepSpeed) support asynchronous
  checkpoint writes where the GPU continues training while the writer
  thread drains the staging buffer.[^dcp-async]
- If writes are *synchronous* (every rank blocks until the flush
  completes), the checkpoint window is pure idle time and the MFU
  target must include that cost explicitly.

Include in the budget: expected number of checkpoints per hour × write
window × GPU idle fraction. If this exceeds the MFU budget, the fix is
asynchronous writes, not more storage bandwidth.

### 2.6 Worked-example conclusion (template)

```
Workload: 70B LLM, 128 H100 GPUs, bf16 fwd, 2 s step, 32 ksample global batch

READ budget      R_read   = 20 MiB/s agg, 160 KiB/s per GPU
                           → LFS or object store is fine; no GDS needed for reads.

WRITE budget     R_write  = 14 GB/s agg for 60 s window, every 15 min
                           → Needs parallel FS (Lustre/WekaFS/VAST/DAOS).
                           → GDS for writes: optional, only if host DRAM BW is tight.

RESTART budget   R_restart = 9.3 GB/s agg, one-shot
                           → Same FS covers it.

DECISION          GDS required? No, on this workload.
                            Revisit if: step time halves, or we switch to a vision
                            workload with r_read ≳ 1 GB/s/GPU, or we colocate
                            heavy host data-loader work with the training container.
```

---

## 3. Validation steps

1. **Measure, do not assume, `t_step` and `η_overlap`.** Run the job
   under `torch.profiler` (or NSight Systems) for one minute and read
   mean step time and the fraction of step time during which the input
   pipeline is active. A budget built on a guessed `η_overlap` is
   worthless.
2. **Verify the filesystem can actually sustain `R_write`.** Run `fio`
   (or the vendor's `cuFile`-aware benchmark) from each rank in parallel
   for the write window and confirm it hits `R_write`. Watch for the
   drop-off at the point where the write amplifies on the backend; this
   is a very common failure mode.[^fio]
3. **Verify the GDS data path with `gdsio`.** If you concluded GDS is
   required, run `gdsio` (NVIDIA's GDS benchmark tool) with the exact
   buffer sizes and alignment the training framework uses, and compare
   against the non-GDS path. If the GDS number is lower, something in
   the client (PCIe topology, driver version, filesystem support) is
   wrong.[^gds-overview]
4. **Check host DRAM bandwidth.** `pmu-tools` or `perf stat` with
   `uncore_imc` counters gives host memory-controller throughput;
   confirm the non-GDS path does not consume more than ~30 % of
   available host DRAM bandwidth, or you have validated the exact case
   where GDS pays off.
5. **Confirm asynchronous checkpoint actually overlaps.** Watch
   `nvidia-smi dmon -s u` (GPU utilisation) during a checkpoint write.
   If utilisation drops to zero for the write window, the checkpoint is
   synchronous and your budget has missed a cost.
6. **Pin all versions in the budget.** CUDA, NVIDIA driver, MLNX_OFED,
   the filesystem client, the training framework. GDS support matrices
   change across minor versions.[^gds-overview]

---

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Read formula | `R_read = B·S·b / (t·η)` or equivalent, with every symbol defined | 1 |
| Write formula | `R_write = P·b_ckpt·R / T_write`, with the replication factor `R` explicit | 2 |
| Restart budget | Separate calculation, distinct from steady-state read | 1 |
| GDS decision rule | Decision tied to host DRAM / CPU tax, not just "faster" | 2 |
| Asynchronous checkpoint check | Named as a prerequisite before buying more storage BW | 1 |
| Validation plan | At least `fio` / `gdsio` and a profiler run | 1 |
| Versions pinned | Framework, CUDA, driver, OFED, FS client | 1 |
| Honesty | Reports the regressions on the GDS path when it was tried and lost | 1 |

Pass bar: ≥ 7 / 10; distinction = 10 / 10 with the regression-case row.

---

## 5. Common mistakes

- **Conflating aggregate with per-GPU bandwidth.** A `R_write` of
  14 GB/s on 128 ranks is a small per-rank number; a budget that
  presents only the aggregate makes the problem look harder than it is.
  Present both.
- **Forgetting the DP replication factor `R`.** Writing full state
  per-rank is a 1 000 × multiplier on the checkpoint cost. Modern
  frameworks shard; the budget must *check* that the configured
  checkpoint is sharded.[^dcp-async]
- **Treating GDS as "enable and win."** GDS is a path change with
  prerequisites (kernel module, PCIe peer config, supported FS client,
  aligned buffers). If any prerequisite is missing, the `cuFile` call
  falls back to a staged copy and you have measured the slow path
  thinking it was the fast one.[^gds-cufile]
- **Ignoring host DRAM bandwidth.** The thing GDS protects is host
  memory bandwidth. A budget that does not quantify the host-memory
  tax cannot recommend GDS.
- **Sizing the checkpoint window at "whatever it takes."** The window
  is a *budget*, not an output. The learner picks it (e.g., 60 s) and
  the storage must meet it; if it cannot, either the window grows or
  the checkpoint cadence drops.
- **Not accounting for synchronous writes.** If the checkpoint is
  synchronous, the entire write window is MFU-zero. This is often the
  single biggest MFU surprise and the budget must surface it.
- **Taking "bytes per parameter" from memory.** It depends on the
  optimizer and whether states are kept in bf16 or fp32. Spell out the
  bytes-per-param breakdown in the budget.
- **Mixing read and write units.** Use SI (GB / TB — base 1 000) or IEC
  (GiB / TiB — base 1 024) consistently. Mixing them changes answers by
  7 %.

---

## 6. References

Primary — NVIDIA GPUDirect Storage:

- NVIDIA GPUDirect Storage Overview Guide — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>
- NVIDIA `cuFile` (GDS user-space API) documentation — <https://docs.nvidia.com/gpudirect-storage/api-reference-guide/index.html>
- NVIDIA GPUDirect Storage Installation and Troubleshooting Guide — <https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html>
- NVIDIA GPUDirect RDMA (prerequisite kernel path) — <https://docs.nvidia.com/cuda/gpudirect-rdma/index.html>
- NVIDIA DALI + NVJPEG (GPU decode / resize) — <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html>

Primary — training-framework checkpoint docs (for the write-side half of
the budget):

- PyTorch Distributed Checkpoint (DCP) — <https://pytorch.org/docs/stable/distributed.checkpoint.html>
- DeepSpeed checkpointing — <https://www.deepspeed.ai/tutorials/checkpoint/>

Benchmarks and tools:

- `fio` (block-level filesystem benchmarking) — <https://fio.readthedocs.io/en/latest/>
- `gdsio` (ships with GDS) — see GPUDirect Storage overview, "gdsio" tool
  section — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>

Governance / risk anchors to cite in the budget's risk section:

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (The budget is a `Measure` artefact. The restart-time constraint
  belongs to `Manage`.)
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (A checkpoint that writes to a shared tier accessible by any job on
  the cluster is an authorization-boundary issue; the budget constrains
  which filesystem tier is acceptable.)
- MITRE ATLAS — <https://atlas.mitre.org/>
  (Checkpoint tampering is an on-path attack surface; the storage path
  the budget selects must support tamper evidence or signing.)

[^gds-overview]: NVIDIA GPUDirect Storage Overview Guide — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>
[^gds-cufile]: NVIDIA `cuFile` API Reference — <https://docs.nvidia.com/gpudirect-storage/api-reference-guide/index.html>
[^dali]: NVIDIA DALI documentation — <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html>
[^nvjpeg]: NVIDIA NVJPEG — <https://docs.nvidia.com/cuda/nvjpeg/index.html>
[^dcp-async]: PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>
[^fio]: `fio` — <https://fio.readthedocs.io/en/latest/>
