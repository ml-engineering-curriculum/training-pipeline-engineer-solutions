# Exercise 03 — ZeRO-Infinity vs. FSDP2 Offload

Reference solution. This is a **design and selection** exercise: given a model
that does not fit in on-device GPU memory even under full ZeRO-3 / FSDP2
sharding, decide between DeepSpeed's ZeRO-Infinity (CPU + NVMe offload) and
PyTorch FSDP2's offload path, and defend the choice.

---

## 1. Solution overview

Both stacks let you offload states that don't fit on GPU into cheaper memory
tiers so a model can train on a smaller GPU footprint than its parameter
budget suggests.

- **DeepSpeed ZeRO-Infinity** extends ZeRO-3 with an explicit NVMe tier
  for parameters, gradients, and optimizer states. It is designed around the
  idea that parameters live on NVMe, pre-fetch to CPU, then pre-fetch to GPU
  for compute, then evict. The project calls it "offload engine" and the
  primary primitives are configured in the `zero_optimization` block:
  `offload_param: {device: nvme, ...}`,
  `offload_optimizer: {device: nvme, ...}`,
  with `nvme_path` and tunables like `buffer_count` and `buffer_size`.
  Reference: <https://www.deepspeed.ai/tutorials/zero-offload/>,
  <https://www.deepspeed.ai/docs/config-json/#zero-optimization-options>.
- **PyTorch FSDP2 offload** currently targets **CPU** for parameters and
  optimizer state via the `offload_policy` argument of `fully_shard`
  (`CPUOffloadPolicy`). NVMe offload is not a first-class FSDP2 primitive;
  it is typically layered on by swapping the optimizer for one that saves
  states to disk, or by using `torch.distributed.checkpoint` for weight
  streaming at step boundaries. Reference:
  <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>.

The exercise's deliverable is a short decision brief with a configuration
example for whichever stack the learner recommends, plus the reasoning that
led there. Numbers should be measured or explicitly marked as not yet
collected (e.g., `<fill>`) so the audit tooling can tell the difference.

---

## Implementation

The implementation deliverable for this exercise is the decision brief
described in §2 (Worked answer): the fit analysis in §2.1, the stack
selection in §2.2, the two illustrative configs in §2.3 (DeepSpeed
`ds_config.json` with NVMe offload and the FSDP2 `CPUOffloadPolicy`
snippet), the measurement plan in §2.4, and the filled-in rationale
template in §2.5. The configs in §2.3 are the concrete artefact a reviewer
runs against the target shape.

---

## 2. Worked answer

### 2.1 When offload is the right tool at all

Before picking a stack, confirm offload is actually what the situation calls
for. Offload is *always* slower per step than on-device-only. The question is
whether the slowdown is acceptable in exchange for fitting on the hardware
you have. Rule out, in order:

1. **More aggressive sharding** — have you already pushed FSDP2 /
   ZeRO-3 to the full DP group? `HYBRID_SHARD` style replicas across nodes
   can leave memory on the table.
2. **Activation checkpointing** — selective or full recomputation often
   recovers more memory than offload and is cheaper per step.
3. **Reduced micro-batch size** with gradient accumulation to hold the global
   batch constant.
4. **Lower-precision optimizer state** (e.g., 8-bit optimizer from
   `bitsandbytes`) — trades some math for memory without moving bytes off
   the device.

If after all four the optimizer-state + gradient + activation footprint still
exceeds GPU memory, offload is on the table.

### 2.2 Decision factors — which stack

| Factor | ZeRO-Infinity | FSDP2 offload |
|---|---|---|
| Primary target tier | NVMe (also CPU) | CPU |
| Parameter offload | Yes, parameter group granularity | Yes, per-parameter via `CPUOffloadPolicy` |
| Optimizer offload | Yes (CPU or NVMe) | Yes (CPU) via offload policy; NVMe requires an external optimizer |
| NVMe is a first-class tier | Yes | No — bolt-on |
| Composability with TP | Works but constrained by DeepSpeed's hybrid engine | Composes with `torch.distributed.tensor.parallel` DeviceMesh |
| Per-tensor mixed precision | Limited by DeepSpeed's config surface | Native (per-parameter DTensor) |
| Observability | DeepSpeed exposes offload throughput counters in its logs | Standard PyTorch profilers; offload throughput is implicit |
| Operational maturity | Several major releases of tuning guidance | Newer; fewer public offload recipes |

The useful heuristic:

- **Pick ZeRO-Infinity** when **NVMe is the only way to fit** and you are
  willing to operate DeepSpeed as a dedicated framework, including its
  launcher, config JSON, and its distributed optimizer. It is the only
  mainstream open-source stack with NVMe as a native tier.
- **Pick FSDP2 CPU offload** when you can fit with **CPU offload alone** and
  you want to stay inside the PyTorch distributed story (DeviceMesh, DTensor,
  DCP) because the rest of your platform already lives there.

Put differently: if you need NVMe, you are probably on ZeRO-Infinity. If
CPU is enough, the choice is largely about which framework the rest of your
platform speaks.

### 2.3 Example configs (illustrative, not performance-tuned)

**ZeRO-Infinity (`ds_config.json`):**

```json
{
  "train_micro_batch_size_per_gpu": 1,
  "gradient_accumulation_steps": 32,
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "reduce_scatter": true,
    "contiguous_gradients": true,
    "offload_param": {
      "device": "nvme",
      "nvme_path": "/mnt/nvme/ds_offload/params",
      "buffer_count": 5,
      "buffer_size": 1073741824,
      "pin_memory": true
    },
    "offload_optimizer": {
      "device": "nvme",
      "nvme_path": "/mnt/nvme/ds_offload/optim",
      "buffer_count": 4,
      "pin_memory": true
    },
    "stage3_max_live_parameters": 1000000000,
    "stage3_prefetch_bucket_size": 50000000,
    "stage3_param_persistence_threshold": 100000
  }
}
```

Points a reviewer should notice:

- `offload_param.device: nvme` with an `nvme_path` on a fast, local NVMe
  mount (not a network share).
- `pin_memory: true` so the CPU staging buffers are pinned and the host
  → device copy is DMA.
- `stage3_max_live_parameters` and `stage3_prefetch_bucket_size` are the
  single biggest throughput levers once offload is on; tune them with
  measured data, not defaults.

**FSDP2 CPU offload:**

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, CPUOffloadPolicy

mp = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
)
offload = CPUOffloadPolicy(pin_memory=True)

for block in model.blocks:
    fully_shard(block, mp_policy=mp, offload_policy=offload)

fully_shard(model, mp_policy=mp, offload_policy=offload)
```

Points a reviewer should notice:

- `offload_policy=CPUOffloadPolicy(pin_memory=True)` applied **per wrapped
  unit**, not only at the root.
- CPU-only tier: NVMe does not appear.
- `MixedPrecisionPolicy` kept — offload composes with mixed precision.

### 2.4 Measurement plan

The brief is only credible if backed by measurements on the target shape.
Collect:

1. Steady-state tokens/sec/GPU for the matched model under three
   configurations: on-device-only (if it fits), FSDP2 CPU offload, and
   ZeRO-Infinity NVMe offload. If on-device-only does not fit, report that
   explicitly rather than skipping the row.
2. PCIe / NVLink host-device bandwidth utilisation during steady state — the
   offload path is bottlenecked by host bandwidth before anything else.
3. For ZeRO-Infinity: NVMe read / write bandwidth from the OS counters
   during a step. Compare against the drive's spec; if you are not near
   spec, the drive, filesystem, or buffer configuration is the problem, not
   DeepSpeed.
4. For FSDP2 CPU offload: pinned-memory allocation and host RAM headroom.
   An unpinned offload path loses a large fraction of achievable bandwidth.

### 2.5 Decision rationale (template the learner should fill)

```
Model:       <architecture, parameter count>
Topology:    <nodes × GPUs × memory per GPU>
On-device fit?  <yes / no, with numbers>
CPU-offload fit? <yes / no, with numbers>
NVMe tier available? <yes / no, local vs networked>

Recommendation: <ZeRO-Infinity | FSDP2 CPU offload>
Reasoning:
 - <memory fit>
 - <framework alignment with the rest of the platform>
 - <operational cost — who runs DeepSpeed in prod, who runs PyTorch>
 - <known asymmetries>

Measured steady-state tokens/sec/GPU:
 - On-device-only:        <fill or "does not fit">
 - FSDP2 CPU offload:     <fill>
 - ZeRO-Infinity NVMe:    <fill>

Risk notes (NIST AI RMF Measure / Manage):
 - Reproducibility of the offload tier (NVMe paths are node-local)
 - Recovery behaviour if an offload tier fails mid-step
```

---

## 3. Validation steps

1. **Repeat the fit question with activation checkpointing on.** If
   selective recomputation alone is enough to fit without offload, the
   exercise ends there — the right answer is not to use offload at all.
2. **Prove the NVMe is local.** `lsblk` + `mount` on the node; the
   `nvme_path` must be on a physically local drive, never NFS / Lustre /
   EBS. A benign-looking misconfiguration here is the most common source of
   10×-worse-than-expected ZeRO-Infinity numbers.
3. **Pin memory, check it.** Confirm `pin_memory: true` for the
   offload buffers and that host RAM has headroom for the pinned pool;
   insufficient RAM silently falls back to pageable memory on some paths.
4. **Compare a matched FSDP2-no-offload baseline against the same model
   on ZeRO-3-no-offload.** The offload decision should rest on the
   *delta* between offload and non-offload for each stack, not a
   cross-stack absolute number.
5. **Checkpoint a mid-training state and restart.** NVMe-offload runs have
   state in three tiers; proving you can resume is required before calling
   the config done. Use DeepSpeed's own `save_checkpoint` /
   `load_checkpoint` or FSDP2's DCP path, as appropriate.

---

## 4. Rubric / review checklist

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Fit analysis | Jumps to offload with no justification | Rules out sharding and recompute first | Shows the memory math for each option |
| Stack selection | "I picked X" | Trade-off table filled in | Scale- and platform-conditional recommendation |
| Config correctness | Does not run / wrong fields | Runs but default-tuned | Tuned fields match the measurement plan |
| NVMe-locality proof | Not mentioned | Mentions local-only requirement | Shows how they verified the mount |
| Measurement plan | Vibes | Three metrics named | Measurements collected, deltas reported |
| Resumability | Not addressed | Checkpoint save/load claimed | Checkpoint save/load round-trip demonstrated |

Pass bar: ≥ 8 / 12, with no 0 in "Fit analysis" or "Config correctness".

---

## 5. Common mistakes

- **Reaching for offload before trying activation recompute.** Offload is
  slower than recompute in most regimes; try recompute first.
- **NVMe over a network filesystem.** NFS or object storage mounted as a
  filesystem is not NVMe for this purpose. Performance collapses.
- **Unpinned host memory.** The offload path is a host-device copy; without
  pinned memory it uses pageable copies that lose a large fraction of
  bandwidth.
- **Tuning `stage3_max_live_parameters` blindly.** It controls the live
  working set on the device. Too small → stalls. Too large → OOM. Measure.
- **Reporting step time instead of steady-state.** Offload paths have
  warm-up (NVMe caches, prefetch pipelines, pinned buffer allocation);
  report after warm-up.
- **Mixing stacks in production.** Running ZeRO-Infinity for training and
  FSDP2 for fine-tuning in the same platform is a doubling of operator cost
  without a proportional benefit. Pick one.
- **Ignoring resume.** A run that cannot resume from a mid-training
  checkpoint under its offload config is not production-ready.

---

## 6. References

- DeepSpeed ZeRO-Offload / ZeRO-Infinity tutorial — <https://www.deepspeed.ai/tutorials/zero-offload/>
- DeepSpeed config JSON (`zero_optimization` options) — <https://www.deepspeed.ai/docs/config-json/>
- DeepSpeed ZeRO tutorial — <https://www.deepspeed.ai/tutorials/zero/>
- PyTorch FSDP2 `fully_shard` (includes `CPUOffloadPolicy`) —
  <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>
- PyTorch Distributed Checkpoint — <https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>

Governance / risk anchors:

- NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
  (offload tiers introduce node-local state; the `Measure` function's
  reliability and reproducibility properties apply).
- OWASP ML Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>

Version note: validate the current status of NVMe offload in FSDP2 against
the PyTorch version pinned in your environment before publishing the
decision brief. The "FSDP2 is CPU-only" claim is accurate as of the FSDP2
API shipped alongside `fully_shard`, but PyTorch's offload story continues
to evolve and may add first-class NVMe support in later releases.
