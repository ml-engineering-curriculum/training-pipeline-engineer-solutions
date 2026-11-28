# exercise-04 — DDP → FSDP2 Port — Solution

## 1. Solution overview

The exercise takes a working DDP training script for a transformer-style
model and ports it to PyTorch's FSDP2 API (`torch.distributed.fsdp.fully_shard`).
A correct port must:

1. Replace `DistributedDataParallel` with per-block `fully_shard` calls.
2. Build an explicit `DeviceMesh` so the port composes with TP later.
3. Configure mixed precision and activation checkpointing in the FSDP2 idiom.
4. Preserve step semantics: same global batch, same optimizer, same loss
   curve up to floating-point reordering.

All API names and behavior below come from the PyTorch FSDP2 reference and
the "Getting Started With Fully Sharded Data Parallel (FSDP2)"
tutorial.[^fsdp2-ref][^fsdp2-tutorial][^fsdp2-blog]

## 2. Implementation

The subsections below show the DDP starting point, the ported FSDP2 script,
and the resulting change in the communication pattern.

### 2.1 Starting point (DDP)

A typical DDP training step looks like:

```python
# ddp_train.py — starting point
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

model = build_model().to(f"cuda:{local_rank}")
model = DDP(model, device_ids=[local_rank])

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

for step, (inputs, labels) in enumerate(loader):
    inputs = inputs.to(local_rank, non_blocking=True)
    labels = labels.to(local_rank, non_blocking=True)
    logits = model(inputs)
    loss = criterion(logits, labels)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

The parts that have to change are: the wrap step, the mixed-precision path,
the checkpoint path, and the optimizer construction (because optimizer
state must be built *after* sharding).

### 2.2 Ported script (FSDP2)

```python
# fsdp2_train.py — reference port
import os
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    StateDictOptions,
)
from torch.utils.checkpoint import checkpoint

# 1. Process group + device.
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

# 2. Build an explicit 1D mesh over the data-parallel dim.
#    Naming the mesh dim now makes the later 2D (TP x FSDP) port a one-line
#    change: init_device_mesh("cuda", (tp, dp), mesh_dim_names=("tp", "dp")).
mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))

# 3. Instantiate the model on meta device, then materialize per rank.
with torch.device("meta"):
    model = build_model()

# 4. Apply fully_shard bottom-up: each transformer block first, root last.
#    This matches the FSDP2 tutorial's wrapping policy and keeps a clean
#    all-gather granularity equal to one block.
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,  # reduce in fp32 for numerical stability
)
for block in model.layers:
    fully_shard(block, mesh=mesh["dp"], mp_policy=mp_policy)
fully_shard(model, mesh=mesh["dp"], mp_policy=mp_policy)

# 5. Materialize sharded parameters on-device.
model.to_empty(device=device)
model.apply(init_weights_fn)  # user-supplied init; runs on local shards

# 6. Optimizer AFTER fully_shard — params are DTensors now and the optimizer
#    must see those, not the pre-shard plain tensors.
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)

# 7. (Optional) activation checkpointing. Wrap each block's forward.
def ckpt_forward(block):
    orig = block.forward
    def _fwd(*a, **kw):
        return checkpoint(orig, *a, use_reentrant=False, **kw)
    block.forward = _fwd
for block in model.layers:
    ckpt_forward(block)

# 8. Training loop — unchanged shape, but note loss.backward() now triggers
#    reduce-scatter on grads instead of all-reduce, and each block runs an
#    all-gather on parameters before its forward.
for step, (inputs, labels) in enumerate(loader):
    inputs = inputs.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    logits = model(inputs)
    loss = criterion(logits, labels)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

# 9. Checkpointing: use the Distributed Checkpoint (DCP) helpers to produce
#    a resharded-friendly state dict.
msd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=False))
osd = get_optimizer_state_dict(model, opt, options=StateDictOptions(full_state_dict=False))
# torch.distributed.checkpoint.save({"model": msd, "optim": osd}, checkpoint_id=...)
```

Key points worth calling out as you review this port:

- **Wrapping order matters.** `fully_shard` the inner blocks *before* the
  root module. That way the root's all-gather is only over the (small)
  non-block parameters, and each block's all-gather is a single collective
  with a predictable size.[^fsdp2-tutorial]
- **Meta init + `to_empty`.** Building on `meta` avoids ever allocating the
  full unsharded model on any one rank. `to_empty` allocates only the
  *shard* on the local device before you initialize weights.
- **Mixed precision is a policy, not a cast.** `MixedPrecisionPolicy` tells
  FSDP to all-gather params in bf16 and reduce grads in a user-chosen dtype.
  This is the FSDP2 replacement for `torch.cuda.amp.autocast` scoping in
  DDP scripts.[^fsdp2-ref]
- **Optimizer sees DTensors.** `opt = AdamW(model.parameters(), ...)` after
  `fully_shard` gives Adam sharded moments for free. If you build the
  optimizer before `fully_shard`, you will train on the unsharded tensors
  and leak memory.[^fsdp2-ref]
- **Checkpointing changes.** `torch.save(model.state_dict())` no longer
  produces a usable checkpoint — use `torch.distributed.checkpoint` to
  write a resharded-friendly format.[^dcp-ref]
- **Grad accumulation.** FSDP2 exposes `set_requires_gradient_sync` on the
  wrapped module to suppress the reduce-scatter during micro-steps — this
  is the FSDP2 equivalent of DDP's `no_sync()`.[^fsdp2-ref]

### 2.3 What changes in the comm pattern

Per training step, with `P` ranks in the FSDP group and `n_block` bytes of
parameters per block:

- Forward: one all-gather per block → `(P-1)/P · n_block` bytes per block.
- Backward: one all-gather per block (for params, unless resharded fwd is
  kept) + one reduce-scatter per block (for grads).
- Total: ~ `3 · (P-1)/P · n_block` bytes per block per step, which equals
  `~1.5 ×` the DDP all-reduce traffic *per block*, but with roughly
  `world_size ×` less memory. See exercise-03 for the derivation.

This cost model is why FSDP2 wants **block-granularity** wrapping, not
per-parameter wrapping (too many small collectives) or whole-model wrapping
(too little overlap).

## 3. Validation steps

1. **Parity check vs DDP.** Train 100 steps with DDP and 100 steps with
   FSDP2 using identical seed, batch, and optimizer. Compare the loss
   curve; they should match to within bf16 reordering noise (typically
   < 1e-3 absolute at step 100 for a small transformer).
2. **Memory check.** Measure peak HBM with `torch.cuda.max_memory_allocated()`
   on DDP vs FSDP2. Expect a drop roughly proportional to world size on
   the parameter/optimizer-state component. Activations are unchanged —
   FSDP does not shard activations.
3. **Comm verification.** Run with `TORCH_DISTRIBUTED_DEBUG=INFO` and
   `NCCL_DEBUG=INFO`; confirm you see `AllGather` and `ReduceScatter`
   kernels per block in the profiler, and no `AllReduce` on gradients.
4. **Checkpoint reshardability.** Save a DCP checkpoint on `N` ranks,
   restart on `N/2` or `2N`, and resume. DCP must deliver bit-for-bit
   the same sharded shapes on the new topology.[^dcp-ref]
5. **`set_requires_gradient_sync(False)` micro-step.** Mirror the DDP
   `no_sync()` validation: measure that the reduce-scatter kernel is
   absent in the profiler for suppressed micro-steps.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Wrap API | Uses `fully_shard` (FSDP2), not `FullyShardedDataParallel` (FSDP1). | 1 |
| Wrap order | Blocks first, root last. | 1 |
| Device mesh | Builds `init_device_mesh` with a named dim. | 1 |
| Meta init | Constructs model on `meta`, materializes with `to_empty`. | 1 |
| Mixed precision | Uses `MixedPrecisionPolicy`, not `autocast`. | 1 |
| Optimizer order | Constructs optimizer AFTER `fully_shard`. | 1 |
| Checkpointing | Uses DCP helpers, not `torch.save(state_dict)`. | 1 |
| Grad accum | Uses `set_requires_gradient_sync(False)`, not DDP's `no_sync`. | 1 |
| Parity test | Script that validates loss parity with DDP for ≥ 50 steps. | 1 |
| Comm sanity | Learner names reduce-scatter + all-gather as the FSDP shape. | 1 |

Pass ≥ 7/10; distinction = 10/10. Fail outright if the optimizer is built
before `fully_shard` or if the learner leaves `DistributedDataParallel`
wrapping the FSDP model.

## 5. Common mistakes

- **Mixing FSDP1 and FSDP2 APIs.** `FullyShardedDataParallel` is the older
  monolithic wrapper; `fully_shard` is the per-parameter FSDP2 call. Do
  not import both.[^fsdp2-ref]
- **Wrapping the root first.** Wrapping the model before the blocks
  prevents block-granularity sharding and effectively collapses FSDP2 to a
  single giant all-gather.
- **Building the optimizer before `fully_shard`.** The optimizer then sees
  the un-sharded CPU/meta parameters and keeps an unsharded fp32 copy per
  rank — the memory win disappears.
- **Keeping `autocast` scopes.** `MixedPrecisionPolicy` already casts
  params/grads. A surrounding `autocast(bf16)` scope is redundant and can
  silently double-cast.
- **Saving with `torch.save(model.state_dict())`.** On FSDP2 the state
  dict contains `DTensor`s. A naive save produces rank-local shards that
  cannot be resumed on a different topology; use DCP.[^dcp-ref]
- **Expecting FSDP to be faster per step than DDP.** FSDP2 trades comm
  for memory; MFU is typically lower per step at small scale and wins only
  because it enables larger batches / bigger models.

## 6. References

- PyTorch, `torch.distributed.fsdp.fully_shard` API reference.[^fsdp2-ref]
- PyTorch tutorial, *Getting Started with Fully Sharded Data Parallel
  (FSDP2)*.[^fsdp2-tutorial]
- PyTorch blog, *Introducing PyTorch FSDP2*.[^fsdp2-blog]
- Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data
  Parallel*, VLDB 2023 — motivation and sharding design.[^fsdp-paper]
- `torch.distributed.checkpoint` (DCP) reference.[^dcp-ref]

[^fsdp2-ref]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
[^fsdp2-tutorial]: PyTorch, "Getting Started with Fully Sharded Data Parallel (FSDP2)" — https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html
[^fsdp2-blog]: PyTorch Blog, "Introducing PyTorch FSDP2" — https://pytorch.org/blog/introducing-pytorch-fsdp2/
[^fsdp-paper]: Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel", VLDB 2023 — https://arxiv.org/abs/2304.11277
[^dcp-ref]: PyTorch, `torch.distributed.checkpoint` — https://pytorch.org/docs/stable/distributed.checkpoint.html
