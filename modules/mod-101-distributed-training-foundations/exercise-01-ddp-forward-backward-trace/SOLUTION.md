# exercise-01 — DDP Forward + Backward Trace — Solution

## 1. Solution overview

`torch.nn.parallel.DistributedDataParallel` (DDP) replicates the model on every
rank and keeps replicas in lock-step by all-reducing gradients during the
backward pass. The exercise asks the learner to trace what actually happens
between `DDP(model)` construction and `optimizer.step()` on a single iteration,
and to identify where communication is inserted into the autograd graph.

The walkthrough below mirrors the implementation described in the PyTorch
Distributed design notes[^ddp-notes] and the VLDB paper by Li et al.[^ddp-paper].
No claims are made about absolute throughput or latency numbers — only about
the ordering of events and the collectives each stage triggers.

## 2. Implementation

The subsections below trace DDP's implementation end-to-end: construction,
forward, backward (bucketed all-reduce), optimizer step, and `no_sync`, then
summarize the per-iteration event order.

### 2.1 Construction time (`model = DDP(model)`)

Happens once, before any iteration.

1. **Process-group check.** DDP verifies that `torch.distributed` is
   initialized and picks the device from `device_ids` (single-device-per-process
   is the canonical mode).
2. **Parameter broadcast.** Every `buffer` and every `param` that
   `requires_grad` is broadcast from rank 0 to all ranks (`_sync_params_and_buffers`).
   This guarantees that all replicas start the first forward pass with
   bit-identical weights, even if the user forgot to seed deterministically.[^ddp-notes]
3. **Reducer construction.** DDP walks the parameter list in **reverse**
   `model.parameters()` order and assigns each parameter to a *gradient
   bucket*. Bucket size is capped by `bucket_cap_mb` (default 25 MiB).
   Reverse order is used because, in a typical network, parameters near the
   *output* get their gradients first during backward, so laying them out in
   bucket 0 maximizes the overlap window.[^ddp-notes][^ddp-paper]
4. **Hook installation.** For each parameter, DDP registers a post-accumulate
   autograd hook on its `AccumulateGrad` node (via
   `grad_accumulator->add_post_hook`). The hook is what fires the async
   all-reduce once a bucket is full.

Nothing about this step depends on the input batch.

### 2.2 Forward pass

1. **No collectives by default.** In single-device-per-process mode, DDP's
   forward does *not* run any collective: it simply calls
   `self.module(*inputs)`.
2. **Unused-parameter scan (optional).** If the user passed
   `find_unused_parameters=True`, DDP records which parameters were touched by
   forward so their buckets can be marked ready even though no gradient will
   ever flow. This costs a traversal of the autograd graph per step.[^ddp-notes]
3. **Buffer sync (optional).** If `broadcast_buffers=True` (the default),
   buffers (e.g., BatchNorm running stats) are broadcast from rank 0 before
   the forward. This is a `broadcast`, not an all-reduce, and is often disabled
   for transformers that do not have running stats worth syncing.

### 2.3 Backward pass — the bucketed all-reduce

This is the part the exercise is really about. The sequence per parameter is:

1. The autograd engine computes `param.grad` on each rank independently.
2. The DDP post-accumulate hook fires and marks the parameter *ready* in its
   bucket.
3. When **every** parameter in a bucket is ready, DDP launches an asynchronous
   `all_reduce(SUM)` on that bucket's flat gradient tensor via NCCL
   (or Gloo on CPU).
4. The all-reduce is scheduled on a **separate CUDA stream** so it overlaps
   with the compute stream still running the rest of the backward.[^ddp-notes]
5. After the all-reduce completes, the reducer divides the summed gradient by
   `world_size` so each replica ends up with the mean gradient, matching the
   semantics of a single-GPU run with the same global batch.

Because buckets are issued *as soon as they are full*, the earliest bucket
(nearest the output) has the longest overlap window and the latest bucket
(nearest the input / embedding) has almost none. This is the single most
important fact about DDP's wall-clock behavior.

At the end of backward, DDP waits for all outstanding async handles before
returning control to the caller.

### 2.4 Optimizer step

`optimizer.step()` sees already-averaged gradients and updates weights
locally on each rank. Because weights started equal and gradients are
bit-identical modulo reduction order, weights remain equal (up to floating
point) after the step. No additional collective is needed.

### 2.5 Gradient-accumulation / `no_sync`

`ddp_model.no_sync()` is a context manager that marks the current backward as
*not needing* to fire the hooks. Gradients accumulate locally; the next
backward *without* `no_sync` runs the all-reduce once on the accumulated
grads. The user is responsible for stepping the optimizer only on the
non-`no_sync` iteration.[^ddp-notes]

### 2.6 Event-order summary (one iteration)

```
t0  forward(inputs)                     # no collectives in steady state
t1  loss.backward() starts
t2    grad on param P_N (last layer) ready  -> bucket 0 may become ready
t3    allreduce(bucket 0) issued on NCCL stream
t4    grad on param P_{N-1} ready  -> bucket 1 may become ready
t5    allreduce(bucket 1) issued (overlaps with compute of earlier layers)
... (continues until all buckets issued) ...
tN  reducer waits on all outstanding handles
tN+1 optimizer.step()                   # local, no comm
```

## 3. Validation steps

A learner can verify every claim above with code; nothing here requires a
production cluster.

1. **Confirm initial broadcast.** Seed only rank 0, run
   `DistributedDataParallel(model)`, then assert
   `torch.equal(param_rank0.cpu(), param_rankN.cpu())` for a sampled parameter.
   The non-zero ranks' pre-DDP weights are overwritten.
2. **Observe bucket ordering.** Enable `TORCH_DISTRIBUTED_DEBUG=DETAIL` and
   run one step; the log prints bucket assignments and fire order.[^ddp-env]
3. **Observe overlap.** Capture an NVIDIA Nsight Systems trace (or
   `torch.profiler` with CUDA activities) of one step. The NCCL AllReduce
   kernels on the comm stream should visibly overlap with the GEMM kernels on
   the compute stream for all buckets except the final one.
4. **Confirm `no_sync` semantics.** Record `param.grad.norm()` before the
   `optimizer.step()` in a `no_sync` micro-step and verify it has *not* been
   divided by `world_size`; on the sync step, verify it has.
5. **Reproduce `find_unused_parameters` failure mode.** Construct a toy model
   where an output branch is skipped conditionally. With
   `find_unused_parameters=False`, DDP raises
   `RuntimeError: Expected to have finished reduction in the prior iteration`
   on the step that skips the branch; with `True`, training proceeds.[^ddp-notes]

## 4. Rubric / review checklist

A trace answer is complete when it covers every row.

| Dimension | Pass criterion |
|---|---|
| Init-time broadcast | Mentions that rank-0 params/buffers are broadcast on `DDP(...)` construction. |
| Bucket formation | Explains reverse-order bucketing and `bucket_cap_mb`. |
| Hook mechanism | Names the post-accumulate autograd hook as the trigger for all-reduce. |
| Collective kind | States that DDP issues **all-reduce** (sum, then /world_size), not reduce + broadcast. |
| Stream overlap | Notes the separate NCCL stream and that overlap is why bucket order matters. |
| `find_unused_parameters` | Explains the forward-graph scan and its cost. |
| `no_sync` | Explains local accumulation and that step must be gated to the sync iteration. |
| Buffer sync | Notes `broadcast_buffers=True` default and when to disable it. |
| Determinism caveat | Acknowledges that reduction order across ranks is not bit-reproducible unless a deterministic algorithm is forced. |

Grading suggestion: 1 point per row, 7+/9 = pass, 9/9 = distinction. Deduct a
full letter if the learner claims DDP uses reduce + broadcast (a common
confusion with the pre-1.0 behavior).

## 5. Common mistakes

- **"DDP all-reduces after backward finishes."** No — it fires bucket by
  bucket during backward. If this were true, there would be zero overlap.
- **"DDP does reduce-scatter + allgather like FSDP."** No — plain DDP keeps
  full parameters on every rank and uses a single all-reduce per bucket.
  Reduce-scatter + all-gather is the FSDP shape (see exercise-04).
- **Dividing gradients twice.** The user's loss is already a mean over the
  local batch; DDP divides the *summed* gradient by `world_size`, which
  recovers the global-batch mean. Dividing by `world_size` manually in the
  training loop on top of DDP halves the effective learning rate.
- **Forgetting `set_to_none`.** Leaving gradients as zero tensors
  (`optimizer.zero_grad()` without `set_to_none=True`) still allocates a
  grad tensor for every param, which can defeat `find_unused_parameters`
  heuristics in some edge cases and wastes memory.
- **Using `model.module.forward` directly.** Bypassing DDP's `__call__` skips
  the pre-forward hooks that register the current iteration, breaking
  `find_unused_parameters` and sometimes `join()`-based uneven-input handling.
- **Expecting bit-identical gradients across ranks.** All-reduce is a
  deterministic reduction *given a fixed reduction tree*, but NCCL may
  choose different algorithms across runs. Use `TORCH_NCCL_BLOCKING_WAIT=1`
  and a pinned algorithm if full determinism is required.

## 6. References

- PyTorch Distributed design notes — DDP section, authoritative on hook
  installation, bucketing, and the stream model.[^ddp-notes]
- Li et al., *PyTorch Distributed: Experiences on Accelerating Data Parallel
  Training*, VLDB 2020 — the source paper for the bucketed all-reduce
  design.[^ddp-paper]
- `TORCH_DISTRIBUTED_DEBUG` environment-variable documentation for the
  bucket-logging flag used in step 2 of Validation.[^ddp-env]

[^ddp-notes]: PyTorch, "Distributed Data Parallel" design note — https://pytorch.org/docs/stable/notes/ddp.html
[^ddp-paper]: Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020 — https://arxiv.org/abs/2006.15704
[^ddp-env]: PyTorch, `torch.distributed` reference, debug environment variables — https://pytorch.org/docs/stable/distributed.html
