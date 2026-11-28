# Exercise 02 — FSDP2 vs. FSDP1 Per-Parameter Sharding

Reference solution. This exercise is primarily *explanatory* — the learner
must articulate what per-parameter sharding actually changes — with a small
implementation artefact that proves they can wire it up.

---

## 1. Solution overview

FSDP1 and FSDP2 solve the same problem (shard parameters, gradients, and
optimizer state across data-parallel ranks so a model larger than one GPU's
memory can train) with two different internal designs:

- **FSDP1** shards at the granularity of a **`FlatParameter`** — a flattened
  1D buffer that concatenates all parameters inside a wrapped module unit.
  All parameters inside one flat shard share a sharding scheme and are
  all-gathered together.
- **FSDP2** shards each parameter **individually** using
  [DTensor](https://docs.pytorch.org/docs/stable/distributed.tensor.html) with
  an explicit placement (e.g., `Shard(0)` for sharding the leading dimension
  across the DP group). The user-facing API is `fully_shard` (a function, not a
  wrapper class).

The learner has to explain the consequences of that change, and demonstrate
the migration on a small model.

Primary docs:

- FSDP1 wrapper API — <https://docs.pytorch.org/docs/stable/fsdp.html>
- FSDP2 `fully_shard` API — <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>
- DTensor placements — <https://docs.pytorch.org/docs/stable/distributed.tensor.html>

---

## Implementation

The implementation deliverable for this exercise is the migration artefact
described in §2 (Worked answer): the side-by-side FSDP1 → FSDP2 code
snippets in §2.2, plus the per-tensor placement, checkpoint, and 2D-mesh
notes in §2.3. The code in §2.2 is what a reviewer runs to confirm the
migration is wired correctly.

---

## 2. Worked answer

### 2.1 What "per-parameter sharding" means

In FSDP1, a wrapped unit's parameters are flattened and concatenated into a
single `FlatParameter`. That object is sharded across ranks; `.data` on the
original `nn.Parameter` is a view into the flat buffer. Advantages:
contiguous all-gather, one communication per unit, simple memory layout.
Costs:

- **Mixed-precision is per flat-shard, not per tensor.** You cannot keep
  norm weights in fp32 and attention weights in bf16 inside the same unit —
  they share the flat buffer.
- **Freezing is per flat-shard.** Mixed frozen/trainable parameters in the
  same unit cannot be cleanly separated.
- **Introspection is awkward.** `model.layer.weight` does not point at a
  normal tensor; it is a view into the flat buffer, which trips tools that
  expect an `nn.Parameter` shape to match the printed shape.
- **TP composition is bolted on.** 2D parallelism (FSDP + TP) in FSDP1
  requires `_fsdp_wrap` policies that interact awkwardly with tensor-parallel
  wrappers because the FlatParameter is not aware of other placements.

FSDP2 drops the FlatParameter. Each `nn.Parameter` becomes a DTensor with a
`Shard(0)` placement on the DP mesh (and additional placements for TP, PP,
etc. when using 2D/3D parallelism). Consequences:

- **Per-tensor mixed precision is now natural.** Each parameter carries its
  own dtype; the mixed-precision policy is applied without the flat-buffer
  constraint.
- **Per-tensor state management.** Freezing, LR-group separation, custom
  initialization, and parameter-level checkpoint remapping are straightforward
  because every tensor is its own object.
- **2D / 3D parallelism composes.** A parameter can carry a `Shard(0)` on the
  DP mesh and a `Shard(-1)` on the TP mesh at the same time. The operator
  dispatch knows how to reshard on reads.
- **The API is a function, not a wrapper.** `fully_shard(module)` mutates the
  module in place. There is no `FSDP(module)` wrapper object; `isinstance(m,
  FSDP)` is not the way to detect that sharding has been applied.

### 2.2 Minimal migration example

Side-by-side migration of a small transformer block. The important points
are: (i) wrap *each* transformer block individually so the all-gather window
is the block and not the whole model, (ii) wrap the root model last.

**FSDP1 (before):**

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.distributed.fsdp import MixedPrecision

mp = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    buffer_dtype=torch.bfloat16,
)

model = build_transformer()  # unsharded, on CPU or meta
model = FSDP(
    model,
    auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
    mixed_precision=mp,
    device_id=torch.cuda.current_device(),
)
```

**FSDP2 (after):**

```python
import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

mp = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
)

model = build_transformer()  # unsharded, on meta device recommended

# Shard each transformer block individually so its all-gather is the
# communication unit.
for block in model.blocks:
    fully_shard(block, mp_policy=mp)

# Shard the root last so the embedding and tied output head are included.
fully_shard(model, mp_policy=mp)
```

Notes a reviewer should see:

- `fully_shard` is **imperative**. There is no wrapped `FSDP` object. The
  model's class does not change; `type(model)` is still your `Transformer`.
- Blocks are sharded **before** the root. Applying `fully_shard` to a parent
  first then the child does not do what you want — the child's parameters are
  already DTensors.
- Mixed precision is a **policy object**, and the dtype is per-parameter.
- Device placement is not a kwarg; use `torch.device("meta")` at construction
  time and let `fully_shard` materialize on the current device.

### 2.3 Where this matters at training time

- **Checkpointing.** With FSDP1, `FSDP.summon_full_params` plus
  `StateDictType.FULL_STATE_DICT` was the typical path, and the flat buffer
  made per-parameter remapping awkward. FSDP2 uses the Distributed
  Checkpoint (DCP) API with DTensor-aware serialization; per-parameter remap
  is a natural operation. See
  <https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>.
- **Optimizer state partition.** FSDP2's per-parameter DTensors mean the
  optimizer state for each parameter is itself a DTensor, partitioned on the
  same mesh. There is no need for the `optim_state_dict` sharding dance
  FSDP1 required.
- **Hybrid sharding.** FSDP1 supported `ShardingStrategy.HYBRID_SHARD` —
  shard within a node, replicate across nodes. In FSDP2, the mesh is
  explicit: construct a 2D DeviceMesh (intra-node × inter-node) and pass it
  to `fully_shard`; the equivalent behaviour is expressed by choosing where
  the parameter is sharded on the mesh.
- **TP composition.** With FSDP1, FSDP + TP required 2D parallel plans that
  the FlatParameter did not know about. With FSDP2, a DeviceMesh plus
  `parallelize_module` from `torch.distributed.tensor.parallel` composes
  cleanly — each parameter carries placements for both meshes.

### 2.4 What does *not* change

- **Communication volume.** Per-parameter sharding does not reduce bytes
  moved for all-gather and reduce-scatter. The wins are in *flexibility*
  (precision, freeze, 2D), not raw comms. Expect bake-off tokens/sec to be
  within a few percent of FSDP1 on the same shape; the win is longer-term.
- **Memory headroom.** The sharding factor is the DP group size in both
  cases. If FSDP1 fit, FSDP2 fits.
- **The need to still wrap at a sensible granularity.** `fully_shard(block)`
  per transformer block is still the right unit of sharding. Sharding only
  the root gives you one giant all-gather window and throws away overlap.

---

## 3. Validation steps

1. **Compare state dicts.** After one training step on both FSDP1 and
   FSDP2 with the same seed, same data, same optimizer, dump the unsharded
   state dict (gather on rank 0) and `torch.testing.assert_close` the two.
   Numerical drift beyond the expected bf16 noise means a sharding or
   precision mismatch.
2. **Confirm per-tensor placements.** On an FSDP2 model, iterate
   `model.named_parameters()` and assert every parameter is a `DTensor`
   whose placement is `Shard(0)` on the DP mesh (or 2D if applicable).
3. **Check memory parity.** Peak allocated memory on a matched step should
   be within a few percent of FSDP1. A gap of >10% means a wrap granularity
   bug — most likely you forgot to wrap each block and are all-gathering
   the full model each forward.
4. **Run the FSDP2 unit tests** from PyTorch or your own equivalent that
   exercise `fully_shard` on a toy model. Catches obvious import / API
   surface errors across minor versions.
5. **Save and load a DCP checkpoint** and continue training — proves the
   checkpoint path, not just the step path, works under FSDP2.

---

## 4. Rubric / review checklist

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Explanation of FlatParameter vs DTensor | Only names the APIs | Names the design + one consequence | Names three or more consequences and ties them to real training needs |
| Migration code | Does not run or is a mechanical rename | Runs on a toy model | Wraps per-block, then root; uses `meta` device; uses `MixedPrecisionPolicy` |
| Loss parity | Not shown | Loss matches FSDP1 to bf16 noise over N steps | Includes a seed-matched comparison plot |
| Mixed precision | Not addressed | Correct `MixedPrecisionPolicy` | Articulates why per-tensor MP matters (norms in fp32) |
| Checkpointing | Not addressed | Mentions DCP | Shows a save/load round-trip |
| 2D / hybrid composition | Not addressed | Mentions DeviceMesh | Shows a minimal 2D mesh and the per-parameter placements |

Pass bar: ≥ 7 / 12, with no 0 in "Migration code" or "Loss parity".

---

## 5. Common mistakes

- **Wrapping only the root model.** The `fully_shard(model)` call alone
  gives you a single giant all-gather. Always wrap the transformer blocks
  first.
- **Wrapping parents before children.** Once a parent is sharded, the
  children's parameters are already DTensors; wrapping them again is
  wrong-shaped and surprising. Children first, root last.
- **Treating `fully_shard` as a wrapper.** It is a mutating function.
  `isinstance(model, FSDP)` is an FSDP1 pattern and does not apply.
- **Using FSDP1's `MixedPrecision`.** The FSDP2 class is
  `MixedPrecisionPolicy`. The fields are similar but not identical.
- **Keeping the FSDP1 checkpoint flow.** `FULL_STATE_DICT` summoning dance
  is not the FSDP2 path. Use DCP.
- **Expecting a throughput win.** FSDP2's wins are flexibility and
  composability, not bytes-on-the-wire. Advertising a speed improvement that
  is actually just a config change is misleading.
- **Mismatched meta/device materialization.** Building parameters on the
  current device before `fully_shard` means every rank allocates the full
  model briefly. Build on `meta`, let `fully_shard` materialize.

---

## 6. References

- PyTorch FSDP (FSDP1) API — <https://docs.pytorch.org/docs/stable/fsdp.html>
- PyTorch FSDP2 `fully_shard` — <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>
- PyTorch DTensor — <https://docs.pytorch.org/docs/stable/distributed.tensor.html>
- PyTorch Tensor Parallel (`parallelize_module`) — <https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html>
- PyTorch Distributed Checkpoint — <https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>
- Getting started with FSDP tutorial — <https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>

Governance / risk anchors:

- NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
  (training-time changes to sharding affect reproducibility, a NIST `Measure`
  concern).
- OWASP ML Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>

Version note: confirm the exact minimum `torch` version for
`torch.distributed.fsdp.fully_shard` in your lab environment before copying
the migration snippet. The API has moved and matured across recent releases
and the snippet assumes a stable `fully_shard` import path.
