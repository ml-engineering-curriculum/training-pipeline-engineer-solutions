# exercise-04 — Activation Checkpointing and Sequence Packing to a Memory Budget — Solution

## 1. Solution overview

This is a **design + implementation** exercise. The learner is given a
memory budget per GPU, a model shape, a target sequence length, and a
target micro-batch size that does not fit. They must combine
**activation checkpointing** (also called gradient checkpointing),
**selective recompute**, and **sequence packing** to land inside the
budget without destroying throughput.

The deliverable is:

1. A memory budget calculator (`budget/`) that decomposes a GPU-memory
   footprint into named buckets (params, grads, optimizer state,
   activations, framework overhead, headroom) using the FSDP2 /
   AdamW standard identities.
2. An integration of PyTorch's activation checkpointing APIs
   (`torch.utils.checkpoint.checkpoint`[^ckpt] and the
   `selective_checkpoint_context_fn` policy[^selective]) plus a
   sequence-packing dataloader that packs multiple short sequences
   into a single fixed-length sample, with a block-causal attention
   mask.
3. A `budget_plan.md` that shows the decomposition before and after
   each lever is applied, with the predicted vs measured memory for
   each config, and a rubric for when to use which lever.

APIs and identities come from the PyTorch activation-checkpoint
docs,[^ckpt] the PyTorch selective-activation-checkpoint note,[^selective]
the ZeRO / FSDP optimizer memory accounting,[^zero] and the FSDP2
`fully_shard` documentation.[^fsdp2] Numbers in the report are not
invented — the measured cells are produced by the learner's own run.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-04-checkpointing-and-packing-memory-budget/
├── budget/
│   ├── __init__.py
│   ├── identities.py    # params/grads/optim/activations identities
│   ├── calc.py          # the budget calculator
│   └── report.py
├── pack/
│   ├── __init__.py
│   ├── dataset.py       # bin-packing sampler
│   └── mask.py          # block-causal mask builder
├── trainer.py           # trainer wired for ckpt + packing
├── bench/
│   ├── probe_memory.sh  # measure peak across configs
│   └── pack_vs_pad.sh   # throughput: packed vs padded
├── budget_plan.md
└── README.md
```

### 2.2 The memory budget identities

For a model with non-embedding parameter count `N`, number of layers
`L`, hidden size `H`, attention heads `A`, sequence length `S`, and
per-GPU micro-batch `B`:

```
# bytes/param varies by dtype: bf16=2, fp16=2, fp8=1, fp32=4
P_bytes  = N * bytes_per_param            # parameter memory
G_bytes  = N * bytes_per_grad             # gradient memory
O_bytes  = N * bytes_per_optim            # Adam m + v in fp32 = 8N
                                          # (8 bytes/param)[^zero]

# With FSDP2 full sharding across W ranks (ZeRO-3 equivalent):
P_sharded = P_bytes / W
G_sharded = G_bytes / W                   # sharded at gradient reduce-scatter
O_sharded = O_bytes / W                   # sharded across W

# Activation memory (dense transformer, no recompute, bf16 activations):
#   ~ 2 bytes/elem * L * B * S * H * (c1 + c2 * A * S / H)
# standard Megatron-LM identity[^megatron]; c1 ~ 34 (heuristic for
# forward activations saved for backward), c2 ~ 5 captures the
# attention-score cache. Exact constants are model-dependent.
A_bytes ≈ bytes_per_activation * L * B * S * H * (34 + 5 * A * S / H)

# Activation checkpointing (full recompute at every layer):
A_bytes_ckpt ≈ 2 bytes/elem * L * B * S * H
# (one residual stream per layer only, everything else recomputed in bwd)[^ckpt]
```

The calculator that encodes these identities:

```python
# budget/identities.py
from dataclasses import dataclass


_BYTES = {
    "fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1,
}


@dataclass(frozen=True)
class ModelShape:
    N: int        # non-embedding params
    L: int        # layers
    H: int        # hidden
    A: int        # attention heads


def param_bytes(shape: ModelShape, dtype: str) -> int:
    return shape.N * _BYTES[dtype]


def grad_bytes(shape: ModelShape, dtype: str) -> int:
    return shape.N * _BYTES[dtype]


def adamw_optim_bytes(shape: ModelShape) -> int:
    """AdamW moments stored in fp32: m (4 bytes) + v (4 bytes) + master (4 bytes)
    when autocast is used = 12 bytes/param in the common mixed-precision setup.

    ZeRO accounting: Rajbhandari et al. report 12 bytes/param for the
    classic fp16 mixed-precision Adam state[^zero]. For pure-bf16
    training without fp32 master, it drops to 8 bytes/param.
    """
    return shape.N * 12


def activations_full_bytes(shape: ModelShape, B: int, S: int,
                           act_dtype: str = "bf16") -> int:
    """Dense transformer activation footprint without recompute.

    Uses the Megatron-LM identity with heuristic constants; downstream
    code should compare predicted vs measured and correct the constants
    for the specific model.[^megatron]
    """
    bpe = _BYTES[act_dtype]
    # 34 + 5 * A * S / H captures per-layer saved tensors + attention
    # scores. For GQA/MQA or FlashAttention, the attention term drops
    # because the attention-score tensor is not materialized.[^megatron]
    return bpe * shape.L * B * S * shape.H * int(34 + 5 * shape.A * S / shape.H)


def activations_full_ckpt_bytes(shape: ModelShape, B: int, S: int,
                                act_dtype: str = "bf16") -> int:
    """Full activation-checkpointing: only residual stream kept per layer."""
    bpe = _BYTES[act_dtype]
    return bpe * shape.L * B * S * shape.H


def activations_selective_bytes(shape: ModelShape, B: int, S: int,
                                keep_frac: float,
                                act_dtype: str = "bf16") -> int:
    """Selective: keep a fraction `keep_frac` of per-layer tensors."""
    if not 0.0 <= keep_frac <= 1.0:
        raise ValueError("keep_frac must be in [0, 1]")
    full = activations_full_bytes(shape, B, S, act_dtype)
    ckpt = activations_full_ckpt_bytes(shape, B, S, act_dtype)
    return int(ckpt + keep_frac * (full - ckpt))
```

### 2.3 The budget calculator

```python
# budget/calc.py
from dataclasses import dataclass

from .identities import (
    ModelShape, param_bytes, grad_bytes, adamw_optim_bytes,
    activations_full_bytes, activations_full_ckpt_bytes,
    activations_selective_bytes,
)


@dataclass(frozen=True)
class Buckets:
    params: int
    grads: int
    optim: int
    activations: int
    framework_overhead: int = 2 * 1024 * 1024 * 1024  # 2 GB headroom[^fsdp2]

    @property
    def total(self) -> int:
        return (self.params + self.grads + self.optim + self.activations
                + self.framework_overhead)


def plan(
    shape: ModelShape, *, B: int, S: int,
    param_dtype: str, act_dtype: str,
    fsdp_world: int,
    ckpt_policy: str = "none",     # "none" | "full" | "selective"
    selective_keep_frac: float = 0.3,
) -> Buckets:
    """Predict per-GPU bytes for the config.

    `fsdp_world` = number of ranks the shard is split across. With
    FSDP2 `fully_shard`, params / grads / optim divide by this at the
    shard granularity.[^fsdp2]
    """
    p = param_bytes(shape, param_dtype) // fsdp_world
    g = grad_bytes(shape, param_dtype) // fsdp_world
    o = adamw_optim_bytes(shape) // fsdp_world
    if ckpt_policy == "none":
        a = activations_full_bytes(shape, B, S, act_dtype)
    elif ckpt_policy == "full":
        a = activations_full_ckpt_bytes(shape, B, S, act_dtype)
    elif ckpt_policy == "selective":
        a = activations_selective_bytes(shape, B, S, selective_keep_frac, act_dtype)
    else:
        raise ValueError(ckpt_policy)
    return Buckets(params=p, grads=g, optim=o, activations=a)
```

### 2.4 Activation checkpointing — the three policies

```python
# excerpt from trainer.py
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
import torch
import torch.nn as nn


class CheckpointedBlock(nn.Module):
    """Wrap a transformer block in `torch.utils.checkpoint.checkpoint`.

    `use_reentrant=False` is the stable choice[^ckpt]: the reentrant
    version is scheduled for deprecation and interacts poorly with
    `torch.compile`.
    """

    def __init__(self, block: nn.Module, policy: str = "full"):
        super().__init__()
        self.block = block
        self.policy = policy

    def forward(self, x):
        if self.policy == "none":
            return self.block(x)
        if self.policy == "full":
            return checkpoint(self.block, x, use_reentrant=False)
        if self.policy == "selective":
            # Selective: don't recompute matmul outputs (expensive), do
            # recompute pointwise ops (cheap). Policy function returns
            # True for ops to STORE, False for ops to RECOMPUTE.[^selective]
            def policy_fn(ctx, op, *args, **kwargs):
                recomputable = {
                    torch.ops.aten.gelu.default,
                    torch.ops.aten.silu.default,
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.add.Tensor,
                }
                return op not in recomputable
            ctx_fn = create_selective_checkpoint_contexts(policy_fn)
            return checkpoint(self.block, x, use_reentrant=False, context_fn=ctx_fn)
        raise ValueError(self.policy)
```

Tradeoff: full recompute doubles the forward FLOPs of a layer; the
HFU-vs-MFU accounting from ex-1 applies. Selective lets the learner
trade a smaller memory saving for a smaller throughput cost — store
expensive-to-recompute ops, recompute cheap-to-recompute ops.[^selective]

### 2.5 Sequence packing

Padding wastes compute proportional to the padding fraction. For
pre-training data with heavy length skew, packing multiple short
sequences into one fixed-length sample recovers most of the lost
compute — as long as the attention mask treats the packed boundary
as a document boundary.[^packing-hf]

```python
# pack/dataset.py
from dataclasses import dataclass, field


@dataclass
class PackedSample:
    tokens: list[int]
    doc_ids: list[int]              # 0..K-1, one per packed document
    doc_lengths: list[int] = field(default_factory=list)


def greedy_pack(docs: list[list[int]], pack_len: int) -> list[PackedSample]:
    """First-fit-decreasing bin packing by length.

    Standard recipe: sort documents by length descending; for each,
    place in the first open sample that still fits; otherwise open a
    new sample. Guarantees pack_fill_rate ≥ 1 - longest/pack_len in
    the worst case, and in practice 0.95+ for most pre-training mixes.
    """
    samples: list[PackedSample] = []
    doc_counter = 0
    for d in sorted(docs, key=len, reverse=True):
        if len(d) > pack_len:
            d = d[:pack_len]            # truncate oversized to pack_len
        placed = False
        for s in samples:
            if len(s.tokens) + len(d) <= pack_len:
                s.doc_ids.extend([doc_counter] * len(d))
                s.tokens.extend(d)
                s.doc_lengths.append(len(d))
                doc_counter += 1
                placed = True
                break
        if not placed:
            s = PackedSample(tokens=list(d),
                             doc_ids=[doc_counter] * len(d),
                             doc_lengths=[len(d)])
            samples.append(s)
            doc_counter += 1
    return samples
```

And the block-causal mask:

```python
# pack/mask.py
import torch


def block_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build a (S, S) boolean mask: attend iff same doc AND causal.

    doc_ids: (B, S) long tensor.
    Returns: (B, 1, S, S) additive mask with 0.0 for allowed, -inf for blocked.
    Without the doc-boundary term, packed sequences leak cross-document
    attention and the pre-training signal is corrupted.
    """
    B, S = doc_ids.shape
    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)        # (B, S, S)
    tri = torch.ones(S, S, device=doc_ids.device, dtype=torch.bool).tril()
    allowed = same_doc & tri.unsqueeze(0)                             # (B, S, S)
    mask = torch.where(allowed, 0.0, float("-inf"))
    return mask.unsqueeze(1)                                           # (B, 1, S, S)
```

Note: FlashAttention v2 / v3 and the SDPA `FLASH_ATTENTION` backend
do not accept arbitrary additive masks[^sdpa] — for packed training
with FlashAttention, use its `*_varlen_*` entry points (which take
cumulative sequence lengths instead of a full mask).[^fa-repo]

```python
# excerpt — varlen flash_attn for packed training
from flash_attn import flash_attn_varlen_func

def packed_attn(q, k, v, cu_seqlens, max_seqlen):
    """Packed flash_attn.
    cu_seqlens: (K+1,) cumulative doc lengths within the packed sample.
    """
    return flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
        causal=True,
    )
```

### 2.6 `budget_plan.md`

```markdown
# Memory budget plan — <run id>

## 1. Target
- GPU: <e.g. H100 80 GB>
- Per-GPU memory budget: <e.g. 72 GB usable after framework overhead>
- Model shape: N=<N>, L=<L>, H=<H>, A=<A>
- Target S: <S>  Target B_micro: <B>
- Precision: param_dtype=<bf16>, act_dtype=<bf16>
- Parallelism: FSDP2 fully_shard, world=<W>

## 2. Baseline decomposition (no ckpt, no packing)
| Bucket | Predicted MB | Measured MB |
|---|---|---|
| params (sharded) | ... | ... |
| grads (sharded) | ... | ... |
| optim (sharded) | ... | ... |
| activations | ... | ... |
| framework overhead | ... | ... |
| **total** | ... | ... |
| budget | <72 GB> | — |
| **over** | <delta MB> | — |

If predicted < measured by >10%, revisit activation constants — the
Megatron identity is a template, not a law[^megatron].

## 3. Levers (apply in order, measure after each)
Progression is cheapest → most expensive in throughput cost:

| Lever | Memory saved | Throughput cost | When to pick |
|---|---|---|---|
| L1: reduce B_micro + grad accumulate | linear in B | small (optimizer fires less often) | first lever; preserves MFU |
| L2: enable sequence packing at same S | 0 (same memory), up to 2× throughput | none (varlen flash) | second lever when data has length skew |
| L3: selective activation checkpoint | 40-60% activation memory | ~5-10% step time[^selective] | third lever |
| L4: full activation checkpoint | ~90% activation memory | ~25% step time (one extra forward)[^ckpt] | fourth lever |
| L5: FSDP2 CPU offload for params / optim | large | high (PCIe bandwidth-bound) | last-resort |

## 4. Chosen config
- Levers applied: <e.g. L1 + L2 + L3 with keep_frac=0.3>
- Predicted per-GPU peak: <X MB>
- Measured per-GPU peak: <Y MB>
- Step time: <ms>  Tokens/s: <...>  MFU (from ex-1 calc): <...%>

## 5. Rejected configs
- Config A (full ckpt + B=1): fits in budget but step time regresses
  by <X%>; MFU drops from <Y%> to <Z%>. Rejected.
- Config B (CPU offload + no ckpt): PCIe bandwidth-bound, step time
  2× worse. Rejected.
```

## 3. Validation steps

1. **Budget identities pass tests.** `pytest tests/test_identities.py`
   checks that `adamw_optim_bytes == 12N` for mixed-precision AdamW
   (matches ZeRO accounting[^zero]) and that the activation identity
   scales linearly in `B` and `L` at fixed `(S, H, A)`.
2. **Predicted ≈ measured peak.** Run `bench/probe_memory.sh` which
   invokes the trainer at each config and prints
   `torch.cuda.max_memory_allocated()` at step 20 (post-warmup). The
   measured peak should be within ±15% of the predicted peak; larger
   deltas indicate framework-overhead drift or a wrong activation
   constant for this model.
3. **Checkpointing is actually enabled.** With `--ckpt-policy=full`,
   the forward FLOPs count (measured via Kineto) should roughly match
   `(1 + 1) * forward_flops_no_ckpt` (one extra forward recompute).[^ckpt]
   If forward FLOPs are unchanged, the checkpoint wrapper is not firing.
4. **Selective policy keeps matmuls.** In the selective policy, the
   Kineto trace should show ~1× matmul FLOPs (not 2×) and ~2×
   pointwise FLOPs (GELU recomputed).[^selective]
5. **Packing does not leak.** Train on packed data; check the
   attention mask `allowed` tensor on a sample batch has the expected
   block-diagonal + lower-triangular structure. Cross-document
   attention weights must be zero.[^packing-hf]
6. **Pack-fill rate.** Run packing on the real dataset; report the
   average fill rate (tokens / pack_len). A fill rate under 90%
   indicates the pack length is too large for the length distribution —
   reduce it, or data is already near-fixed-length (packing redundant).

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Identities | params, grads, optim identities match ZeRO accounting (12N for mixed precision)[^zero] | 1 |
| FSDP2 sharding | `fully_shard` used, per-bucket divisions by world size justified[^fsdp2] | 1 |
| Activation identity | Uses the Megatron identity, acknowledges heuristic constants, compares predicted vs measured[^megatron] | 2 |
| `use_reentrant=False` | PyTorch checkpoint called with `use_reentrant=False`; rationale cited[^ckpt] | 1 |
| Selective policy | Correct distinction: STORE expensive-to-recompute, RECOMPUTE cheap-to-recompute[^selective] | 2 |
| Packing mask | Block-causal mask prevents cross-document leakage; verified on a batch | 2 |
| Varlen flash integration | Packed training uses `flash_attn_varlen_func` (not a dense mask with FLASH_ATTENTION)[^fa-repo] | 1 |
| Lever ordering | Cheapest-first (B, then pack, then selective, then full, then offload); rationale cited | 1 |
| Predicted ≈ measured | ±15% agreement OR the delta is explained in the report | 2 |
| MFU reported | Final config MFU reported from the ex-1 calculator, with correct peak for the dtype | 1 |
| Rejected configs | At least 2 rejected configs with measured reason | 1 |

Pass ≥ 11/15. Auto-fail if the trainer still OOMs at the "chosen"
config, if cross-document attention leakage is present, or if the
final config reports a value with no measurement.

## 5. Common mistakes

- **Treating the activation identity as exact.** The Megatron constants
  are heuristics; models with GQA/MQA, FlashAttention (no materialized
  score tensor), or RoPE have different activation footprints. Predict
  first, measure second, correct the constant for the model.[^megatron]
- **`use_reentrant=True`.** The reentrant checkpoint backend has known
  issues with autograd gradient-hook ordering and does not compose
  with `torch.compile`. New code should use the non-reentrant path.[^ckpt]
- **Checkpointing then wondering why MFU dropped.** Activation
  checkpointing turns the forward into "forward + extra recompute
  forward". That is wasted work by the MFU definition — HFU goes up,
  MFU is unchanged. The ex-1 MFU calculator already handles this
  via its `recompute_fraction` parameter.[^ckpt]
- **Packing with a plain causal mask.** Omitting the doc-id block
  component means packed token 0 of doc B attends to doc A's tokens,
  corrupting the loss. The mask must AND in the doc-identity term.
- **Packing + FLASH_ATTENTION with a dense mask.** PyTorch SDPA's
  FLASH_ATTENTION backend ignores arbitrary additive masks; the
  packed-sample mask silently has no effect. Use `flash_attn_varlen_*`
  with `cu_seqlens` instead.[^fa-repo]
- **Packing when sequences are already fixed-length.** If the dataset
  is already padded to `S` (e.g., many fine-tuning tasks), packing
  adds complexity for no fill-rate gain. Skip it.
- **Choosing B=1 before trying selective checkpoint.** Dropping `B`
  to 1 shrinks activation memory but also shrinks matmul arithmetic
  intensity; MFU falls. Selective checkpointing usually hits the
  memory budget at a lower throughput cost than `B=1`.[^selective]
- **CPU offload as the first lever.** Offload trades GPU memory for
  PCIe bandwidth. On most training steps this is a 2× step-time
  regression. Treat it as last-resort, not first-resort.[^fsdp2]
- **No sharding assumption in predictions.** The budget calculator
  must divide params/grads/optim by `fsdp_world`; not doing so
  double-counts memory and defaults every config to "too large".[^fsdp2]

## 6. References

- PyTorch `torch.utils.checkpoint.checkpoint` reference (non-reentrant
  path).[^ckpt]
- PyTorch selective activation checkpoint note
  (`create_selective_checkpoint_contexts`).[^selective]
- PyTorch FSDP2 `fully_shard` reference.[^fsdp2]
- Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training
  Trillion Parameter Models" — the 12-bytes-per-param mixed-precision
  AdamW accounting.[^zero]
- Korthikanti et al., "Reducing Activation Recomputation in Large
  Transformer Models" (Megatron) — activation-memory identity.[^megatron]
- Hugging Face packing guide — FFD bin packing + block-causal mask.[^packing-hf]
- FlashAttention repository — `flash_attn_varlen_func` for packed
  training.[^fa-repo]
- PyTorch SDPA reference — mask-support limitations of the
  FLASH_ATTENTION backend.[^sdpa]

[^ckpt]: PyTorch, `torch.utils.checkpoint.checkpoint` — https://pytorch.org/docs/stable/checkpoint.html
[^selective]: PyTorch, "Selective Activation Checkpointing" — https://pytorch.org/docs/stable/checkpoint.html#torch.utils.checkpoint.create_selective_checkpoint_contexts
[^fsdp2]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
[^zero]: Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", arXiv:1910.02054 — https://arxiv.org/abs/1910.02054
[^megatron]: Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models", arXiv:2205.05198 — https://arxiv.org/abs/2205.05198
[^packing-hf]: Hugging Face, "Example packing for efficient training" — https://huggingface.co/docs/transformers/perf_train_gpu_one#data-preloading
[^fa-repo]: Dao-AILab, FlashAttention repository (`flash_attn_varlen_func` section) — https://github.com/Dao-AILab/flash-attention
[^sdpa]: PyTorch, `torch.nn.functional.scaled_dot_product_attention` — https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
