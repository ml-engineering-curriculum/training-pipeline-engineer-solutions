# exercise-05 — Megatron-Style Tensor-Parallel Port — Solution

## 1. Solution overview

The exercise asks the learner to port a plain single-process transformer MLP
and attention block to the Megatron-LM tensor-parallel (TP) shape: column-
parallel linear + row-parallel linear in the MLP, head-sharded Q/K/V with a
row-parallel output projection in attention. The port must:

1. Implement `f` and `g` conjugate communication operators.
2. Implement `ColumnParallelLinear` and `RowParallelLinear`.
3. Compose them into a working TP MLP and a TP attention block.
4. Prove correctness against a single-GPU reference.

All shapes and collectives follow the original Megatron-LM paper
(Shoeybi et al.) and the PyTorch `distributed.tensor.parallel` reference,
which implements the same algebra using DTensor.[^megatron-paper][^tp-pytorch]

## 2. Implementation

The subsections below implement the port: the `f`/`g` operators, the
`ColumnParallelLinear` and `RowParallelLinear` layers, the TP MLP and TP
attention blocks they compose into, and the initialization parity required
to match a single-GPU reference.

### 2.1 The `f` and `g` operators

Megatron's tensor parallelism hinges on two autograd-aware communication
operators that are conjugates of each other:[^megatron-paper]

- `f`: identity in forward, all-reduce in backward.
- `g`: all-reduce in forward, identity in backward.

Reference implementation:

```python
# tp_ops.py
import torch
import torch.distributed as dist

class _CopyToModelParallelRegion(torch.autograd.Function):
    """f: identity fwd, all-reduce bwd."""
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, g):
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.group)
        return g, None

class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """g: all-reduce fwd, identity bwd."""
    @staticmethod
    def forward(ctx, x, group):
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
        return x

    @staticmethod
    def backward(ctx, g):
        return g, None

def f(x, group):
    return _CopyToModelParallelRegion.apply(x, group)

def g(x, group):
    return _ReduceFromModelParallelRegion.apply(x, group)
```

Why two operators and not one all-reduce? Because the forward collective
lives on one side of the block and the backward collective lives on the
other. In the MLP, `f` sits before the first linear (cheap: just an
identity in fwd, all-reduce of `dX` in bwd), and `g` sits after the second
linear (all-reduce of the partial sums in fwd, identity in bwd).

### 2.2 `ColumnParallelLinear`

For `Y = X @ A`, split `A` along its *output* columns into `A = [A_1 | A_2 |
... | A_p]` with `A_i` of shape `[in_features, out_features / p]`. Each rank
`i` holds `A_i` and computes `Y_i = X @ A_i`. Concatenation across ranks
yields `Y = [Y_1 | Y_2 | ... | Y_p]`.

```python
# column_parallel_linear.py
import torch
from torch import nn
from .tp_ops import f

class ColumnParallelLinear(nn.Module):
    """Y = X @ A; A is split column-wise across the TP group."""
    def __init__(self, in_features, out_features, group, bias=True,
                 gather_output=False):
        super().__init__()
        world = group.size()
        assert out_features % world == 0, \
            f"out_features={out_features} not divisible by TP size {world}"
        self.group = group
        self.gather_output = gather_output
        self.local_out = out_features // world

        self.weight = nn.Parameter(
            torch.empty(self.local_out, in_features)
        )
        self.bias = (
            nn.Parameter(torch.empty(self.local_out)) if bias else None
        )
        # init is the user's responsibility; use a seeded init that produces
        # the same result as initing the un-sharded weight and slicing.

    def forward(self, x):
        # f: all-reduce in backward only. Required so dX sums across ranks.
        x = f(x, self.group)
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.gather_output:
            # Rare: only needed if the next op is NOT a row-parallel linear.
            y_list = [torch.empty_like(y) for _ in range(self.group.size())]
            torch.distributed.all_gather(y_list, y, group=self.group)
            y = torch.cat(y_list, dim=-1)
        return y
```

Notes:

- `gather_output=False` is the default in Megatron because the next layer
  is typically a `RowParallelLinear` that *consumes* a column-sharded input
  directly — no gather is needed.[^megatron-paper]
- Bias is replicated on every rank in Megatron's implementation; this is
  cheap because the bias is a `[out_features]` vector.

### 2.3 `RowParallelLinear`

For `Y = X @ A`, split `A` along its *input* rows into
`A = [A_1; A_2; ...; A_p]` with `A_i` of shape
`[in_features / p, out_features]`. The input to a row-parallel linear is
expected to already be column-sharded (produced by a preceding
`ColumnParallelLinear`), so rank `i` holds `X_i` of shape
`[..., in_features / p]`. Each rank computes `Y_i = X_i @ A_i`, which is a
*partial sum*; the all-reduce completes it.

```python
# row_parallel_linear.py
import torch
from torch import nn
from .tp_ops import g

class RowParallelLinear(nn.Module):
    """Y = X @ A; A is split row-wise; X is expected pre-sharded."""
    def __init__(self, in_features, out_features, group, bias=True):
        super().__init__()
        world = group.size()
        assert in_features % world == 0, \
            f"in_features={in_features} not divisible by TP size {world}"
        self.group = group
        self.local_in = in_features // world

        self.weight = nn.Parameter(
            torch.empty(out_features, self.local_in)
        )
        # Bias is only applied once, on rank 0 or after the all-reduce,
        # to avoid adding it p times. Megatron applies it after g().
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

    def forward(self, x):
        # x is already sharded on the last dim.
        y_partial = torch.nn.functional.linear(x, self.weight, bias=None)
        # g: all-reduce in forward, identity in backward.
        y = g(y_partial, self.group)
        if self.bias is not None:
            y = y + self.bias
        return y
```

### 2.4 TP MLP

Megatron's MLP is the canonical composition: column-parallel → non-linearity
(no comm; the activation is applied element-wise on the column-sharded
hidden) → row-parallel → all-reduce via `g`.[^megatron-paper]

```python
# tp_mlp.py
import torch.nn as nn
from .column_parallel_linear import ColumnParallelLinear
from .row_parallel_linear import RowParallelLinear

class TPMlp(nn.Module):
    def __init__(self, hidden, ffn_hidden, group, activation=nn.GELU()):
        super().__init__()
        self.fc1 = ColumnParallelLinear(hidden, ffn_hidden, group,
                                        gather_output=False)
        self.act = activation
        self.fc2 = RowParallelLinear(ffn_hidden, hidden, group)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))
```

Communication cost per MLP call:

- Forward: 1 × all-reduce of hidden-size tensor (from `g` after fc2).
- Backward: 1 × all-reduce of hidden-size tensor (from `f` before fc1).

No other collectives are inserted — the activation is pointwise and the
intermediate `ffn_hidden` activations stay sharded along the last dim.

### 2.5 TP Attention

Split attention heads across the TP group. Q, K, V projections are
column-parallel (each rank holds a disjoint slice of heads); the output
projection is row-parallel. Softmax and the attention-matrix product run
locally on the head shard — no cross-rank communication inside the head.

```python
# tp_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .column_parallel_linear import ColumnParallelLinear
from .row_parallel_linear import RowParallelLinear

class TPAttention(nn.Module):
    def __init__(self, hidden, num_heads, group):
        super().__init__()
        world = group.size()
        assert num_heads % world == 0
        self.num_local_heads = num_heads // world
        self.head_dim = hidden // num_heads
        # Combined QKV projection, column-parallel: each rank gets
        # (num_local_heads * 3 * head_dim) output features.
        self.qkv = ColumnParallelLinear(
            hidden, 3 * hidden, group, gather_output=False
        )
        self.proj = RowParallelLinear(hidden, hidden, group)

    def forward(self, x):
        # x: [B, S, H]
        qkv = self.qkv(x)  # [B, S, 3 * local_heads * head_dim]
        B, S, _ = qkv.shape
        qkv = qkv.view(B, S, 3, self.num_local_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: [B, S, local_heads, head_dim]
        q = q.transpose(1, 2)        # [B, local_heads, S, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Local attention — no collective needed; each rank handles its own heads.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, S, -1)
        return self.proj(y)
```

Per attention call: 1 × all-reduce forward (`g` in `proj`) and 1 × all-reduce
backward (`f` in `qkv`), same shape as the MLP. A transformer block (MLP +
attention) therefore triggers 2 × all-reduce per forward and 2 × all-reduce
per backward — four all-reduces of hidden-sized tensors per layer. This is
the reason TP is kept intra-node: each all-reduce is a per-layer blocking
collective and must land on NVLink to avoid dominating step time (see
exercise-03 for the cost model).[^megatron-sc21]

### 2.6 Initialization parity

For the correctness test to match a single-GPU reference bit-for-bit (modulo
reduction order), the weights must be initialized as a slice of the
unsharded weight. A standard pattern:

```python
def init_column_parallel(linear, full_weight):
    world = linear.group.size()
    rank = linear.group.rank()
    chunk = full_weight.chunk(world, dim=0)[rank]  # split along out_features
    with torch.no_grad():
        linear.weight.copy_(chunk)
```

Row-parallel uses `chunk(world, dim=1)` on the *input* dimension.

## 3. Validation steps

A reference test harness (runnable with `torchrun --nproc_per_node=2`) must
check both numerical correctness and the expected collective count.

1. **Numerical parity.** Build the single-GPU reference block and a TP=2
   version from the same seeded unsharded weights (using the slicing init
   above). Push the same input through both and compare outputs with
   `torch.testing.assert_close(y_ref, y_tp, atol=1e-5, rtol=1e-4)`. The
   port passes iff the diff is within floating-point tolerance.
2. **Backward parity.** Compute `loss = y.sum()`, call backward on both
   graphs, and compare `grad(fc1.weight)` on the TP shard against the
   corresponding slice of the reference's gradient. Must match.
3. **Collective count.** Run with `NCCL_DEBUG=TRACE` (or
   `torch.profiler`) for a single forward+backward and confirm exactly
   two all-reduces per block in forward and two in backward (1 per MLP + 1
   per attention). An extra all-reduce means a redundant `gather_output`
   is enabled; a missing one means a `g` or `f` was dropped.
4. **Shape check.** Assert that Q/K/V output is `num_heads % tp == 0`
   divisible and that fc1 output is `ffn_hidden % tp == 0` divisible — the
   two most common runtime assertions that trip students.
5. **Compare to `torch.distributed.tensor.parallel`.** As a sanity check,
   write a second version using DTensor's `ColwiseParallel` and
   `RowwiseParallel` plans and verify the outputs match the hand-written
   port.[^tp-pytorch] This also surfaces the equivalence between Megatron
   and the DTensor-based implementation.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| `f` operator | Identity fwd, all-reduce bwd, implemented as an autograd function. | 1 |
| `g` operator | All-reduce fwd, identity bwd, implemented as an autograd function. | 1 |
| Column-parallel linear | Splits on output dim; forward has no all-gather unless requested. | 2 |
| Row-parallel linear | Splits on input dim; forward issues the `g` all-reduce; bias applied after reduce. | 2 |
| MLP composition | `ColumnParallel → activation → RowParallel`, no intermediate gather. | 1 |
| Attention composition | QKV column-parallel (head-sharded), output row-parallel; local attention. | 2 |
| Divisibility checks | Asserts `out_features % tp == 0`, `num_heads % tp == 0`. | 1 |
| Parity test | Script validates numerical match against a seeded single-GPU reference. | 2 |
| Collective count | Confirms 4 × all-reduce per full block per step (2 fwd + 2 bwd). | 1 |

Pass ≥ 10/13; distinction = 13/13. Fail outright if the row-parallel linear
is missing the `g` all-reduce (model will silently train on partial sums).

## 5. Common mistakes

- **Dropping the backward all-reduce.** Omitting `f` makes the forward
  look correct but silently biases gradients — each rank optimizes only
  its own column shard. The loss curve will diverge from the reference.
- **Adding the bias before `g`.** Applying bias on each rank and then
  all-reducing adds the bias `p` times. Apply bias after `g`, or scale by
  `1/p` on each rank before the reduce.
- **Gathering between every layer.** Setting `gather_output=True` on every
  `ColumnParallelLinear` doubles the comm and defeats the point of TP.
  Only gather if the next op cannot consume a sharded input.
- **Sharding heads across the embedding dim.** Heads must be sliced along
  the *head* dim, not the model-hidden dim; otherwise attention can't be
  computed locally per rank.
- **Forgetting divisibility.** `num_heads % tp` and `ffn_hidden % tp` must
  hold. Standard model configs (H100-era LLMs) use heads = 32 or 64, which
  divide evenly into TP sizes of 1, 2, 4, 8.
- **Placing the TP group across nodes.** TP's per-layer all-reduces are
  bandwidth- and latency-sensitive; across IB they dominate step time.
  Keep the TP group within the NVLink domain (see exercise-02).
- **Hand-sharding Q, K, V separately.** The three projections should be
  implemented as a single combined `3 * hidden`-output
  `ColumnParallelLinear` so the collective amortization and kernel launch
  match Megatron's. Three separate column-parallel linears triple the
  launch overhead.

## 6. References

- Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism*, 2019 — the source paper. Section 3 gives
  the `f` / `g` algebra and the MLP + attention compositions used here.[^megatron-paper]
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU
  Clusters Using Megatron-LM*, SC '21 — the TP × PP × DP composition and
  the rule that TP stays intra-node.[^megatron-sc21]
- PyTorch, `torch.distributed.tensor.parallel` reference — the DTensor
  implementation of `ColwiseParallel` and `RowwiseParallel`.[^tp-pytorch]
- NVIDIA Megatron-Core documentation — reference implementation of the same
  TP primitives in production.[^nemo-mcore]

[^megatron-paper]: Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", 2019 — https://arxiv.org/abs/1909.08053
[^megatron-sc21]: Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", SC 2021 — https://arxiv.org/abs/2104.04473
[^tp-pytorch]: PyTorch, `torch.distributed.tensor.parallel` — https://pytorch.org/docs/stable/distributed.tensor.parallel.html
[^nemo-mcore]: NVIDIA Megatron-Core documentation — https://docs.nvidia.com/megatron-core/
