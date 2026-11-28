# exercise-02 — Parallelism-Strategy Selection Rubric — Solution

## 1. Solution overview

The exercise asks the learner to build a rubric that, given a model
configuration and a cluster, picks a parallelism *combination* — DDP, FSDP,
tensor parallel (TP), pipeline parallel (PP), sequence/context parallel
(SP/CP), and optionally expert parallel (EP) — and defends the choice.

This solution provides: (a) the sizing math the rubric is anchored on,
(b) a decision tree that composes strategies, (c) one worked example, and
(d) a grading rubric to evaluate student submissions.

Terminology and memory formulas follow the PyTorch FSDP and Megatron-LM
documentation.[^fsdp2][^fsdp-paper][^megatron-paper][^nemo-mcore]

## 2. Implementation

The subsections below implement the rubric itself: the sizing math it is
anchored on, the decision tree that composes strategies, the rationale for
each placement, and a worked example.

### 2.1 The sizing math the rubric is anchored on

Call `P` the number of parameters in the model, `H` the hidden size, `L` the
number of transformer layers, `S` the sequence length, and `B` the
per-GPU micro-batch size.

Per-GPU memory needed by a mixed-precision Adam training step, before any
parallelism:

| Component | Bytes/param | Comment |
|---|---|---|
| fp16/bf16 model weights | 2 P | the compute copy |
| fp32 master weights | 4 P | Adam needs fp32 |
| fp32 Adam `m` | 4 P | first moment |
| fp32 Adam `v` | 4 P | second moment |
| fp16/bf16 gradients | 2 P | reduced each step |
| **Subtotal (state)** | **16 P** | |
| Activations | ≈ L · B · S · H · C | C is per-layer activation factor; grows with recompute setting |

The "16 P bytes" figure for Adam state is the one cited in the ZeRO paper
and the DeepSpeed documentation, which both PyTorch FSDP and Megatron
reference for sizing.[^zero-paper]

With these numbers in hand, the rubric is a sequence of "does X still fit?"
checks.

### 2.2 Decision tree

```
                 ┌─ model+optim state fits in 1 GPU with room for acts?
                 │
             yes ├── Use plain DDP.
                 │   Add activation checkpointing if acts are the bottleneck.
                 │
             no  ├─ model+optim state fits across intra-node (8×) via sharding?
                 │
             yes ├── Use FSDP2 (shard across the node).
                 │   Add activation checkpointing + mixed precision.
                 │   Scale out by replicating FSDP groups (2D: FSDP × DDP).
                 │
             no  ├─ a single transformer layer's activations too big for 1 GPU?
                 │
             yes ├── Add Tensor Parallel inside a node (NVLink-sized group).
                 │   TP shards the matmul; keeps comm on NVLink.
                 │
             no  ├─ model too deep to fit on intra-node TP × FSDP?
                 │
             yes ├── Add Pipeline Parallel across nodes.
                 │   Use 1F1B or interleaved schedule; size micro-batches to
                 │   amortize the bubble.
                 │
             no  └─ sequence length is the dominant activation cost?
                 │
             yes └── Add Sequence/Context Parallel on the S dim.
```

The rubric composes strategies — you rarely pick exactly one. A typical
large-scale configuration from the Megatron-LM paper is
`TP (intra-node) × PP (across stages) × DP (across replicas)`; FSDP replaces
DP when the DP-replica memory itself is too big.[^megatron-paper][^megatron-sc21]

### 2.3 Why each strategy is placed where it is

- **DDP first.** It is the cheapest in developer time and has the smallest
  per-step communication (a single all-reduce per bucket; see exercise-01).
  It wastes no headroom on parameter sharding, so it is strictly preferable
  when the state fits.
- **FSDP2 next.** `fully_shard` shards parameters, grads, and optimizer
  state across the DP group; peak memory drops roughly by `world_size`.
  Cost: an all-gather on parameters for each block in forward, another in
  backward, and a reduce-scatter on gradients — more comm than DDP, which is
  why FSDP is second, not first.[^fsdp2]
- **TP inside the node.** TP shards individual matmuls (see exercise-05).
  Every matmul has an all-reduce (or all-gather + reduce-scatter when SP is
  layered on). You want those collectives on NVLink, not the slower
  inter-node fabric. This is the reason TP is almost always sized ≤ the
  NVLink domain (typically 8 on HGX / DGX-H100 nodes).[^megatron-paper]
- **PP across nodes.** Pipeline cuts the model depth-wise into stages.
  Activations cross stage boundaries exactly once per layer per step, so
  stage-to-stage traffic is small compared to TP — it tolerates slower links.
  Cost: a bubble proportional to `(PP - 1) / num_microbatches`.[^megatron-sc21]
- **Sequence/Context parallel.** Shards the sequence dimension of
  activations, which is the dominant memory term when `S` is large (long
  context). Composable with TP (Korthikanti et al., Megatron SP).[^megatron-sp]
- **Expert parallel.** For MoE only — shards experts across GPUs with
  all-to-all. Out of scope unless the model is MoE.

### 2.4 Worked example

**Scenario.** 13 B dense LLM, `H = 5120`, `L = 40`, `S = 8192`, global batch
= 2 M tokens, 32 × H100 80 GB connected by NVLink intra-node (8-way) and
400 Gb IB inter-node (4 nodes).

Step 1 — Can DDP fit? Optimizer state alone = 16 × 13e9 = 208 GB ≫ 80 GB.
→ **No DDP.**

Step 2 — Can FSDP2 across 32 ranks hold state? 208 / 32 ≈ 6.5 GB of model
state per GPU. That fits. But the single-layer activation for `S = 8192`,
`B = 1` is also large (roughly `L · B · S · H` floats per layer kept for
backward) — we check whether a single rank can hold even one transformer
layer's activations. On an 80 GB H100 with recompute enabled, yes, but it is
tight. → **FSDP2 alone is feasible.**

Step 3 — Do we want TP anyway? Yes: TP=2 inside the node shrinks each
matmul's activation by half, and the comm stays on NVLink. This leaves
`world_size / TP = 16` ranks for FSDP sharding, which still fits.
→ **Final shape: TP=2 × FSDP=16, activation checkpointing on, bf16 compute
with fp32 master weights.**

Step 4 — Would PP help? Not at this scale. PP buys depth-wise capacity we do
not need, and it introduces a pipeline bubble. Skip PP; revisit at ≥ 70 B.

The rubric produced a defensible, scale-appropriate answer in four steps.

## 3. Validation steps

A learner's rubric is validated by running it on a *held-out* scenario and
checking three things.

1. **Memory feasibility.** Plug the chosen shape into the per-GPU memory
   formula; confirm the sum of state + activations + a 10–20 % overhead
   headroom is ≤ GPU HBM. If it exceeds HBM, the rubric failed.
2. **Collective placement.** Confirm that TP groups live inside the NVLink
   domain and that PP crosses only the slowest acceptable link. A rubric
   that puts TP across InfiniBand will produce a correct training run but a
   terrible one.
3. **Bubble / overhead sanity check.** For the pipeline bubble: verify
   `num_microbatches ≥ 4 × PP` to keep the bubble under ~20 %. For FSDP:
   verify there is enough compute per layer to hide the all-gather —
   otherwise FSDP's advantage is erased by comm time.[^megatron-sc21][^fsdp2]

Optional empirical validation: run one micro-step and inspect
`nvidia-smi --query-gpu=memory.used` plus `torch.profiler` for the predicted
collectives. This is not required to pass the exercise, but it is strongly
recommended before committing a config to a long training run.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| State sizing | Uses 16 P bytes (or an equivalent derivation) for Adam state. | 1 |
| Activation sizing | Accounts for L · B · S · H and recompute setting. | 1 |
| Topology awareness | TP placed inside the NVLink domain; inter-node reserved for DP/FSDP/PP. | 2 |
| Composition | Chooses a *combination* when needed, not a single strategy. | 1 |
| Developer cost | Flags that TP/PP are more code-invasive than FSDP, used only when needed. | 1 |
| PP bubble | Mentions bubble = (PP-1)/num_microbatches and the mitigation. | 1 |
| FSDP cost | Mentions that FSDP trades an all-gather + reduce-scatter per block for reduced memory. | 1 |
| Worked example | Numbers are internally consistent and the final shape fits the HBM budget. | 2 |

Suggested cut: 7/10 = pass, 10/10 = distinction. Fail if the learner lands
on a shape whose state alone exceeds per-GPU HBM, or places TP across IB.

## 5. Common mistakes

- **Starting with TP + PP for mid-sized models.** TP and PP are the
  heaviest-maintenance strategies. Start with DDP, then FSDP, before
  reaching for sharded matmuls.
- **Sizing TP larger than NVLink.** Megatron-LM's SC'21 paper is explicit
  that TP should not cross node boundaries in typical HGX topologies; the
  all-reduce traffic saturates IB immediately.[^megatron-sc21]
- **Forgetting the pipeline bubble.** A PP = 8 configuration with only 8
  micro-batches per step has an ~44 % bubble and often underperforms a
  shallower FSDP-only config.
- **Treating FSDP as "free" vs DDP.** FSDP shards state *at the cost* of
  extra comm per forward/backward block. If the model fits in DDP, FSDP is
  typically slower per step.
- **Double-counting optimizer state.** Mixed-precision training keeps fp32
  master weights *and* bf16 compute weights. Students who count only the
  compute copy under-estimate state by ~2×.
- **Picking a config without a bubble/overlap budget.** A rubric that only
  asks "does it fit?" produces configs that fit but run at 20 % MFU. The
  comm / overlap check in Validation step 3 is what separates a passable
  answer from a good one.

## 6. References

- PyTorch, `torch.distributed.fsdp.fully_shard` reference and the FSDP2 blog
  post — authoritative on per-parameter sharding and its comm shape.[^fsdp2]
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion
  Parameter Models*, SC '20 — source for the 16-bytes-per-param figure and
  the partitioning taxonomy that FSDP implements.[^zero-paper]
- Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language
  Models Using Model Parallelism* — defines tensor-parallel MLP and
  attention shapes.[^megatron-paper]
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU
  Clusters Using Megatron-LM*, SC '21 — the TP × PP × DP composition used in
  the decision tree.[^megatron-sc21]
- Korthikanti et al., *Reducing Activation Recomputation in Large
  Transformer Models* — introduces Megatron's sequence parallelism.[^megatron-sp]
- NVIDIA NeMo / Megatron-Core documentation on parallelism composition.[^nemo-mcore]

[^fsdp2]: PyTorch, `torch.distributed.fsdp.fully_shard` — https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
[^fsdp-paper]: Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel", VLDB 2023 — https://arxiv.org/abs/2304.11277
[^zero-paper]: Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", SC 2020 — https://arxiv.org/abs/1910.02054
[^megatron-paper]: Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", 2019 — https://arxiv.org/abs/1909.08053
[^megatron-sc21]: Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", SC 2021 — https://arxiv.org/abs/2104.04473
[^megatron-sp]: Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models", 2022 — https://arxiv.org/abs/2205.05198
[^nemo-mcore]: NVIDIA Megatron-Core documentation — https://docs.nvidia.com/megatron-core/
