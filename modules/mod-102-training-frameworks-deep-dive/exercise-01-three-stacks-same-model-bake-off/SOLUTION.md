# Exercise 01 — Three-Stacks Same-Model Bake-Off

Reference solution for a design-and-measurement exercise that asks you to train
the *same* model on three distinct training stacks — PyTorch FSDP2, DeepSpeed
ZeRO, and either NVIDIA Megatron-LM or NVIDIA NeMo — then decide which stack
your team should standardise on.

This document is deliberately framework-agnostic in its *decision* layer and
specific in its *measurement* layer: the point of the bake-off is a defensible
recommendation, not a leaderboard screenshot.

---

## 1. Solution overview

The exercise is a **design artifact**, not a one-shot implementation. The
deliverable is a short written report that:

1. Fixes a single reference model, dataset, and hardware topology.
2. Produces a matched run on each of three stacks under the same training
   recipe (optimizer, precision, batch, sequence length, learning rate).
3. Reports a small, pre-registered set of metrics for each run.
4. Reaches an explicit recommendation with the trade-offs named.

"Matched run" is the central concept. If you let each stack use its own
defaults (different micro-batch size, different precision, different attention
kernel) you are no longer comparing stacks — you are comparing *configurations*.

The worked example below uses a mid-size dense transformer (1.5B–7B parameter
class) on a single node of 8× data-center GPUs, because that keeps the exercise
runnable inside a budgeted lab and still exercises every lever the three stacks
actually differ on (sharding granularity, offload, kernel coverage, launcher).

---

## Implementation

The implementation deliverable for this exercise is the design artefact
described in §2 (Worked answer): matched per-stack configurations for PyTorch
FSDP2, DeepSpeed ZeRO, and Megatron-LM/NeMo, plus the pre-registered metrics
table and the decision rationale. The matched-run configs in §2.2 and the
report template in §2.4 are the concrete output a reviewer evaluates.

---

## 2. Worked answer

### 2.1 Pinning the controlled variables

Fix these **before** you touch any stack:

| Dimension | Pinned value (worked example) | Why pin it |
|---|---|---|
| Model architecture | Llama-style decoder, ~1.5B params, GQA | Common across all three stacks; avoids kernel gaps |
| Precision | bf16 weights, fp32 optimizer state | All three stacks support this configuration |
| Optimizer | AdamW, β=(0.9, 0.95), wd=0.1 | Available in every stack with identical semantics |
| Global batch | 1,048,576 tokens | Equal gradient signal per step |
| Sequence length | 4,096 | Matters for attention-kernel coverage |
| Dataset | Public pre-tokenized sample (e.g., SlimPajama subset) | Same shards, same order seed |
| Seed | 42 across data, init, dropout | Removes stochastic drift from the comparison |
| Topology | 1 node × 8 GPUs, NVLink intra-node | Smallest topology that stresses sharding paths |
| Wall-clock budget | 30 minutes of training per stack after a 5-minute warm-up | Steady-state regime, not startup regime |

Document any value you *cannot* match (e.g., a kernel that only ships in one
stack) as a **known asymmetry** in the report rather than silently tolerating
it.

### 2.2 Per-stack configuration (minimum spec)

The three stacks are configured to be as close to equivalent as their
public APIs allow.

**Stack A — PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`)**

- `fully_shard` applied per transformer block; root model wrapped last.
- `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)`.
- Activation checkpointing via `torch.utils.checkpoint` on each block.
- No parameter or optimizer offload (keep baseline on-device).
- Launcher: `torchrun --nnodes=1 --nproc_per_node=8`.
- Reference: PyTorch FSDP2 docs — <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>.

**Stack B — DeepSpeed ZeRO-3**

- `zero_optimization.stage: 3`, `overlap_comm: true`, `reduce_scatter: true`.
- `bf16.enabled: true`, `fp32_reduce_scatter: true` to match the FSDP2
  reduction precision.
- Activation checkpointing via DeepSpeed's `deepspeed.checkpointing`.
- No `offload_param` / `offload_optimizer` (baseline run; offload belongs in
  Exercise 03).
- Launcher: `deepspeed --num_gpus=8`.
- Reference: DeepSpeed ZeRO docs — <https://www.deepspeed.ai/tutorials/zero/>.

**Stack C — NVIDIA Megatron-LM *or* NeMo (choose one, document which)**

- Tensor-parallel degree = 1, pipeline-parallel degree = 1, data-parallel = 8
  for the matched run. The purpose is to compare the *framework overhead and
  kernel coverage*, not to turn on model-parallel features that the other
  stacks don't offer natively.
- `--bf16`, distributed optimizer enabled (Megatron's equivalent of ZeRO-1 over
  the DP group).
- Activation checkpointing: `--recompute-granularity selective`.
- Launcher: `torchrun` (Megatron-LM) or `python -m nemo.collections.llm.recipes`
  (NeMo), as appropriate.
- References:
  - Megatron-LM — <https://github.com/NVIDIA/Megatron-LM>
  - NeMo Framework — <https://docs.nvidia.com/nemo-framework/>

> If you intend to compare at *larger* scale where tensor and pipeline
> parallelism matter, do a separate bake-off run with TP/PP > 1 for stack C and
> explicitly note the other two stacks' TP/PP story
> (`torch.distributed.tensor.parallel` for FSDP2; Megatron hybrid under the
> hood for DeepSpeed). Treat it as a second artefact, not a mixed row in the
> same table.

### 2.3 Metrics to report

Pre-register these five metrics; do not add ad-hoc rows after you see results.

1. **Steady-state tokens/sec/GPU** — mean over the measurement window, after
   warm-up. This is the headline.
2. **MFU (model FLOPs utilization)** — computed from a published per-stack FLOP
   formula; cite the formula you used.
3. **Peak allocated GPU memory** — read once per rank at steady state; report
   max across ranks. Memory headroom predicts how far you can push batch size
   or context length.
4. **Loss curve shape** — overlay the three training-loss curves on the same
   x-axis of consumed tokens (not steps) over the warm-up + measurement window;
   they should be visually indistinguishable if the matched-run constraints
   held. Divergence here is a correctness signal, not a performance signal.
5. **Operability cost (qualitative)** — count of config files touched, lines
   changed to flip features (e.g., switch on gradient checkpointing), and a
   one-line note on failure ergonomics (what the error looks like when a GPU
   dies).

### 2.4 Example report (template)

```
# Bake-off: Llama-1.5B, 1×8 H100, 30 min, bf16, AdamW

                     FSDP2       DeepSpeed-Z3   Megatron-LM
Tokens/sec/GPU       <fill>      <fill>         <fill>
MFU                  <fill>      <fill>         <fill>
Peak alloc (GB)      <fill>      <fill>         <fill>
Loss @ end           <fill>      <fill>         <fill>
Config footprint     <n> files   <n> files      <n> files
```

> Do **not** publish synthetic numbers. If your lab run is not finished, leave
> the cells as `<fill>` or mark them with the run date you still need to
> measure. The audit tooling treats placeholder cells as "still needs data"
> and real numbers as asserted facts.

### 2.5 Decision rationale

Interpret the filled-in table through these three questions, **in order**:

1. **Is the loss curve matched?** If one stack diverges, stop. You are
   comparing a bug against two baselines. Fix the config.
2. **Does any stack ship a kernel the others don't that you actually need?**
   Transformer Engine / FP8 (Megatron, NeMo) and specific fused attention
   paths differ per stack. If your production target is FP8 or a custom
   attention variant, prefer the stack that already supports it in-tree rather
   than the one that is marginally faster in bf16 today.
3. **What is the operability cost at the scale you *actually* run?** A
   10%-faster stack that requires a dedicated platform engineer to keep
   patched is rarely the right choice at 1-node scale; it often is at 100-node
   scale. Name the scale.

The exercise's "right answer" is the pair *(stack, scale)* with the reasoning
written out. Any team that answers only "stack X is fastest" has failed the
rubric.

---

## 3. Validation steps

Before you consider the report done:

1. **Rerun the fastest stack at a different seed** and confirm tokens/sec is
   within a few percent of the first run. One-shot measurements lie.
2. **Diff the configs**. Have a second reader check that the five pinned
   variables (precision, optimizer, batch, seq len, dataset shards + seed)
   are identical on all three runs.
3. **Confirm loss parity**. The per-token loss curves should overlap within
   stochastic noise; a persistent gap means a silent mismatch (wrong
   reduction dtype, different init, extra dropout, missing weight decay on
   norms, etc.).
4. **Cross-check MFU math**. Have the FLOP formula and the measured
   tokens/sec both appear in the report so a reviewer can redo the division.
5. **Sanity-check memory** against the published numbers for the model class
   on the relevant GPU. A number that is off by >2× from expectation means
   you are measuring something different than you think.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Variables pinned | Defaults diverge across runs | Five pinned variables documented | Every asymmetry explicitly justified |
| Metrics pre-registered | Metrics added after seeing results | Five metrics defined up front | Metrics include a qualitative operability measure |
| Loss parity | Curves diverge, author did not notice | Curves overlap or divergence is explained | Author shows the overlay plot |
| MFU calculation | Not reported or not reproducible | Formula cited, division shown | Both dense and sparse variants reported if relevant |
| Decision rationale | "Stack X is fastest" | Trade-off named, scale named | Recommendation is scale-conditional and names the kernel and operability tipping points |
| Honesty | Cherry-picked window, hidden config diffs | Matched runs, full configs attached | Author lists what *could* have changed the result |

Pass bar: ≥ 8 / 12, with no 0 in "Loss parity" or "Honesty".

---

## 5. Common mistakes

- **Comparing defaults instead of matched runs.** Each stack ships with
  different micro-batch, checkpointing, and precision defaults. Matching these
  is the whole exercise.
- **Measuring warm-up.** The first few hundred steps include JIT, cudnn
  autotune, allocator warm-up, and comms handshakes. Start the stopwatch
  after warm-up stabilises.
- **Mixing TP/PP into stack C only.** Turning on tensor parallel in Megatron
  while the other two stacks run pure data-parallel is not a bake-off, it is
  three different experiments. Keep the matched run at TP=PP=1 and do model
  parallel as a separate artefact.
- **Reporting tokens/sec total instead of per-GPU.** Totals hide scaling
  regressions when you re-run on a different topology.
- **Ignoring the loss curve.** A faster stack that silently trains a
  different model is worse than a slower, correct one. Loss parity is
  required before any speed claim is meaningful.
- **Cherry-picking the measurement window.** Define the window before the run
  starts — e.g., "minutes 5 through 35" — and stick to it even if the first
  10 minutes happened to look fast.
- **Framing the recommendation as absolute.** The right output is "at *this*
  scale, with *this* kernel need, we recommend X." Absolute rankings go stale
  with every point release.

---

## 6. References

Official framework docs (primary — cite these in the report):

- PyTorch FSDP2 `fully_shard` API — <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>
- PyTorch FSDP getting started — <https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
- DeepSpeed ZeRO — <https://www.deepspeed.ai/tutorials/zero/>
- DeepSpeed config JSON reference — <https://www.deepspeed.ai/docs/config-json/>
- NVIDIA Megatron-LM — <https://github.com/NVIDIA/Megatron-LM>
- NVIDIA NeMo Framework — <https://docs.nvidia.com/nemo-framework/>

Governance / risk anchors (cite in the operability and risk section of the
report):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (use the `Measure` and `Manage` functions to frame "operability cost" as a
  measurable attribute of the stack, not a vibe).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (the training-pipeline attack surface differs across stacks — launchers,
  config parsing, remote checkpoint fetch).
- MITRE ATLAS — <https://atlas.mitre.org/>
  (for adversary techniques that touch training-time components; relevant
  when the bake-off report is read by a security partner).

Version note: cross-check the exact bf16 reduction-dtype defaults of each
stack against the version pinned in your lab image before quoting the
matched-run claim. Defaults have shifted across minor releases and the
reduction precision is one of the five pinned variables the comparison
depends on.
