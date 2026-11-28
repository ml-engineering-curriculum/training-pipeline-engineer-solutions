# Exercise 04 — Megatron-LM → NeMo Port

Reference solution. This is an **implementation** exercise: take a training
configuration expressed in Megatron-LM style (direct `megatron.training`
entrypoint, launch script, argparse-driven config) and re-express it as a
NeMo Framework run, preserving the model architecture, parallelism plan,
precision, and optimizer semantics.

NeMo Framework ships Megatron-LM as its distributed-training backend, so the
port is a re-expression, not a rewrite. The point of the exercise is to
understand what moves, what stays, and what the NeMo abstractions add on top.

---

## 1. Solution overview

Megatron-LM and NeMo share the same core model-parallel implementation
(NVIDIA maintains both and NeMo uses Megatron-core under the hood). What
changes across the port is the **entrypoint and configuration surface**:

- Megatron-LM: a `pretrain_gpt.py`-style script with argparse flags; launch
  via `torchrun`; model + data + optimizer wired together inside the script.
- NeMo: a recipe / config-driven entrypoint; `NeMoLogger`, `Trainer`,
  `LLMModule` abstractions; launch via `nemo` CLI or
  `nemo_run.run(fn)` wrappers, backed by the same Megatron-core.

The port maps each Megatron flag onto its NeMo counterpart, keeps the model
and parallelism topology identical, and adds (or reuses) a config entry
point. Correctness is proven by seed-matched loss parity on a small smoke
run.

Primary docs:

- NVIDIA Megatron-LM — <https://github.com/NVIDIA/Megatron-LM>
- NVIDIA Megatron-Core — <https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core>
- NVIDIA NeMo Framework — <https://docs.nvidia.com/nemo-framework/>
- NeMo Framework user guide — <https://docs.nvidia.com/nemo-framework/user-guide/latest/overview.html>

---

## Implementation

The implementation deliverable for this exercise is the port artefact
described in §2 (Worked answer): the flag-to-field mapping table in §2.1,
the NeMo recipe module skeleton in §2.2 (`port/run_pretrain.py`), and the
checkpoint-compatibility notes in §2.3. The recipe in §2.2 is what a
reviewer runs on the lab image to confirm the port is wired correctly.

---

## 2. Worked answer

### 2.1 Map the Megatron-LM config to NeMo

The port is largely a flag-to-field translation. The table below is
conceptual — confirm each row against the pinned NeMo version in your lab
image before copying it into production, because NeMo has moved config
surfaces between its 1.x and 2.x generations.

| Megatron-LM flag (pretrain_gpt.py) | NeMo config field (concept) | Notes |
|---|---|---|
| `--num-layers` | `model.num_layers` | Architecture; must match exactly |
| `--hidden-size` | `model.hidden_size` | " |
| `--num-attention-heads` | `model.num_attention_heads` | " |
| `--seq-length` | `model.seq_length` | Match across data + model |
| `--max-position-embeddings` | `model.max_position_embeddings` | " |
| `--tokenizer-type` + `--vocab-file` / `--merge-file` | `model.tokenizer.*` | Same tokenizer, same vocab |
| `--tensor-model-parallel-size` | `strategy.tensor_model_parallel_size` | Topology; must match |
| `--pipeline-model-parallel-size` | `strategy.pipeline_model_parallel_size` | " |
| `--virtual-pipeline-model-parallel-size` | `strategy.virtual_pipeline_model_parallel_size` | Interleaved schedules |
| `--sequence-parallel` | `strategy.sequence_parallel: True` | On for TP>1 |
| `--use-distributed-optimizer` | `strategy.use_distributed_optimizer: True` | ZeRO-1 over DP |
| `--bf16` | `trainer.precision: bf16-mixed` | Precision |
| `--fp16` | `trainer.precision: 16-mixed` | " |
| `--micro-batch-size` | `data.micro_batch_size` | Keep identical |
| `--global-batch-size` | `data.global_batch_size` | Keep identical |
| `--lr` / `--min-lr` / `--lr-decay-style` | `optim.lr`, `optim.sched.*` | Optimizer + schedule |
| `--weight-decay` | `optim.weight_decay` | " |
| `--adam-beta1` / `--adam-beta2` | `optim.betas` | " |
| `--clip-grad` | `optim.clip_grad` | " |
| `--save` / `--load` | `exp_manager.explicit_log_dir`, `exp_manager.resume_from_checkpoint` | Checkpoint path |
| `--data-path` | `data.paths` / `data.builders` | Same shards + seed |
| `--log-interval` / `--eval-interval` | `trainer.log_every_n_steps`, `trainer.val_check_interval` | Cadence |

Treat each row as a required mapping. If a Megatron flag has no visible
NeMo field, do **not** silently drop it — look up whether the behaviour is
now implicit (e.g., certain fused kernel toggles are now defaults) or
expressed elsewhere (e.g., via a `MegatronStrategy` argument). Record the
answer in the port's README.

### 2.2 Port skeleton

The most portable modern NeMo entrypoint is a Python recipe module that
wires a model, strategy, data, and optimizer. The structure below is
illustrative of the shape; wire against the actual classes present in your
pinned NeMo version.

```python
# port/run_pretrain.py
import nemo_run as run
from nemo.collections import llm
from nemo.lightning import NeMoLogger, Trainer
from nemo.lightning.pytorch.strategies import MegatronStrategy


def configure_model():
    # Architecture must match the Megatron-LM run exactly.
    return llm.GPTConfig(
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        seq_length=4096,
        max_position_embeddings=4096,
        # ...the rest of the Megatron architecture flags...
    )


def configure_strategy():
    # Topology must match the Megatron-LM run exactly.
    return MegatronStrategy(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        sequence_parallel=True,
        use_distributed_optimizer=True,
    )


def configure_trainer():
    return Trainer(
        devices=8,
        num_nodes=1,
        max_steps=1000,
        precision="bf16-mixed",
        strategy=configure_strategy(),
        log_every_n_steps=10,
        val_check_interval=200,
    )


def configure_optim():
    # Same AdamW config as the Megatron run.
    return llm.distributed_fused_adam_with_cosine_annealing(
        lr=3e-4,
        min_lr=3e-5,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        clip_grad=1.0,
        warmup_steps=200,
    )


def configure_data():
    # Point at the same tokenized shards the Megatron run used; same seed.
    return llm.PreTrainingDataModule(
        paths=["/data/slimpajama/shard-*"],
        seq_length=4096,
        global_batch_size=512,
        micro_batch_size=2,
        seed=42,
    )


@run.cli.entrypoint(name="port-pretrain")
def main() -> None:
    llm.pretrain(
        model=configure_model(),
        data=configure_data(),
        trainer=configure_trainer(),
        log=NeMoLogger(dir="/results/port-pretrain"),
        resume=None,
        optim=configure_optim(),
        tokenizer="megatron-gpt2",
    )


if __name__ == "__main__":
    run.cli.main(main)
```

What this file is **not**: a faithful copy of the Megatron script's argparse
surface. The point of NeMo is that the recipe is the config; the CLI is
secondary.

### 2.3 Checkpoint compatibility

The most frequently missed part of a port is checkpoint continuity. Three
cases:

1. **Fresh run** (identical seed, identical data, identical topology). Loss
   curves should match the Megatron run to within bf16 noise. See §3.
2. **Resume from a Megatron-LM checkpoint.** Because NeMo uses Megatron-core
   underneath, mid-training checkpoints are frequently compatible, but
   tensor-parallel shardings must line up exactly, and NeMo's wrapper adds
   its own metadata. Confirm against your pinned version's compatibility
   matrix. If the port's goal is to resume a prior Megatron run, do a
   smoke-resume into NeMo and compare the first 100 steps of loss against
   the Megatron run that produced the checkpoint.
3. **Checkpoint shape change** (e.g., learner intends to adjust TP/PP under
   NeMo). A resharding conversion is required; NeMo's Megatron-core
   checkpoint loader supports common reshardings but the exact set is
   version-specific. Treat this as a separate task and keep it out of the
   port smoke test.

---

## 3. Validation steps

1. **Architecture equality.** Dump `num_layers`, `hidden_size`,
   `num_attention_heads`, `seq_length`, `max_position_embeddings`, and the
   tokenizer hash from both runs. They must match exactly. If any differ,
   stop — you are porting a different model.
2. **Topology equality.** Print `tp × pp × dp × vp` from both runs. Must
   match. The port is not valid at a different topology.
3. **Seeded smoke run.** Run both the Megatron-LM baseline and the NeMo
   port on the same shards, same seed, for a few hundred steps on a
   single node. Overlay the training loss curves vs consumed tokens. The
   curves should be visually indistinguishable in steady state; any
   persistent gap is a silent config drift (missing `sequence_parallel`,
   different AdamW betas, different weight decay target set).
4. **Numerical check at step 1.** The loss at the first optimizer step
   should match within bf16 noise. A larger gap at step 1 is almost always
   initialization, not training — either the seed is different, the tied
   embedding is wired differently, or the init range got dropped.
5. **Checkpoint round-trip.** Save a checkpoint from the NeMo port, resume
   from it, and confirm the next N steps continue the loss curve without a
   discontinuity.
6. **Dry-run the production launch.** The NeMo CLI invocation should run on
   the production launcher (Slurm, Kubernetes with the appropriate
   operator, etc.) with the same world size and rank topology as Megatron.

---

## 4. Rubric / review checklist

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Flag mapping | Incomplete, silent drops | All flags accounted for | Each unmapped flag has a documented "now implicit" note |
| Architecture equality | Not shown | Shown numerically | Also shows tokenizer hash |
| Topology equality | Not shown | Shown | Also shows virtual-pipeline / sequence-parallel |
| Loss parity | Not shown | Curves overlaid | Includes seed-matched step-1 numerical check |
| Checkpoint continuity | Not addressed | Save/load works | Resume demonstrated or explicitly scoped out |
| Operability | No launch story | Launch command works | Runs on the same production launcher as Megatron |

Pass bar: ≥ 8 / 12, with no 0 in "Loss parity".

---

## 5. Common mistakes

- **Silently dropping flags.** `--sequence-parallel`, `--use-distributed-optimizer`,
  and the fused-kernel toggles must be carried across; dropping them changes
  training semantics and shows up as a divergent loss curve.
- **Letting NeMo pick the tokenizer.** Point NeMo at the same vocab / merges
  the Megatron run used. A different tokenizer silently changes the data
  distribution and the loss values become incomparable.
- **Mismatched micro/global batch.** NeMo and Megatron both take these as
  explicit; a copy-paste mistake here changes gradient signal per step.
- **Mismatched precision.** `--bf16` maps to `bf16-mixed`, not `bf16-true`.
  The reduction dtype still needs to match the Megatron run.
- **Changing topology during the port.** TP/PP/DP/VP must match. Fold any
  topology change into a separate, later experiment.
- **Comparing wall-clock loss curves.** Overlay against *consumed tokens*,
  not steps or wall time — different stacks can have different
  per-step token counts if a batch flag is off by one.
- **Treating the port as done without a resume.** A port that cannot
  resume from its own checkpoint is a demo, not a port.

---

## 6. References

- NVIDIA Megatron-LM — <https://github.com/NVIDIA/Megatron-LM>
- NVIDIA Megatron-Core — <https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core>
- NVIDIA NeMo Framework docs — <https://docs.nvidia.com/nemo-framework/>
- NeMo Framework user guide — <https://docs.nvidia.com/nemo-framework/user-guide/latest/overview.html>

Governance / risk anchors:

- NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
  (framework ports change the attack surface, the reproducibility surface,
  and the supplier dependency surface; the `Govern` and `Map` functions
  apply).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>

Version note: verify the specific NeMo Framework version and the
`nemo.collections.llm` / `nemo_run` import paths against your lab image
before copying the recipe skeleton into production. The recipe API has
moved between NeMo 1.x and 2.x and the exact entrypoint shape depends on
the version pinned.
