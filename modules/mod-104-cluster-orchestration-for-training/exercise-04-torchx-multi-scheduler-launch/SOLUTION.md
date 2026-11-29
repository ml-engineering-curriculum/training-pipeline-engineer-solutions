# exercise-04 — TorchX Multi-Scheduler Launch — Solution

## 1. Solution overview

The deliverable is a single TorchX **component** (a Python function
returning an `AppDef`) that launches the same distributed PyTorch
training job against *two* schedulers — one Slurm partition and one
Kubernetes cluster — without any changes to the training code or the
component itself. The only difference between runs is the
`--scheduler` and `-cfg` passed to `torchx run`.

TorchX exists specifically to decouple the training job's *spec*
(what to run, with what resources) from the *scheduler*'s API.[^torchx-overview]
The exercise is passed when:

1. `train.py` is identical across both schedulers.
2. The component is one file, no `if scheduler == "slurm"` branches.
3. `torchx run --scheduler slurm -cfg partition=gpu,time=06:00:00 ...`
   and `torchx run --scheduler kubernetes -cfg namespace=team-alpha,...`
   both produce a running distributed-elastic job.
4. The component declares its resource requirements (GPUs, CPUs,
   memory) in the portable `torchx.specs.Resource` model, not in
   scheduler-specific units.[^torchx-specs]

## 2. Implementation

### 2.1 Component definition

```python
# components/train.py
"""TorchX component that launches a distributed PyTorch trainer.

Agnostic to Slurm vs. Kubernetes; the scheduler and cfg come from the
`torchx run` command line.
"""
from typing import Optional
import torchx.specs as specs


def gpu_resource(
    gpus_per_node: int = 8,
    cpu_per_gpu: int = 12,
    mem_gib_per_gpu: int = 128,
) -> specs.Resource:
    """Resource per *node* (Slurm) or per *pod* (K8s) — TorchX maps."""
    return specs.Resource(
        cpu=gpus_per_node * cpu_per_gpu,
        gpu=gpus_per_node,
        memMB=gpus_per_node * mem_gib_per_gpu * 1024,
    )


def trainer(
    *script_args: str,
    image: str = "ghcr.io/example/trainer:latest",
    nnodes: int = 2,
    gpus_per_node: int = 8,
    rdzv_backend: str = "c10d",
    name: str = "pretrain-llm",
    mounts: Optional[list] = None,
) -> specs.AppDef:
    """Distributed trainer launched via `torchrun` on each node."""
    world_size = nnodes * gpus_per_node
    nproc = gpus_per_node
    role = specs.Role(
        name="trainer",
        image=image,
        entrypoint="bash",
        num_replicas=nnodes,
        resource=gpu_resource(gpus_per_node=gpus_per_node),
        args=[
            "-lc",
            (
                "torchrun "
                f"--nnodes={nnodes} "
                f"--nproc_per_node={nproc} "
                f"--node_rank=${{{specs.macros.replica_id}}} "
                f"--rdzv_backend={rdzv_backend} "
                f"--rdzv_endpoint=${{{specs.macros.rdzv_host}}}:29500 "
                f"--rdzv_id=${{{specs.macros.app_id}}} "
                "train.py " + " ".join(script_args)
            ),
        ],
        env={
            "NCCL_ASYNC_ERROR_HANDLING": "1",
            "TORCH_NCCL_BLOCKING_WAIT": "1",
            "WORLD_SIZE": str(world_size),
        },
        port_map={"c10d": 29500},
        mounts=mounts or [],
    )
    return specs.AppDef(name=name, roles=[role])
```

Key things that make this component portable:

- **`specs.Resource`** expresses CPU, GPU, and memory in portable
  units. TorchX's schedulers translate those into `--gpus-per-node` for
  Slurm and `resources.requests` for Kubernetes.[^torchx-specs]
- **`specs.macros`** — `${replica_id}`, `${rdzv_host}`, `${app_id}` —
  are filled in by the scheduler at launch. On Slurm they map to
  `$SLURM_NODEID` and the first host in the allocation; on Kubernetes
  they map to the Pod index in the `StatefulSet` and the headless
  service's DNS name.[^torchx-macros]
- **`num_replicas`** is a *role* replica count, not a worker count.
  Slurm materializes it as `--nodes=N`; the `KubernetesScheduler`
  turns it into N Pods inside a headless service.[^torchx-k8s]
- **No `#SBATCH` directives, no `Pod` YAML.** All scheduler-specific
  shape lives in the `-cfg` flag passed to `torchx run`.

### 2.2 Slurm launch

```bash
torchx run \
  --scheduler slurm \
  -cfg partition=gpu-h100,time=06:00:00,comment=pretrain,qos=normal \
  components/train.py:trainer \
    --image ghcr.io/example/trainer:latest \
    --nnodes 2 \
    --gpus_per_node 8 \
    -- \
    --config /etc/train/config.yaml
```

Under the hood the `slurm` scheduler:

1. Turns each `Role` into a `sbatch` submission with
   `--nodes=num_replicas` and `--gpus-per-node=resource.gpu`.
2. Writes a generated submit script to `~/.torchx/slurm/<app_id>/` that
   executes `role.entrypoint` with `role.args` via `srun`.
3. Resolves `${app_id}` to the Slurm `JobID` and `${rdzv_host}` to the
   first hostname from `scontrol show hostnames`.
4. Returns an `app_handle` such as `slurm://torchx/123456` that
   `torchx status` and `torchx log` can address.[^torchx-slurm]

### 2.3 Kubernetes launch

```bash
torchx run \
  --scheduler kubernetes \
  -cfg \
  queue=training,namespace=team-alpha,service_account=trainer,\
  image_repo=ghcr.io/example \
  components/train.py:trainer \
    --image ghcr.io/example/trainer:latest \
    --nnodes 2 \
    --gpus_per_node 8 \
    -- \
    --config /etc/train/config.yaml
```

The `kubernetes` scheduler (Volcano-backed by default) creates:

1. A **Volcano `Job`** with `minAvailable = num_replicas`, mapping
   directly to gang-scheduled Pods.
2. One **task per role** with `replicas = num_replicas` and resource
   requests derived from `specs.Resource`.
3. A **headless Service** so `${rdzv_host}` resolves to a stable DNS
   name.[^torchx-k8s]

If the cluster uses the MPI Operator or Kubeflow Training Operator
instead, swap `--scheduler kubernetes` for `--scheduler
kubernetes_mcad` (MCAD) or write a custom scheduler module; the
component does not change.[^torchx-k8s][^kubeflow-training]

### 2.4 Alternative: Kueue-fronted Kubernetes

TorchX's Kubernetes scheduler can submit under Kueue admission by
labelling the generated `Job`:

```bash
torchx run \
  --scheduler kubernetes \
  -cfg namespace=team-alpha,queue=team-alpha-queue \
  --workspace . \
  components/train.py:trainer ...
```

TorchX reads `queue=` and applies the
`kueue.x-k8s.io/queue-name` label on the resulting Job object; Kueue
then admits it against the `ClusterQueue` from exercise-02.[^kueue-workloads]

### 2.5 Shared `.torchxconfig`

Rather than passing `-cfg` on every invocation, pin the defaults in a
project-root `.torchxconfig`. TorchX loads it automatically.[^torchx-cli]

```ini
# .torchxconfig
[slurm]
partition = gpu-h100
time = 06:00:00
qos = normal

[kubernetes]
namespace = team-alpha
queue = team-alpha-queue
service_account = trainer
image_repo = ghcr.io/example
```

With this file in place, the launches above simplify to:

```bash
torchx run --scheduler slurm       components/train.py:trainer -- --config ...
torchx run --scheduler kubernetes  components/train.py:trainer -- --config ...
```

### 2.6 Rendezvous notes per scheduler

Both launches rely on `torchrun`'s `c10d` rendezvous rather than
`etcd`. TorchX resolves `${rdzv_host}` differently:

| Scheduler | `${rdzv_host}` source |
|---|---|
| Slurm | First host from `scontrol show hostnames "$SLURM_JOB_NODELIST"` |
| Kubernetes | DNS name of the headless Service for role 0, Pod 0 |

Picking `--rdzv_backend=c10d` is correct for both; `--rdzv_backend=etcd`
would require an external etcd and fails the "no scheduler-specific
code" rule.[^torchrun]

### 2.7 Logs and status

TorchX exposes a uniform CLI across both schedulers:

```bash
torchx status   slurm://torchx/123456
torchx log      slurm://torchx/123456/trainer/0
torchx cancel   slurm://torchx/123456

torchx status   kubernetes://torchx/team-alpha/pretrain-llm-...
torchx log      kubernetes://torchx/team-alpha/pretrain-llm-.../trainer/0
torchx cancel   kubernetes://torchx/team-alpha/pretrain-llm-...
```

These wrappers call `scontrol show job` / `sacct` on Slurm and
`kubectl get job` / `kubectl logs` on Kubernetes.[^torchx-cli]

## 3. Validation steps

1. **Static validation.** `torchx describe components/train.py:trainer`
   prints the `AppDef`. Confirm `roles[0].num_replicas == nnodes`,
   `roles[0].resource.gpu == gpus_per_node`, and that
   `roles[0].args` contains the rendered `torchrun` command with the
   `${replica_id}` / `${rdzv_host}` / `${app_id}` macros left
   unresolved (they resolve at scheduler time).[^torchx-cli]
2. **Dry run per scheduler.** `torchx run --dryrun --scheduler slurm
   ...` must emit a complete `sbatch` script; `torchx run --dryrun
   --scheduler kubernetes ...` must emit a complete Volcano Job YAML.
   Diff the generated scripts to confirm the only variation is the
   scheduler-specific shape, not the training command.
3. **Slurm end-to-end.** Submit via `torchx run --scheduler slurm`.
   `scontrol show job $(torchx describe-id ...)` must show
   `NumNodes=2 NumGPUs=16`. Confirm `torchx log` streams stdout from
   node 0, rank 0.
4. **Kubernetes end-to-end.** Submit via
   `torchx run --scheduler kubernetes`. `kubectl get pods -n
   team-alpha` must show 2 Pods with
   `scheduling.volcano.sh/task-spec=trainer` or
   `training.kubeflow.org/replica-type=worker` depending on backend.
5. **Code-identity check.** `md5sum train.py` before and after both
   runs must be identical. `md5sum components/train.py` must be
   identical. The only files that may change are `.torchxconfig` and
   the `-cfg` argument.
6. **Elastic restart.** Kill a Pod / node mid-training. If the
   component set `--rdzv_backend=c10d` and the training script uses
   `torch.distributed.elastic`, the remaining workers re-rendezvous
   and keep running at the smaller world size.[^torchrun]

## 4. Rubric / review checklist

| Dimension | Pass criterion |
|---|---|
| Single component | One `AppDef`-returning function serves both schedulers; no `if scheduler ==` branching. |
| Portable resources | Uses `specs.Resource` (cpu/gpu/memMB), not raw `#SBATCH` or Pod resource strings. |
| Macro usage | Uses `specs.macros` for rank, rdzv host, app id; does not hard-code. |
| Entry shape | `entrypoint` + `args` render a `torchrun` invocation with `--nnodes`, `--nproc_per_node`, `--rdzv_*` bound from the AppDef. |
| Slurm configuration | `-cfg` carries partition, time, qos; component itself is scheduler-free. |
| Kubernetes configuration | `-cfg` carries namespace, queue, service account; generated manifest uses gang-scheduling primitives (Volcano `minAvailable` or equivalent). |
| `.torchxconfig` | Shared defaults live in a config file, not in shell aliases. |
| Status / log uniformity | Submission uses `torchx status/log/cancel` for both schedulers; no `kubectl logs` vs. `scontrol` runbook split. |
| Rendezvous | `c10d` backend; no external etcd dependency. |
| Observability hook | Component or recipe documents how to forward logs / metrics to the team's shared store. |

Grading: 1 point per row; 8+/10 = pass.

## 5. Common mistakes

- **Branching on scheduler inside the component.** Defeats the entire
  point of TorchX. If the scheduler needs something special, put it
  in `-cfg`, not in Python.
- **Hard-coding `MASTER_ADDR=localhost` or `RANK=0` in the component.**
  TorchX fills those in via macros; hard-coding breaks multi-node.[^torchx-macros]
- **Specifying GPU count in `Role.env` only.** `Role.resource.gpu`
  must be set; otherwise Slurm doesn't add `--gpus-per-node` and
  Kubernetes doesn't put `nvidia.com/gpu` on the container.
- **Using `--rdzv_backend=static` with node failures.** Static
  rendezvous halts the job on any worker loss. Use `c10d` for
  elastic.[^torchrun]
- **Passing training-script args before the `--` sentinel.** TorchX
  interprets everything up to `--` as component arguments; training
  args belong after `--`.
- **Expecting `torchx run` to create namespaces or partitions.** It
  does not. The namespace / queue must exist before submission.
- **Omitting `image_repo` on Kubernetes.** The scheduler cannot resolve
  a bare `image` string; configure `image_repo` or pass a fully
  qualified image URI.[^torchx-k8s]
- **Mixing scheduler-specific annotations in the `AppDef`.** Any
  `metadata.annotations` logic belongs in the scheduler's module or
  `-cfg`; adding it in Python makes the component un-portable.

## 6. References

- TorchX overview and conceptual model.[^torchx-overview]
- `torchx.specs` reference — `AppDef`, `Role`, `Resource`.[^torchx-specs]
- `torchx.specs.macros` — scheduler-filled variables.[^torchx-macros]
- TorchX Slurm scheduler.[^torchx-slurm]
- TorchX Kubernetes scheduler (Volcano / MCAD).[^torchx-k8s]
- TorchX CLI (`run`, `describe`, `status`, `log`, config files).[^torchx-cli]
- `torchrun` / `torch.distributed.elastic` — rendezvous.[^torchrun]
- Kueue workload integrations (for Kueue-fronted K8s
  submission).[^kueue-workloads]
- Kubeflow Training Operator (alternative K8s backend).[^kubeflow-training]

[^torchx-overview]: PyTorch, "TorchX" — https://meta-pytorch.org/torchx/latest/
[^torchx-specs]: PyTorch, "torchx.specs" — https://meta-pytorch.org/torchx/latest/specs.html
[^torchx-macros]: PyTorch, "torchx.specs.macros" — https://meta-pytorch.org/torchx/latest/specs.html
[^torchx-slurm]: PyTorch, "Slurm scheduler" — https://meta-pytorch.org/torchx/latest/schedulers/slurm.html
[^torchx-k8s]: PyTorch, "Kubernetes scheduler" — https://meta-pytorch.org/torchx/latest/schedulers/kubernetes.html
[^torchx-cli]: PyTorch, "TorchX CLI" — https://meta-pytorch.org/torchx/latest/quickstart.html
[^torchrun]: PyTorch, `torchrun` / Elastic Launch — https://pytorch.org/docs/stable/elastic/run.html
[^kueue-workloads]: Kubernetes-SIGs, Kueue supported workloads — https://kueue.sigs.k8s.io/docs/tasks/run/
[^kubeflow-training]: Kubeflow, "Training Operator" — https://www.kubeflow.org/docs/components/training/
