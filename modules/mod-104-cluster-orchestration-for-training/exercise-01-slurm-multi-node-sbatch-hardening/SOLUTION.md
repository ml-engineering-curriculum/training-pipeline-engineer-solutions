# exercise-01 — SLURM Multi-Node sbatch Hardening — Solution

## 1. Solution overview

The deliverable is a hardened `sbatch` submission script and the surrounding
cluster-side policy that together make a multi-node distributed training job
reproducible, re-startable, and resource-isolated on a Slurm cluster.

"Hardened" here is a concrete short-list drawn from the Slurm reference
documentation:

1. Pin resources exactly (nodes, tasks-per-node, GPUs-per-task, CPUs-per-task,
   memory) so the allocation matches the launcher's assumptions.[^sbatch-man]
2. Use the cluster's cgroup and GRES plugins so processes cannot see or
   schedule onto GPUs they were not granted.[^cgroup-conf][^gres-conf]
3. Launch distributed workers with `srun`, not `mpirun` or a hand-rolled SSH
   fan-out, so Slurm stays the source of truth for task accounting and
   signal delivery.[^srun-man]
4. Export the rendezvous variables (`MASTER_ADDR`, `MASTER_PORT`,
   `WORLD_SIZE`, `RANK`, `LOCAL_RANK`) deterministically from Slurm's own
   environment variables.[^torch-slurm-tutorial]
5. Install a signal-handler path (`--signal`, `--requeue`,
   `--open-mode=append`) so SIGTERM leaves a checkpoint-triggerable window
   before the kernel's SIGKILL.[^sbatch-man]
6. Bound the allocation (`--time`, `--time-min`, `--mem`, `--qos`) so a
   stuck job cannot squat on a partition indefinitely.[^sbatch-man]

The rest of this document is the worked example, plus the validation and
grading rubric a reviewer uses.

## 2. Implementation

### 2.1 The hardened `sbatch` script

The script targets a canonical topology — 2 nodes, 8 GPUs each, 16 ranks
total, one rank per GPU, launched with `torchrun` via `srun`. The same shape
scales linearly: the only number that changes with cluster size is
`--nodes`.

```bash
#!/bin/bash
#SBATCH --job-name=train-llm
#SBATCH --account=ml-platform
#SBATCH --partition=gpu-h100
#SBATCH --qos=normal

# --- Topology ------------------------------------------------------------
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1          # one srun task per node; it will fan out to GPUs
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96           # match CPU/GPU ratio on the node
#SBATCH --mem=0                      # 0 == all memory on the node (explicit)
#SBATCH --exclusive                  # no co-tenants on the box

# --- Lifetime and preemption --------------------------------------------
#SBATCH --time=06:00:00              # hard upper bound
#SBATCH --time-min=00:30:00          # scheduler may start us for as little as this
#SBATCH --signal=B:USR1@180          # send USR1 to the batch shell 180s before TIMELIMIT
#SBATCH --requeue                    # re-queue on preemption / node failure
#SBATCH --open-mode=append           # don't truncate stdout on requeue

# --- Logging ------------------------------------------------------------
#SBATCH --output=logs/%x-%j/node-%N.out
#SBATCH --error=logs/%x-%j/node-%N.err

set -euo pipefail

mkdir -p "logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}"

# --- Rendezvous ---------------------------------------------------------
# Rank 0 host is the first node in the allocation.
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
# Port derived from the job id so concurrent jobs on the same node don't collide.
MASTER_PORT=$((29500 + (SLURM_JOB_ID % 10000)))
export MASTER_ADDR MASTER_PORT

export WORLD_SIZE=$((SLURM_JOB_NUM_NODES * SLURM_GPUS_PER_NODE))
export NNODES="$SLURM_JOB_NUM_NODES"
export NPROC_PER_NODE="$SLURM_GPUS_PER_NODE"

# --- Determinism / NCCL hints ------------------------------------------
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export CUDA_DEVICE_MAX_CONNECTIONS=1    # required by Megatron/TE kernels
# IB/HCA pinning left to the cluster's /etc profile; do NOT hard-code here.

# --- Checkpoint-on-signal trap -----------------------------------------
# USR1 arrives 180 s before the wall-clock limit (see --signal above).
trap 'echo "[$(date -Is)] USR1 received; requesting graceful stop" ; \
      scontrol requeue "$SLURM_JOB_ID" ; exit 0' USR1

# --- Launch ------------------------------------------------------------
srun --kill-on-bad-exit=1 \
     --cpu-bind=cores \
     --gpu-bind=closest \
     bash -c '
         torchrun \
             --nnodes="$NNODES" \
             --nproc_per_node="$NPROC_PER_NODE" \
             --node_rank="$SLURM_NODEID" \
             --rdzv_backend=c10d \
             --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
             --rdzv_id="$SLURM_JOB_ID" \
             train.py --config /etc/train/config.yaml
     '
```

Why each clause is load-bearing:

- `--nodes` + `--ntasks-per-node=1` + `--gpus-per-node=8` is the shape
  `torchrun` expects: one launcher per node, which then forks eight
  workers. Setting `--ntasks-per-node=8` and also launching `torchrun`
  would double-fork; setting `--ntasks-per-node=8` with a direct Python
  entrypoint is an alternative pattern but changes the rank math below.[^srun-man][^torchrun]
- `--cpus-per-task` must match the physical CPU/GPU ratio or you leave
  data-loading threads starved.
- `--mem=0` is the documented way to request *all* node memory
  explicitly.[^sbatch-man]
- `--exclusive` prevents Slurm from packing a second small job onto the
  node and contending for the PCIe/NVLink fabric.
- `--time-min` lets the backfill scheduler start the job in a shorter
  window than `--time`; the job still gets up to `--time` once started.
- `--signal=B:USR1@180` delivers SIGUSR1 to the **batch shell** (`B:`)
  180 seconds before the wall-clock expires; the trap above uses that
  window to requeue cleanly before SIGTERM/SIGKILL arrive.[^sbatch-man]
- `--requeue` + `--open-mode=append` means a preempted or requeued run
  resumes with its logs intact rather than overwriting them.
- `scontrol show hostnames` is the documented, portable way to expand
  `$SLURM_JOB_NODELIST` to one hostname per line.[^scontrol-man]
- `srun --kill-on-bad-exit=1` propagates a single worker failure to the
  whole step so a half-dead job does not linger.[^srun-man]
- `--cpu-bind=cores` + `--gpu-bind=closest` pins each worker to the NUMA
  node whose PCIe root complex hosts its GPU.[^srun-man]

### 2.2 Cluster-side configuration the script assumes

The script is only as hard as the cluster. The cluster admin must have
configured at least:

```ini
# slurm.conf (excerpt)
ProctrackType=proctrack/cgroup
TaskPlugin=task/cgroup,task/affinity
GresTypes=gpu
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
JobAcctGatherType=jobacct_gather/cgroup
PreemptType=preempt/qos
PreemptMode=REQUEUE
```

```ini
# cgroup.conf (excerpt)
CgroupPlugin=cgroup/v2
ConstrainCores=yes
ConstrainRAMSpace=yes
ConstrainDevices=yes          # critical — binds /dev/nvidia* to the allocated GPUs
```

```ini
# gres.conf (per node)
Name=gpu Type=h100 File=/dev/nvidia0 Cores=0-23
Name=gpu Type=h100 File=/dev/nvidia1 Cores=24-47
# ... one line per GPU, with Cores mapped to the NUMA domain
```

`ConstrainDevices=yes` is the clause that actually hides the other GPUs
on the node from the job; without it the script will *see* all eight GPUs
regardless of what it was granted, and a bug in the training code can
clobber someone else's run.[^cgroup-conf][^gres-conf]

### 2.3 Runtime environment hygiene

Do **not** bake the following into the script; put them in the account's
`~/.bashrc.slurm` or the partition's profile script:

- `CUDA_VISIBLE_DEVICES` — Slurm sets this correctly via the cgroup; any
  override in the script will break single-GPU debugging and multi-GPU
  packing simultaneously.
- Interconnect variables (`NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`,
  `UCX_NET_DEVICES`) — cluster-specific; wrong values silently fall back
  to TCP and halve throughput.
- `OMP_NUM_THREADS` — defaults to 1 under Slurm, which is almost never
  what a dataloader wants. Set it to `$SLURM_CPUS_PER_TASK / local_workers`
  near the top of `train.py`, not in the submit script.

### 2.4 Hardening for secrets and I/O

- Mount training datasets via a read-only bind mount at the cluster level;
  the job script should not need write access to the dataset path.
- Secrets (W&B API keys, HF tokens) belong in per-user systemd credentials
  or the cluster's secret-manager integration, not in the script and not
  in `--export=`.
- `#SBATCH --export=NONE` is the safest default for shared partitions:
  the submitter's environment is not exported into the job. The script
  above is written to be `export=NONE` compatible — every variable it
  needs is derived inside the script.[^sbatch-man]

## 3. Validation steps

A reviewer can verify the script end-to-end on any functioning Slurm
cluster; nothing below needs a real GPU training workload.

1. **Shape check.** Submit with `sbatch --test-only`. Slurm prints the
   expected allocation without running the job. The output should show
   `NumNodes=2 NumTasks=2 CPUs/Task=96`.[^sbatch-man]
2. **GRES isolation check.** Replace `train.py` with
   `nvidia-smi -L > /tmp/gpus-$SLURM_NODEID.log` and submit with
   `--gpus-per-node=2`. The log on every node must list exactly two
   GPUs, not eight. If it lists eight, `ConstrainDevices=yes` is not in
   effect.[^cgroup-conf]
3. **Rendezvous determinism.** Submit the script twice back-to-back.
   In both runs, every worker's `MASTER_ADDR` must resolve to the first
   hostname returned by `scontrol show hostnames`, and `MASTER_PORT`
   must differ between the two jobs.
4. **Signal path.** Replace the launch command with
   `sleep 1h &; wait` and submit with `--time=00:04:00
   --signal=B:USR1@60`. The trap should fire ~60 s before the
   wall-clock limit; `scontrol show job $JOBID` should show the job in
   `PENDING, Reason=JobHeldAdmin` only if requeue is disabled — with
   `--requeue` it should re-enter the queue.
5. **Log append on requeue.** Confirm the previous run's log was
   appended to, not truncated, by inspecting
   `logs/<job>-<id>/node-*.out` after the requeue.
6. **Exclusive packing.** With `--exclusive`, submit a second small job
   targeting the same node. It should remain `PENDING` with `Reason=Resources`
   until the first finishes.
7. **Account / QoS enforcement.** Submit with `--account=invalid`; the
   job must be rejected at submit time with `sbatch: error: invalid
   account`. If not, `AccountingStorageEnforce` is not set to
   `associations,limits,qos`.[^slurmdbd]

## 4. Rubric / review checklist

A submitted script passes when it hits every row. Grading suggestion:
1 point per row, 10+/12 = pass, 12/12 = distinction.

| Dimension | Pass criterion |
|---|---|
| Resource shape | `--nodes`, `--ntasks-per-node`, `--gpus-per-node`, `--cpus-per-task`, memory all set explicitly — no defaults left to the partition. |
| Exclusivity | `--exclusive` present when the training recipe assumes whole-node bandwidth, OR a justified comment explaining why packing is safe. |
| Wall-clock bounds | Both `--time` and `--time-min` set; no `--time=UNLIMITED` or missing `--time`. |
| Preemption contract | `--signal=B:USR1@N`, `--requeue`, `--open-mode=append` present and a trap handler is installed. |
| Launcher | Workers launched via `srun`; direct `mpirun` or `ssh` only with an explicit justification. |
| Rendezvous | `MASTER_ADDR` derived from `scontrol show hostnames`, `MASTER_PORT` non-colliding, `WORLD_SIZE`/`RANK` derived from Slurm variables. |
| Environment hygiene | `--export=NONE`-compatible; no secrets inlined; no hard-coded `CUDA_VISIBLE_DEVICES`. |
| Logging | Log path templated with `%x`/`%j`/`%N`; append-on-requeue preserved; directory created before `srun`. |
| Error propagation | `set -euo pipefail` at script top; `--kill-on-bad-exit=1` on `srun`. |
| GRES assumption | Script assumes `ConstrainDevices=yes` and documents that assumption; does not rely on `CUDA_VISIBLE_DEVICES` munging. |
| NUMA binding | `--cpu-bind=cores` and `--gpu-bind=closest` present, or a comment explaining why the workload is NUMA-agnostic. |
| Account / QoS | `--account` and `--qos` set so accounting + preemption ordering work. |

## 5. Common mistakes

- **`--ntasks-per-node=8` *and* `torchrun --nproc_per_node=8`.** This
  spawns 64 workers on an 8-GPU node; most of them crash immediately on
  `init_process_group`. Pick one launcher pattern and stick to it.
- **Reading `MASTER_ADDR` from `$SLURMD_NODENAME` or `$HOSTNAME`.**
  Those are the *local* hostname; rank 0 must be the same host for every
  rank. Use `scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1`.[^scontrol-man]
- **Fixed `MASTER_PORT=29500`.** Two jobs that happen to co-locate on a
  node collide on the TCP port; derive the port from `$SLURM_JOB_ID`.
- **Depending on `CUDA_VISIBLE_DEVICES` being unset.** When
  `ConstrainDevices=yes` is active, Slurm *does* export it. Code that
  re-exports `CUDA_VISIBLE_DEVICES=0,1,...,7` manually overrides the
  cgroup-derived value and can let the job see GPUs it was not
  granted.[^cgroup-conf]
- **Missing `--open-mode=append` with `--requeue`.** Every requeue
  truncates the log, destroying evidence of the failure that caused the
  requeue in the first place.[^sbatch-man]
- **`mpirun` under Slurm without PMIx.** If the MPI build was not
  compiled against Slurm's PMIx, `mpirun` ignores the allocation and
  spawns processes outside the cgroup, bypassing all isolation.
  `srun --mpi=pmix` is the supported path.[^srun-mpi]
- **Leaving `--time=UNLIMITED`.** The backfill scheduler cannot plan
  around it, so the job sits at the back of the queue indefinitely.
- **Submitting from a mutated environment with `--export=ALL`.** The
  submitter's `PYTHONPATH`, `LD_LIBRARY_PATH`, or stray `CUDA_HOME` leaks
  into every worker. Use `--export=NONE` and set variables inside the
  script.[^sbatch-man]

## 6. References

- `sbatch(1)` — authoritative reference for every `#SBATCH` directive
  used above, including `--signal`, `--requeue`, `--open-mode`,
  `--export`, `--time-min`.[^sbatch-man]
- `srun(1)` — binding flags, `--kill-on-bad-exit`, `--mpi` selector.[^srun-man]
- `cgroup.conf(5)` — `ConstrainDevices`, `ConstrainRAMSpace`,
  `ConstrainCores`.[^cgroup-conf]
- `gres.conf(5)` — GRES type/file/cores mapping for GPU
  isolation.[^gres-conf]
- `scontrol(1)` — hostname expansion and job-state queries.[^scontrol-man]
- PyTorch "Run PyTorch on Slurm" tutorial — rendezvous-variable derivation
  pattern used in §2.1.[^torch-slurm-tutorial]
- `torchrun` documentation — launcher expectations assumed by the
  script.[^torchrun]
- MPI/PMIx integration guidance.[^srun-mpi]
- Slurm Multi-Category Security / AccountingStorageEnforce
  documentation.[^slurmdbd]

[^sbatch-man]: SchedMD, `sbatch(1)` — https://slurm.schedmd.com/sbatch.html
[^srun-man]: SchedMD, `srun(1)` — https://slurm.schedmd.com/srun.html
[^cgroup-conf]: SchedMD, `cgroup.conf(5)` — https://slurm.schedmd.com/cgroup.conf.html
[^gres-conf]: SchedMD, `gres.conf(5)` — https://slurm.schedmd.com/gres.conf.html
[^scontrol-man]: SchedMD, `scontrol(1)` — https://slurm.schedmd.com/scontrol.html
[^torch-slurm-tutorial]: PyTorch, "Slurm environment variables" in the Distributed tutorial — https://pytorch.org/tutorials/intermediate/dist_tuto.html
[^torchrun]: PyTorch, `torchrun` (Elastic Launch) — https://pytorch.org/docs/stable/elastic/run.html
[^srun-mpi]: SchedMD, "MPI Guide" — https://slurm.schedmd.com/mpi_guide.html
[^slurmdbd]: SchedMD, `slurmdbd.conf(5)` — https://slurm.schedmd.com/slurmdbd.conf.html
