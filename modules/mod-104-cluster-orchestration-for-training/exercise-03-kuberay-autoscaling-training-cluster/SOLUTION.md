# exercise-03 — KubeRay Autoscaling Training Cluster — Solution

## 1. Solution overview

The deliverable is a working `RayCluster` manifest that trains a model
with Ray Train on a Kubernetes cluster, autoscales GPU workers up and
down based on actual workload demand, and tears itself down cleanly
when the job ends. Along with the manifest, the submission names which
knobs drive autoscaling behavior and where they live.

Two autoscalers are in play and must not be confused:

1. **Ray Autoscaler** (inside the Ray head Pod) — decides how many
   workers of each `workerGroup` Ray *wants*, by comparing pending
   task/actor resource demands to current cluster capacity.[^ray-autoscaler]
2. **Kubernetes Cluster Autoscaler / Karpenter** — decides how many
   *nodes* the Kubernetes cluster has, by comparing unschedulable
   Pods to node-group capacity.[^k8s-ca][^karpenter]

KubeRay's autoscaler-v2 writes `replicas:` on the worker group's
underlying Pod spec; the Kubernetes cluster autoscaler then reacts to
those new Pods if they cannot schedule. The job of this exercise is to
wire both ends so a single `RayJob` submission scales GPU nodes up for
the duration of training and all the way back down afterwards.[^kuberay-autoscaling]

## 2. Implementation

### 2.1 Cluster assumptions

- A Kubernetes cluster with the NVIDIA device plugin installed
  (`nvidia.com/gpu` is schedulable).
- A node pool / NodeClass labeled `node-pool: gpu-h100` that can scale
  from `0` to `16` nodes. The Kubernetes autoscaler (CA or Karpenter)
  is configured to scale that pool.
- The KubeRay operator is installed in `kuberay-system` at a version
  ≥ 1.1 (autoscaler-v2 is the supported path).[^kuberay-install]
- RBAC: the operator has the documented `clusterrole`; the training
  namespace has a `ServiceAccount` mapped to the head Pod.

### 2.2 `RayJob` + autoscaling `RayCluster`

`RayJob` is preferred over a bare `RayCluster` for training because it
owns the submission lifecycle and deletes the cluster on completion
when `shutdownAfterJobFinishes: true`.[^kuberay-rayjob]

```yaml
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: pretrain-llm
  namespace: team-alpha
spec:
  entrypoint: python /home/ray/workspace/train.py --config /etc/train/config.yaml
  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: 600
  submitterPodTemplate:
    spec:
      restartPolicy: Never
      containers:
      - name: submitter
        image: trainer:latest
  rayClusterSpec:
    rayVersion: "2.34.0"
    enableInTreeAutoscaling: true
    autoscalerOptions:
      upscalingMode: Default        # or "Aggressive" for training bursts
      idleTimeoutSeconds: 120       # scale down a worker after 2 min idle
      resources:
        requests:  { cpu: "500m", memory: 1Gi }
        limits:    { cpu: "1",    memory: 2Gi }
    headGroupSpec:
      serviceType: ClusterIP
      rayStartParams:
        dashboard-host: "0.0.0.0"
        num-cpus: "0"               # head carries no tasks
      template:
        spec:
          nodeSelector:
            node-pool: control
          containers:
          - name: ray-head
            image: rayproject/ray:2.34.0-py311
            resources:
              requests: { cpu: "2",  memory: 8Gi }
              limits:   { cpu: "4",  memory: 16Gi }
            ports:
            - { name: gcs,       containerPort: 6379 }
            - { name: dashboard, containerPort: 8265 }
            - { name: client,    containerPort: 10001 }
    workerGroupSpecs:
    - groupName: gpu-h100
      replicas: 0                   # cold start — autoscaler picks the count
      minReplicas: 0
      maxReplicas: 16
      rayStartParams:
        num-gpus: "8"
        resources: '{"accelerator_type:H100": 8}'
      template:
        spec:
          nodeSelector:
            node-pool: gpu-h100
          tolerations:
          - key: "nvidia.com/gpu"
            operator: "Exists"
            effect: "NoSchedule"
          containers:
          - name: ray-worker
            image: trainer:latest
            resources:
              requests:
                cpu: "96"
                memory: "1Ti"
                nvidia.com/gpu: "8"
              limits:
                cpu: "96"
                memory: "1Ti"
                nvidia.com/gpu: "8"
            env:
            - name: NCCL_ASYNC_ERROR_HANDLING
              value: "1"
            - name: TORCH_NCCL_BLOCKING_WAIT
              value: "1"
```

### 2.3 Why each autoscaler-relevant field matters

- `enableInTreeAutoscaling: true` deploys the Ray autoscaler sidecar
  on the head Pod. Without it, `replicas:` is pinned at whatever the
  operator saw last.[^kuberay-autoscaling]
- `autoscalerOptions.upscalingMode: Default` (vs. `Aggressive`) chooses
  whether the autoscaler scales up by one worker at a time or by the
  full demand in a single step; `Aggressive` is right for training
  jobs that request all workers in the first `ray.init()` call.[^ray-autoscaler]
- `idleTimeoutSeconds` is the minimum time a worker must be idle
  before the autoscaler removes it. For training, 60–300 s is
  reasonable; a too-short value causes churn between evaluation phases.
- `replicas: 0`, `minReplicas: 0`, `maxReplicas: 16` is the "scale to
  zero" pattern. The worker group has no Pods at submission time; the
  autoscaler creates them as the training script requests GPUs.[^kuberay-autoscaling]
- `rayStartParams.num-gpus` must agree with the container's
  `nvidia.com/gpu` request; mismatches cause Ray to report capacity Ray
  doesn't actually own and silently oversubscribe.[^ray-resources]
- `resources: '{"accelerator_type:H100": 8}'` gives the training
  script a way to request H100-only workers via
  `ScalingConfig(resources_per_worker={"accelerator_type:H100": 1})`
  even in a mixed cluster.[^ray-train]

### 2.4 Training-side request pattern

Ray only scales workers that actual code *asks* for. The entrypoint
must request the exact per-worker resource shape:

```python
# train.py (abbreviated)
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

def train_loop_per_worker(config):
    ...  # torchrun-style distributed training

trainer = TorchTrainer(
    train_loop_per_worker,
    scaling_config=ScalingConfig(
        num_workers=16,                     # 16 training workers total
        use_gpu=True,
        resources_per_worker={              # one logical GPU per worker
            "GPU": 1,
            "accelerator_type:H100": 1,
        },
        placement_strategy="PACK",          # dense pack to minimize node count
    ),
    run_config=...,
)
trainer.fit()
```

Because each worker requests `GPU: 1` and every Pod has 8 GPUs, Ray
packs 8 workers per Pod and requests `ceil(16/8) = 2` Pods, which the
autoscaler creates. If `num_workers` is bumped to 64, the autoscaler
walks `replicas:` up to 8 Pods, and Kubernetes' node autoscaler scales
the GPU pool up to 8 nodes.[^ray-train]

### 2.5 Interaction with the Kubernetes autoscaler

- The Ray autoscaler bumps `replicas:` from 0 → N.
- KubeRay's operator reconciles the `RayCluster` and creates N worker
  Pods.
- With no nodes in the pool, the Pods are `Pending` with
  `Reason=Unschedulable`.
- The Kubernetes autoscaler (CA or Karpenter) sees unschedulable Pods
  that would fit on a `node-pool: gpu-h100` node, and provisions
  nodes.[^k8s-ca][^karpenter]
- Pods bind, training proceeds.
- When training ends, `shutdownAfterJobFinishes: true` deletes the
  `RayCluster` and its Pods; the Kubernetes autoscaler sees empty
  nodes and scales the pool back to zero.

The two autoscalers do *not* share state. If the GPU pool has
`maxNodes < replicas * 8/8`, Pods stay `Pending`; if Ray's
`maxReplicas < demand / 8`, workers are rejected regardless of cluster
capacity.

### 2.6 Observability

Expose at least:

- `ray_resources_total{resource="GPU"}` and `ray_resources_used{...}`
  from the Ray metrics endpoint — the ratio is the live utilization.[^ray-metrics]
- `kube_pod_status_phase{phase="Pending", ...}` on the worker group
  — a long-standing pending count means the cluster autoscaler is
  stuck (quota, image pull, zone affinity).
- `kuberay_cluster_info` / `kuberay_cluster_condition_provisioned` —
  operator-side signals for cluster lifecycle.[^kuberay-metrics]

## 3. Validation steps

1. **Scale-to-zero cold start.** `kubectl apply` the manifest. Confirm
   `kubectl get pods -n team-alpha` shows only the head Pod and the
   submitter Pod; no worker Pods. After the entrypoint calls
   `trainer.fit()`, worker Pods appear and GPU nodes get provisioned.
2. **Autoscaler upscale.** Change `num_workers` in `train.py` from 16
   to 32 and re-submit. Observe `replicas:` on the worker group tick
   from 2 → 4 within the autoscaler's control loop interval
   (`autoscaler_update_interval_s`, default 5 s).[^ray-autoscaler]
3. **Idle downscale.** Run a short training job, then watch workers
   get removed after `idleTimeoutSeconds`. The Kubernetes autoscaler
   should then scale nodes down (the exact delay depends on CA's
   `--scale-down-unneeded-time` / Karpenter's `consolidationPolicy`).
4. **Node selector enforcement.** Taint one GPU node with
   `fake-taint=true:NoSchedule` and delete the toleration. Worker Pods
   must stay pending; autoscaler must not drift them onto a CPU node.
5. **Resource consistency.** On a worker Pod, run
   `ray status` from the head. The output must list exactly
   `num_gpus = replicas * 8`. If Ray reports more GPUs than the
   container requests, `rayStartParams.num-gpus` is misconfigured.[^ray-resources]
6. **Lifecycle cleanup.** After `trainer.fit()` returns, confirm the
   RayJob reaches `status.jobStatus: SUCCEEDED`, the `RayCluster` is
   garbage-collected after `ttlSecondsAfterFinished`, and the GPU
   node pool returns to 0 nodes.
7. **Failure propagation.** Simulate a worker OOMKill
   (`stress --vm 4 --vm-bytes 2G`) during training. The RayJob should
   either retry (if `backoffLimit > 0`) or fail with the OOM reason
   visible in `status.message`.

## 4. Rubric / review checklist

| Dimension | Pass criterion |
|---|---|
| `RayJob` lifecycle | Uses `RayJob` with `shutdownAfterJobFinishes: true` and a non-zero `ttlSecondsAfterFinished`, not a bare `RayCluster`. |
| In-tree autoscaling | `enableInTreeAutoscaling: true` and sane `autoscalerOptions` (idle timeout, upscaling mode, resource requests). |
| Scale to zero | `replicas: 0`, `minReplicas: 0`; `maxReplicas` set to a real ceiling (not unbounded). |
| GPU resource consistency | Container `nvidia.com/gpu` request matches `rayStartParams.num-gpus`; custom accelerator label advertised via `rayStartParams.resources`. |
| Node placement | `nodeSelector` targets a GPU-only pool; appropriate tolerations for GPU taints. |
| Head Pod isolation | Head has `num-cpus: "0"` or similar so Ray tasks do not land on it, and runs on a control-plane pool, not GPU nodes. |
| Training-side scaling | `ScalingConfig.num_workers` + `resources_per_worker` drive demand; no hard-coded `ray.init(num_cpus=...)`. |
| Cluster autoscaler interaction | Manifest assumes a Kubernetes node autoscaler (CA or Karpenter) exists and names the trigger (unschedulable Pods). |
| Observability | At least one Ray metric and one KubeRay metric listed as the SLO signal. |
| Clean teardown | After job completion, both Ray worker Pods and underlying nodes scale back to zero within a documented window. |

Grading: 1 point per row; 8+/10 = pass, 10/10 = distinction.

## 5. Common mistakes

- **Enabling `enableInTreeAutoscaling` without `minReplicas/maxReplicas`.**
  The autoscaler assumes `replicas` is authoritative and oscillates.
  Always set both bounds.[^kuberay-autoscaling]
- **Hard-coded `replicas: 4` on an autoscaled group.** The autoscaler
  overwrites it; the apparent fix of putting the value back loops
  forever. Delegate the number to the autoscaler by setting it once at
  `replicas: 0`.
- **Requesting GPUs on the head Pod.** The head should carry zero
  tasks. GPU on the head wastes a scarce node and doesn't participate
  in training.[^kuberay-rayjob]
- **Mismatched `num-gpus` and container GPU request.** Ray's
  bookkeeping believes the first; the kernel believes the second. The
  training script oversubscribes and crashes with CUDA OOM.[^ray-resources]
- **Forgetting `shutdownAfterJobFinishes`.** The `RayCluster` lingers
  after training, GPU nodes stay up, and the cost runs on indefinitely.
- **Ignoring Kubernetes node-autoscaler latency.** CA can take several
  minutes to provision a GPU node; a short `idleTimeoutSeconds`
  combined with a bursty workload will churn nodes on and off.
- **Mounting the training checkpoint on the head Pod only.** Workers
  must have independent write access to the checkpoint PV; routing
  through the head serializes writes and is a bottleneck.
- **Using `Aggressive` upscaling on a small cluster.** The autoscaler
  will request all `maxReplicas` on the first `ray.init()`;
  Kubernetes may bill for every node even if training finishes in a
  minute.

## 6. References

- Ray Autoscaler design and configuration.[^ray-autoscaler]
- Ray Train (`TorchTrainer`, `ScalingConfig`).[^ray-train]
- Ray resource model (logical resources, custom resources).[^ray-resources]
- Ray metrics endpoint reference.[^ray-metrics]
- KubeRay — autoscaling guide.[^kuberay-autoscaling]
- KubeRay — `RayJob` reference.[^kuberay-rayjob]
- KubeRay — installation / operator RBAC.[^kuberay-install]
- KubeRay — metrics.[^kuberay-metrics]
- Kubernetes Cluster Autoscaler — Pod-driven scaling.[^k8s-ca]
- Karpenter — NodePool / NodeClass basics (alternative to CA).[^karpenter]

[^ray-autoscaler]: Ray Project, "Autoscaler" — https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/configuring-autoscaling.html
[^ray-train]: Ray Project, "Ray Train — TorchTrainer" — https://docs.ray.io/en/latest/train/api/doc/ray.train.torch.TorchTrainer.html
[^ray-resources]: Ray Project, "Specifying required resources" — https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
[^ray-metrics]: Ray Project, "Metrics" — https://docs.ray.io/en/latest/cluster/metrics.html
[^kuberay-autoscaling]: KubeRay, "RayCluster Autoscaling" — https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/configuring-autoscaling.html
[^kuberay-rayjob]: KubeRay, "RayJob" — https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/rayjob.html
[^kuberay-install]: KubeRay, "Install KubeRay" — https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html
[^kuberay-metrics]: KubeRay, "Prometheus metrics" — https://docs.ray.io/en/latest/cluster/kubernetes/k8s-ecosystem/prometheus-grafana.html
[^k8s-ca]: Kubernetes, "Cluster Autoscaler" — https://github.com/kubernetes/autoscaler/tree/master/cluster-autoscaler
[^karpenter]: Karpenter Project, "Concepts" — https://karpenter.sh/docs/concepts/
