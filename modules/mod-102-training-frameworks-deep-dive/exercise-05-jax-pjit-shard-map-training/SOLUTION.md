# Exercise 05 — JAX `jit` + `shard_map` Training on 8 GPUs

Reference solution. This is an **implementation** exercise: write a training
step for a small transformer that runs sharded across 8 local GPUs using
`jax.jit` for compilation and `jax.experimental.shard_map.shard_map` for
explicitly specifying per-device computation. The result is a statically
valid JAX training step that a reviewer can inspect for correctness without
needing to run it.

Why `jit + shard_map` and not legacy `pjit` alone? `jit` with
`in_shardings` / `out_shardings` handles the typical SPMD case. `shard_map`
gives you a per-device, per-shard function body — the right tool when you
want explicit collectives (`psum`, `all_gather`, `reduce_scatter`) inside the
step rather than relying on the compiler's automatic resharding.

Primary docs:

- `jax.jit` — <https://docs.jax.dev/en/latest/_autosummary/jax.jit.html>
- `jax.experimental.shard_map` — <https://docs.jax.dev/en/latest/notebooks/shard_map.html>
- `jax.sharding` (Mesh, NamedSharding, PartitionSpec) — <https://docs.jax.dev/en/latest/jax.sharding.html>
- Distributed data loading / multi-host — <https://docs.jax.dev/en/latest/multi_process.html>

---

## 1. Solution overview

The step is organised around three primitives:

1. **`jax.sharding.Mesh`** — a named axis layout over the physical devices.
   For a single-node 8-GPU setup, a 1D mesh with axis name `"data"` is
   enough; a 2D mesh with `"data"` and `"model"` is the natural extension
   for tensor parallel.
2. **`jax.sharding.NamedSharding` + `PartitionSpec`** — how each pytree leaf
   is laid out on the mesh. Params typically replicate (`P()`), inputs shard
   along the batch axis (`P("data")`), optimizer state matches params.
3. **`shard_map`** — the explicit SPMD function body. Inside, each device
   sees its own shard; cross-device communication is explicit
   (`jax.lax.psum`, etc.).

The training step is a `jit`-compiled function whose body is `shard_map`
over the mesh: inside `shard_map`, each device computes its local forward +
backward on its shard of the batch, then a `psum` over `"data"` averages
the gradients across the data-parallel group. The optimizer update happens
inside the `shard_map` so each device applies to its replica without a
further all-gather.

---

## Implementation

The implementation deliverable for this exercise is the training step
described in §2 (Worked answer): the mesh and shardings in §2.1, the toy
model + loss in §2.2, the plain-SGD optimizer in §2.3, the
`shard_map`-wrapped `train_step` in §2.4, and the training loop in §2.5.
The code in §2.4 is the central artefact a reviewer inspects for
statically-valid JAX shardings.

---

## 2. Worked answer

### 2.1 Mesh and shardings

```python
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map

# 8 local GPUs, one axis "data" of length 8.
devices = jax.local_devices()
assert len(devices) == 8, "this solution assumes 8 local devices"
mesh = Mesh(devices, axis_names=("data",))

replicated = NamedSharding(mesh, P())             # for params + opt state
data_sharded = NamedSharding(mesh, P("data"))     # for batched inputs
```

A reviewer should see:

- The mesh is **named** — axis names (`"data"`) are what `shard_map` keys
  off. Unnamed axes are a smell.
- Parameters are **replicated** here (pure DP). For tensor parallelism,
  add a `"model"` axis and give the relevant params `P(None, "model")`.
- Batched inputs are sharded on the `"data"` axis.

### 2.2 Model (toy MLP block — stand-in for an attention + MLP stack)

Keep the model small enough to inspect; the exercise is about sharding
shape, not transformer plumbing. The same pattern applies to a real
transformer with `haiku`, `flax`, or `nnx`.

```python
def init_params(key, in_dim, hidden_dim, out_dim):
    k1, k2 = jax.random.split(key)
    return {
        "w1": jax.random.normal(k1, (in_dim, hidden_dim)) * 0.02,
        "b1": jnp.zeros((hidden_dim,)),
        "w2": jax.random.normal(k2, (hidden_dim, out_dim)) * 0.02,
        "b2": jnp.zeros((out_dim,)),
    }

def forward(params, x):
    h = jax.nn.gelu(x @ params["w1"] + params["b1"])
    return h @ params["w2"] + params["b2"]

def loss_fn(params, batch):
    x, y = batch
    logits = forward(params, x)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    one_hot = jax.nn.one_hot(y, logits.shape[-1])
    return -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))
```

### 2.3 Optimizer (plain SGD for clarity)

```python
def init_opt_state(params):
    return jax.tree.map(jnp.zeros_like, params)

def apply_update(params, grads, opt_state, lr=1e-3, momentum=0.9):
    new_opt_state = jax.tree.map(
        lambda m, g: momentum * m + g, opt_state, grads
    )
    new_params = jax.tree.map(
        lambda p, m: p - lr * m, params, new_opt_state
    )
    return new_params, new_opt_state
```

### 2.4 The training step

The core piece. `shard_map` is used inside a `jit`ed step. The step takes
replicated params + optimizer state and a data-sharded batch, computes
gradients locally per device, all-reduces across `"data"`, applies the
update, and returns new replicated state.

```python
def _step_body(params, opt_state, batch):
    # Each device sees: its 1/8 shard of the batch, full params, full opt_state.
    loss, grads = jax.value_and_grad(loss_fn)(params, batch)
    # Average gradients and loss across the data-parallel group.
    grads = jax.lax.pmean(grads, axis_name="data")
    loss = jax.lax.pmean(loss, axis_name="data")
    new_params, new_opt_state = apply_update(params, grads, opt_state)
    return new_params, new_opt_state, loss


step_sharded = shard_map(
    _step_body,
    mesh=mesh,
    in_specs=(P(), P(), P("data")),   # params, opt_state, batch
    out_specs=(P(), P(), P()),        # new params, new opt_state, scalar loss
    check_rep=False,                  # pmean produces a replicated result
)


@jax.jit
def train_step(params, opt_state, batch):
    return step_sharded(params, opt_state, batch)
```

Points a reviewer should notice:

- `in_specs` for `batch` is `P("data")` — batch is physically sharded.
- `in_specs` for params / opt_state is `P()` — replicated.
- `jax.lax.pmean` is called with `axis_name="data"`, the mesh axis name.
- The outer wrapper is `@jax.jit`. `shard_map` is composable with `jit`;
  the usual pattern is "small `shard_map` body inside a larger `jit`
  program".
- `check_rep=False` is used because `pmean` produces outputs that are
  replicated across `"data"` by construction, and the default static
  replication check does not always see through the pmean. If your JAX
  version infers this correctly, drop the flag.

### 2.5 Training loop

```python
def make_batch(key, batch_size=1024, in_dim=128, num_classes=10):
    k1, k2 = jax.random.split(key)
    x = jax.random.normal(k1, (batch_size, in_dim))
    y = jax.random.randint(k2, (batch_size,), 0, num_classes)
    return x, y


def main():
    key = jax.random.PRNGKey(42)
    key, init_key = jax.random.split(key)

    params = init_params(init_key, in_dim=128, hidden_dim=512, out_dim=10)
    # Materialize params + opt_state as replicated on the mesh.
    params = jax.device_put(params, replicated)
    opt_state = jax.device_put(init_opt_state(params), replicated)

    for step in range(100):
        key, batch_key = jax.random.split(key)
        batch = make_batch(batch_key)
        # Place the batch so it is sharded on the "data" axis.
        batch = jax.device_put(batch, data_sharded)
        params, opt_state, loss = train_step(params, opt_state, batch)
        if step % 10 == 0:
            print(f"step={step:>4d} loss={float(loss):.4f}")


if __name__ == "__main__":
    main()
```

A reviewer should see:

- Params and optimizer state are explicitly placed as **replicated** on the
  mesh with `jax.device_put(..., replicated)` — this is what makes the
  `jit`ed step see the right shardings on the first call.
- The batch is explicitly placed as **data-sharded**. Passing a host-side
  array and relying on implicit sharding is a common source of silent
  recompiles.
- The loss is printed as a scalar — because `out_specs=(P(), P(), P())` and
  `pmean` replicated across devices, the value is the same on every device
  and `float(loss)` is well-defined.

### 2.6 Extensions the learner should list (but not necessarily implement)

- **2D mesh** for tensor parallel: `Mesh(devices.reshape(4, 2), ("data",
  "model"))`; params that are TP-sharded carry `P(None, "model")` and
  the matmul uses `jax.lax.psum_scatter` / `all_gather` as needed inside
  the `shard_map` body.
- **FSDP-style parameter sharding**: give parameters `P("data")` on the
  relevant axis and use `jax.lax.all_gather` inside the forward to
  materialize them per-device, `jax.lax.psum_scatter` for the backward.
  `shard_map` makes these collectives explicit.
- **Multi-host**: initialize with `jax.distributed.initialize()`,
  construct the mesh over `jax.devices()` (all hosts) rather than
  `jax.local_devices()`, and shard the data loader's input across hosts.
  See <https://docs.jax.dev/en/latest/multi_process.html>.

---

## 3. Validation steps

Because the exercise targets static validity, most of the validation is
inspection rather than execution.

1. **Device-count check.** `len(jax.local_devices()) == 8` asserted at
   startup. The step's shardings assume this count.
2. **`jit` trace prints clean shapes.** Call `jax.jit(train_step).lower(
   params, opt_state, batch).compile()` once; the compiler should not
   complain about mismatched shardings.
3. **Grad equivalence.** On CPU, run the same step with `shard_map` removed
   (vanilla `value_and_grad` + manual mean) and compare gradients to the
   `shard_map` version on a tiny batch. They should match to within
   floating-point noise. This catches reduction-axis mistakes.
4. **Repeated recompilation smell test.** Run the training loop for a few
   steps; add `print(train_step._cache_size())` or use
   `jax.config.update("jax_log_compiles", True)` and confirm the step is
   compiled **once**. A loop that recompiles per step means the input
   shardings are varying (usually the batch placement).
5. **`pmean` axis name matches.** The mesh axis name must be `"data"` and
   the `pmean(axis_name=...)` must be `"data"`. A typo here is silently
   accepted by Python and surfaced as a runtime error inside
   `shard_map` only.

---

## 4. Rubric / review checklist

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Mesh + shardings | Hard-coded devices, no axis names | Named mesh, explicit `NamedSharding` | 2D mesh extension discussed |
| `shard_map` usage | `pjit`-only solution | `shard_map` body with correct `in_specs` / `out_specs` | Explicit collectives (`pmean` etc.) inside the body |
| `jit` composition | `shard_map` outside `jit` | `jit` wraps `shard_map` | Lowered + compiled trace inspected |
| Params / opt placement | Implicit, causes recompiles | Explicit `device_put(..., replicated)` | Loop verified to compile once |
| Loss parity | Not checked | Gradient equivalence against CPU reference | Numerical check at step 1 shown |
| Multi-host awareness | Not mentioned | `jax.distributed.initialize()` referenced | Correct `jax.devices()` vs `jax.local_devices()` distinction |

Pass bar: ≥ 7 / 12, with no 0 in "`shard_map` usage" or "Mesh + shardings".

---

## 5. Common mistakes

- **Unnamed axes.** `Mesh(devices, axis_names=(None,))` or omitting names
  entirely breaks `shard_map`'s ability to find the collective axis.
- **Batch placed with the wrong sharding.** Passing a host array to the
  `jit`ed step and relying on JAX to figure out the sharding causes a
  recompile on every step shape change and, worse, can silently replicate
  the batch across devices (so every device trains on the same data).
- **Mean dropped or wrong axis.** `jax.lax.pmean(grads, axis_name="data")`
  is required. Forgetting it gives per-device-local gradients; using the
  wrong axis name is a runtime error inside the shard_map body.
- **`shard_map` outside `jit`.** It works, but you lose fusion and run a
  separate dispatched op per collective. The intended pattern is `jit`
  around `shard_map`.
- **`check_rep` false alarms.** The default `check_rep=True` asserts that
  outputs are replicated on axes they should be; some collectives are not
  recognised as replicating, which looks like a bug in the user code but
  is a `check_rep` false positive. Disable with `check_rep=False` *only*
  when you know the output is replicated by the `pmean`.
- **Using `pjit` directly in new code.** `pjit` still exists but `jit`
  with `in_shardings` / `out_shardings` is the modern surface. New code
  should prefer `jit` + `shard_map`.
- **Hard-coding the global batch size.** Treat the per-device batch as
  the pinned quantity; the global batch is (per-device × mesh
  `"data"` size). Making the global batch the primary knob is a frequent
  source of off-by-8 errors.

---

## 6. References

- `jax.jit` — <https://docs.jax.dev/en/latest/_autosummary/jax.jit.html>
- `jax.experimental.shard_map` tutorial —
  <https://docs.jax.dev/en/latest/notebooks/shard_map.html>
- `jax.sharding` (Mesh, NamedSharding, PartitionSpec) —
  <https://docs.jax.dev/en/latest/jax.sharding.html>
- Distributed arrays and automatic parallelization —
  <https://docs.jax.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html>
- Multi-process JAX — <https://docs.jax.dev/en/latest/multi_process.html>

Governance / risk anchors:

- NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
  (JAX's reproducibility story relies on explicit PRNG key threading; the
  `Measure` function's reproducibility requirement applies directly).
- OWASP ML Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>

Version note: confirm the exact import path for `shard_map` against the
pinned JAX version in your lab image before copying the snippets. It lives
under `jax.experimental.shard_map` in current public docs but has moved
out of experimental in some vendor forks.
