# exercise-02 — FlashAttention v2 / v3 Integration and Lift Measurement — Solution

## 1. Solution overview

This is an **implementation + measurement** exercise. The deliverable is:

1. A small trainer that switches between three attention backends via
   a single flag — SDPA math (reference), SDPA
   `FLASH_ATTENTION` backend (FlashAttention v2), and FlashAttention v3
   (via the `flash-attn` wheel on supported hardware).
2. A microbench and a step-level bench that each produce a JSONL
   trace of `(backend, shape, time_ms, tokens/s, peak_mem_MB)`.
3. A `lift_report.md` that presents the backends side-by-side with a
   defensible lift number per shape and per step.

APIs and shape constraints come from the PyTorch
`torch.nn.functional.scaled_dot_product_attention` (SDPA)
docs,[^sdpa] the `torch.nn.attention.sdpa_kernel` context manager,[^sdpa-kernel]
and the FlashAttention repository documentation (v2 and v3).[^fa-repo][^fa3-blog]
No lift number is invented — the report presents a template whose
numeric cells the learner fills in from their own run.

## 2. Worked implementation

### 2.1 Repository layout

```
exercise-02-flashattention-v2-v3-integration/
├── attn/
│   ├── __init__.py
│   ├── backends.py        # the backend switch
│   └── block.py           # a minimal transformer block
├── bench/
│   ├── micro.py           # kernel-only microbench
│   ├── step.py            # full-step bench in a small trainer
│   └── run.sh
├── traces/                # JSONL output (gitignored)
├── lift_report.md
└── README.md
```

### 2.2 The backend switch

PyTorch exposes three SDPA backends via `torch.nn.attention.SDPBackend`:
`MATH`, `EFFICIENT_ATTENTION`, and `FLASH_ATTENTION`. The
`sdpa_kernel` context manager lets you force one.[^sdpa-kernel] On
hardware where FlashAttention v3 is available, the `flash-attn` wheel
exposes `flash_attn_func` (v2) and `flash_attn_interface.flash_attn_func`
/ hopper-optimized kernels for v3.[^fa-repo][^fa3-blog]

```python
# attn/backends.py
from enum import Enum
from contextlib import contextmanager
from typing import Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class Backend(str, Enum):
    MATH = "math"                     # reference; always available
    SDPA_FLASH = "sdpa-flash"          # PyTorch SDPA, FLASH_ATTENTION backend
    SDPA_MEM = "sdpa-mem-efficient"    # PyTorch SDPA, EFFICIENT_ATTENTION
    FLASH_V2 = "flash-v2"              # flash_attn v2 wheel
    FLASH_V3 = "flash-v3"              # flash_attn v3 wheel (Hopper only)


@contextmanager
def _sdpa_only(backend: SDPBackend):
    """Force exactly one SDPA backend; raise if PyTorch silently falls back."""
    with sdpa_kernel([backend]):
        yield


def attn_call(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    *, backend: Backend, is_causal: bool = True,
) -> torch.Tensor:
    """Dispatch to the chosen backend.

    Tensor layout:
      - SDPA expects (B, H, S, D). This is the PyTorch SDPA contract.[^sdpa]
      - flash_attn v2/v3 expect (B, S, H, D). This is the repo contract.[^fa-repo]
    The dispatch here swaps the two middle dims only when needed.
    """
    if backend is Backend.MATH:
        with _sdpa_only(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    if backend is Backend.SDPA_FLASH:
        with _sdpa_only(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    if backend is Backend.SDPA_MEM:
        with _sdpa_only(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    if backend is Backend.FLASH_V2:
        from flash_attn import flash_attn_func
        # flash_attn expects (B, S, H, D); SDPA gives us (B, H, S, D).
        q2, k2, v2 = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        out = flash_attn_func(q2, k2, v2, causal=is_causal)
        return out.transpose(1, 2).contiguous()
    if backend is Backend.FLASH_V3:
        # v3 lives in flash_attn.flash_attn_interface in current releases.[^fa3-blog]
        from flash_attn.flash_attn_interface import flash_attn_func as fa3
        q2, k2, v2 = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        out = fa3(q2, k2, v2, causal=is_causal)
        return out.transpose(1, 2).contiguous()
    raise ValueError(f"unknown backend: {backend}")
```

Shape and dtype pre-flight — fail loudly when a backend's constraints
are violated, instead of silently falling back to SDPA math (which
voids the entire measurement):[^sdpa-notes]

```python
def preflight(q: torch.Tensor, backend: Backend) -> None:
    """Raise if the tensor fails a backend's documented constraint.

    FlashAttention constraints[^fa-repo]:
      - head_dim in {32, 64, 96, 128, 160, 192, 224, 256} depending on version
      - dtype in {fp16, bf16}
      - (v2 training) requires CUDA Ampere+; (v3) requires Hopper (H100).
    SDPA FLASH_ATTENTION backend has similar dtype constraints on CUDA[^sdpa-notes].
    """
    *_, head_dim = q.shape
    if backend in (Backend.FLASH_V2, Backend.FLASH_V3, Backend.SDPA_FLASH):
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"{backend.value} requires fp16 or bf16; got {q.dtype}. "
                "Running in fp32 silently falls back to the math backend "
                "and voids the measurement."
            )
        if head_dim not in {32, 64, 96, 128, 160, 192, 224, 256}:
            raise ValueError(
                f"{backend.value} supports head_dim ∈ "
                f"{{32,64,96,128,160,192,224,256}}; got {head_dim}."
            )
    if backend is Backend.FLASH_V3:
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (9, 0):
            raise ValueError(
                "flash-v3 requires Hopper (SM90+); current device is "
                f"compute capability {major}.{minor}."
            )
```

### 2.3 A minimal transformer block

```python
# attn/block.py
import torch
import torch.nn as nn

from .backends import Backend, attn_call, preflight


class MHA(nn.Module):
    """Multi-head self-attention around the backend switch.

    `backend` is configurable per-layer so the same block can be used
    in the microbench (one backend at a time) and in the step bench
    (uniform backend across the model).
    """

    def __init__(self, d_model: int, n_heads: int, backend: Backend):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.backend = backend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)   # each (B, H, S, D)
        preflight(q, self.backend)
        out = attn_call(q, k, v, backend=self.backend, is_causal=True)
        out = out.transpose(1, 2).reshape(B, S, self.d_model)
        return self.proj(out)
```

### 2.4 The microbench — kernel only

```python
# bench/micro.py
import argparse
import json
import pathlib
import time

import torch

from attn.backends import Backend, attn_call, preflight


def bench_one(backend: Backend, B: int, S: int, H: int, D: int, dtype, warmup=5, iters=20):
    torch.cuda.empty_cache()
    q = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    preflight(q, backend)

    for _ in range(warmup):
        out = attn_call(q, k, v, backend=backend, is_causal=True)
        out.backward(torch.ones_like(out))  # forward+backward for a fair step comparison

    torch.cuda.synchronize()
    peak_before = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        q.grad = k.grad = v.grad = None
        q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
        out = attn_call(q, k, v, backend=backend, is_causal=True)
        out.backward(torch.ones_like(out))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    peak_after = torch.cuda.max_memory_allocated()

    return {
        "backend": backend.value,
        "B": B, "S": S, "H": H, "D": D,
        "dtype": str(dtype).removeprefix("torch."),
        "ms_per_iter": (t1 - t0) * 1000 / iters,
        "peak_MB": peak_after / (1024 ** 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", nargs="+", default=["math", "sdpa-flash", "flash-v2"])
    args = ap.parse_args()

    shapes = [
        (2, 2048, 16, 64),
        (2, 4096, 16, 64),
        (2, 8192, 16, 64),
        (1, 16384, 16, 64),
        (1, 32768, 16, 64),
    ]
    results = []
    for b in args.backends:
        for (B, S, H, D) in shapes:
            try:
                r = bench_one(Backend(b), B, S, H, D, torch.bfloat16)
                results.append(r)
                print(json.dumps(r))
            except Exception as e:
                # Record and continue — common on short-seq/head-dim edge cases.
                results.append({
                    "backend": b, "B": B, "S": S, "H": H, "D": D,
                    "dtype": "bfloat16", "error": str(e),
                })
                print(json.dumps({"skip": b, "reason": str(e)}))
    pathlib.Path(args.out).write_text("\n".join(json.dumps(r) for r in results))


if __name__ == "__main__":
    main()
```

### 2.5 Step bench — full trainer step

```python
# bench/step.py
import argparse
import json
import time

import torch
import torch.nn as nn

from attn.backends import Backend
from attn.block import MHA


class MiniModel(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, backend: Backend):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                MHA(d_model, n_heads, backend),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )
            for _ in range(n_layers)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = x + blk(x)
        return x


def step_bench(backend: Backend, *, B, S, d_model, n_heads, n_layers,
               steps=20, warmup=5, dtype=torch.bfloat16):
    torch.cuda.empty_cache()
    model = MiniModel(d_model, n_heads, n_layers, backend).cuda().to(dtype=dtype)
    x = torch.randn(B, S, d_model, device="cuda", dtype=dtype, requires_grad=True)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for _ in range(warmup):
        optim.zero_grad(set_to_none=True)
        loss = model(x).square().mean()
        loss.backward()
        optim.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        optim.zero_grad(set_to_none=True)
        loss = model(x).square().mean()
        loss.backward()
        optim.step()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()

    tokens_per_step = B * S
    return {
        "backend": backend.value,
        "B": B, "S": S, "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers,
        "step_ms": (t1 - t0) * 1000 / steps,
        "tokens_per_s": tokens_per_step * steps / (t1 - t0),
        "peak_MB": peak / (1024 ** 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfgs = [
        dict(B=2, S=2048, d_model=1024, n_heads=16, n_layers=8),
        dict(B=2, S=4096, d_model=1024, n_heads=16, n_layers=8),
        dict(B=1, S=8192, d_model=1024, n_heads=16, n_layers=8),
    ]
    results = []
    for b in ["math", "sdpa-flash", "flash-v2"]:
        for c in cfgs:
            try:
                r = step_bench(Backend(b), **c)
                results.append(r)
                print(json.dumps(r))
            except RuntimeError as e:
                results.append({"backend": b, **c, "error": str(e)})
                print(json.dumps({"skip": b, **c, "reason": str(e)[:200]}))
    with open(args.out, "w") as f:
        f.write("\n".join(json.dumps(r) for r in results))


if __name__ == "__main__":
    main()
```

### 2.6 `lift_report.md` template

```markdown
# FlashAttention lift report — <run id>

## Environment
- Hardware: <e.g. 1 × H100 SXM5 80GB>  compute capability: <e.g. 9.0>
- PyTorch: <pin>  CUDA: <pin>  flash-attn: <pin, including v2.x vs v3 branch>
- dtype: bf16 (training-realistic)

## 1. Microbench — kernel only
| Shape (B, S, H, D) | math ms | sdpa-flash ms | flash-v2 ms | flash-v3 ms | lift v2 vs math | peak MB math vs flash |
|---|---|---|---|---|---|---|
| (2, 2048, 16, 64) | ... | ... | ... | ... | ... | ... |
| (2, 4096, 16, 64) | ... | ... | ... | ... | ... | ... |
| (2, 8192, 16, 64) | ... | ... | ... | ... | ... | ... |
| (1, 16384, 16, 64) | ... | ... | ... | ... | ... | ... |
| (1, 32768, 16, 64) | OOM in math | ... | ... | ... | n/a (math OOM) | ... |

Expected shape of the result — DO NOT invent; measure:
- The memory advantage of FlashAttention is linear in `S` rather than
  quadratic — that is the point of the algorithm.[^fa-paper][^fa2-paper]
  At long `S`, math OOMs first.
- The time advantage grows with `S` because attention is `O(S²)` in
  the math backend and bandwidth-bound in FlashAttention.[^fa2-paper]

## 2. Step bench — full transformer block
| Config | math ms/step | sdpa-flash ms/step | flash-v2 ms/step | flash-v3 ms/step | step-level lift (v2 vs math) | peak MB math vs flash |
|---|---|---|---|---|---|---|

Note: the step-level lift is always **smaller** than the kernel-only
lift because the non-attention portion of the step (linear projections,
layernorm, optimizer) is unchanged. Amdahl applies: if attention is
40% of step time, a 2× kernel speedup is a 25% step speedup.

## 3. Correctness check
Max absolute deviation of the attention output between backends at the
model's `(B, S, H, D)` and dtype:
| Backend pair | max_abs | reference |
|---|---|---|
| sdpa-flash vs math | <value> | SDPA backends are mathematically equivalent within numerical noise[^sdpa] |
| flash-v2 vs math | <value> | FlashAttention is exact, not an approximation[^fa2-paper] |
| flash-v3 vs math | <value> | same[^fa3-blog] |

If any `max_abs` is above `1e-2` in bf16 at reasonable shapes, suspect
a wrong `is_causal` flag, a transposed layout, or a scale mismatch.

## 4. Attribution
- The non-attention fraction of step time is <X%> in the baseline
  (math) config. (Measured from the kineto trace by categorizing
  kernels.)[^prof] This caps the step-level lift at
  `(1 − non_attn_frac) · kernel_lift + non_attn_frac`.
- The reported step lift agrees with that bound within <Y pp>. If it
  does not, the attribution missed a lane (common suspects: optimizer
  overhead, dataloader stalls, or a bf16 → fp32 cast in the loss).
```

## 3. Validation steps

1. **Backend is actually selected.** Run with `TORCH_CPP_LOG_LEVEL=INFO`
   and confirm the SDPA backend logger prints `FLASH_ATTENTION` chosen
   (not `MATH`). If PyTorch silently falls back to math, the measurement
   is invalid — the preflight check is there to prevent this.[^sdpa-notes]
2. **Correctness at the chosen dtype.** `attn_call` with each backend
   at `(B, S, H, D)` = `(2, 2048, 16, 64)` in bf16 should match the
   math backend's output to `< 1e-2` max-abs. FlashAttention is exact
   (not approximate) and preserves the softmax result up to bf16
   roundoff.[^fa2-paper]
3. **Microbench long-seq expectation.** `python bench/micro.py` with
   `S ∈ {2048, 4096, 8192, 16384, 32768}` in bf16. The math backend
   hits OOM at `S ≥ 16384` on an 80 GB card at `d_model=1024`;
   FlashAttention backends do not, because attention memory is `O(S)`
   not `O(S²)`.[^fa2-paper]
4. **Step bench sanity.** `python bench/step.py`. Step-level lift
   between flash-v2 and math is **smaller** than the kernel-only lift
   by Amdahl's law — reviewer should confirm this ordering holds; if
   step-level lift > kernel lift, the bench is mis-timed.
5. **Hopper-only check.** On non-Hopper, `preflight` raises before
   flash-v3 runs; the run log shows the exception, not a silent skip.
6. **No silent fallback test.** Delete the `flash-attn` wheel; the
   FLASH_V2 / FLASH_V3 branches must raise ImportError, not silently
   downgrade to sdpa-flash.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| Backend switch | `sdpa_kernel` context manager used to force a single backend, not relying on heuristic auto-selection[^sdpa-kernel] | 1 |
| Preflight | Dtype, head_dim, and compute-capability constraints checked before dispatch; silent fallback impossible | 2 |
| Layout correctness | `(B, H, S, D)` vs `(B, S, H, D)` transposes explicit at the boundary, not hoped-for[^fa-repo] | 1 |
| Correctness checked | Max-abs attention output deviation between backends reported and below threshold | 1 |
| Kernel microbench | Runs forward + backward (not just forward); reports time and peak memory | 1 |
| Step bench | Reports step time and tokens/s; distinguishes kernel-level and step-level lift | 2 |
| Amdahl framing | Step lift vs kernel lift relationship explained; non-attention fraction cited | 1 |
| Long-seq expectation | At long `S`, math OOMs before flash does; reported, not asserted[^fa2-paper] | 1 |
| Hardware honesty | Flash v3 attempted only on Hopper; preflight guard present[^fa3-blog] | 1 |
| Versions pinned | PyTorch, CUDA, flash-attn version pins at top of report | 1 |
| No invented lift | Every "X% faster" is a cell in the report, sourced from a trace | 2 |

Pass ≥ 10/14. Auto-fail if any lift number in the report cannot be
traced to a measurement.

## 5. Common mistakes

- **Letting SDPA silently fall back.** Omitting `sdpa_kernel` or
  listing multiple backends in the context lets PyTorch pick — and
  when fp32 inputs disqualify FLASH_ATTENTION, it silently uses math.
  The measured "flash" column is then math, and the headline lift
  evaporates.[^sdpa-kernel][^sdpa-notes]
- **Measuring forward only.** FlashAttention's backward pass is where
  a significant fraction of the activation-memory saving applies.
  Forward-only benches overstate the memory delta for the full step.[^fa2-paper]
- **Comparing fp32 math vs bf16 flash.** FlashAttention requires fp16
  or bf16; math runs in fp32 too. If baseline is fp32 and treatment
  is bf16, half the measured speedup is the dtype change, not the
  algorithm. Hold dtype constant across backends.[^fa-repo]
- **Wrong tensor layout.** SDPA takes `(B, H, S, D)`; `flash_attn`
  takes `(B, S, H, D)`. A missing transpose does not raise — it
  produces garbage output that still has the right shape. Always
  correctness-check against math.[^fa-repo][^sdpa]
- **Head dim not in the supported set.** `head_dim=48` or `=80` are
  common model choices that FlashAttention does not support in all
  versions; without preflight the dispatch silently falls back.[^fa-repo]
- **Attempting FlashAttention v3 on non-Hopper.** The v3 kernels use
  TMA and WGMMA instructions that do not exist pre-SM90. Without a
  preflight, the attempt either crashes with a cryptic PTX error or
  the `flash-attn` wheel refuses to install.[^fa3-blog]
- **Reporting kernel speedup as step speedup.** 2× faster attention
  does not mean 2× faster training. Amdahl applies: if attention is
  40% of step time, the max step-level speedup from infinitely fast
  attention is 1 / (1 − 0.40) = 1.67×.
- **Not holding batch/seq constant across backends.** A "we tuned
  batch for each backend" comparison measures two different workloads.
  Hold `(B, S, H, D, dtype)` constant per row; vary across rows.

## 6. References

- PyTorch `torch.nn.functional.scaled_dot_product_attention` reference.[^sdpa]
- PyTorch `torch.nn.attention.sdpa_kernel` context manager.[^sdpa-kernel]
- PyTorch SDPA tutorial — backend selection and notes.[^sdpa-notes]
- FlashAttention v1 paper — the IO-aware attention algorithm.[^fa-paper]
- FlashAttention v2 paper — improved parallelism and tiling.[^fa2-paper]
- FlashAttention repository — API, supported dtypes, head dims, hardware.[^fa-repo]
- FlashAttention v3 announcement — Hopper-specific async / TMA kernels.[^fa3-blog]
- PyTorch Profiler documentation — how to get per-kernel category times
  for the Amdahl attribution in §4 of the report.[^prof]

[^sdpa]: PyTorch, `torch.nn.functional.scaled_dot_product_attention` — https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
[^sdpa-kernel]: PyTorch, `torch.nn.attention.sdpa_kernel` — https://pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html
[^sdpa-notes]: PyTorch tutorial, "Implementing High-Performance Transformers with Scaled Dot Product Attention" — https://pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html
[^fa-paper]: Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", arXiv:2205.14135 — https://arxiv.org/abs/2205.14135
[^fa2-paper]: Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", arXiv:2307.08691 — https://arxiv.org/abs/2307.08691
[^fa-repo]: Dao-AILab, FlashAttention repository — https://github.com/Dao-AILab/flash-attention
[^fa3-blog]: Dao et al., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision" — https://tridao.me/blog/2024/flash3/
[^prof]: PyTorch Profiler documentation — https://pytorch.org/docs/stable/profiler.html
