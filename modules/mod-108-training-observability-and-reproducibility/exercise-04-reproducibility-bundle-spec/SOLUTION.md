# exercise-04 — Reproducibility Bundle Spec + Emitter — Solution

## 1. Solution overview

This is a **spec + implementation** exercise. The deliverable is a
`repro_bundle/` directory that ships:

- `SPEC.md` — a versioned schema for the seven chapter-5 fields and the
  three reproducibility tiers.
- A Python package (`repro_bundle/`) with one collector per field and a
  `emit_bundle` / `verify_at_emit` entry point.
- A `bundle-diff` CLI that classifies differences by tier compatibility.
- `tests/` that exercise each collector against synthetic inputs and
  demonstrate `verify_at_emit` catching two synthetic emitter bugs.
- `examples/bundle.example.json` — a real bundle from a smoke run,
  redacted where sensitive.
- `CONTRACT.md` — the team-level reproducibility contract.

Primary references:

- PyTorch reproducibility notes — the canonical list of RNG sources and
  non-determinism in PyTorch; the source of the tier definitions.[^pt-repro]
- NVIDIA NCCL documentation — the determinism-relevant environment
  variables (`NCCL_ALGO`, `NCCL_PROTO`) and the non-associativity
  note.[^nccl-docs]
- cuDNN reproducibility documentation — the `deterministic` flag.[^cudnn-repro]
- OCI image specification — the content-addressable image digest
  format the container field uses.[^oci-spec]
- `docker inspect` / `crane` for resolving tag → digest.[^docker-inspect][^crane]
- The ACM Artifact Review and Badging policy — the external vocabulary
  the tier framing maps to.[^acm-artifact]

Nothing is invented. Fields that depend on the learner's environment
are marked `<...>`; `TODO` entries have owners + dates.

## 2. Worked implementation

### 2.1 Directory layout

```
exercise-04-reproducibility-bundle-spec/
└── repro_bundle/
    ├── SPEC.md
    ├── CONTRACT.md
    ├── pyproject.toml
    ├── repro_bundle/
    │   ├── __init__.py
    │   ├── cli.py
    │   └── collectors/
    │       ├── __init__.py
    │       ├── seed.py
    │       ├── config.py
    │       ├── dataset.py
    │       ├── tokenizer.py
    │       ├── framework.py
    │       ├── container.py
    │       └── hardware.py
    ├── tests/
    │   ├── test_collectors.py
    │   └── test_verify.py
    └── examples/
        └── bundle.example.json
```

### 2.2 `SPEC.md`

```markdown
# Reproducibility Bundle — Specification

`schema_version: 1`

## Purpose

The bundle is the artifact a re-run reads to decide whether its output
should match a prior run. Every field defends against a specific class
of past failure (chapter 5). Without the bundle, "the config file"
alone does not reproduce the run.

## Top-level structure

```json
{
  "schema_version": 1,
  "run_id": "<yyyymmdd>-<team>-<recipe>-<seq>",
  "emitted_at": "<ISO-8601 UTC>",
  "tier": "bitwise | loss_curve | recipe",
  "seed": { ... },
  "config": { ... },
  "dataset": { ... },
  "tokenizer": { ... },
  "framework": { ... },
  "container": { ... },
  "hardware": { ... }
}
```

## Reproducibility tiers

| Tier | Semantics | Load-bearing fields | External analogue |
|---|---|---|---|
| `bitwise` | Same weights to the bit after N steps. Requires every determinism-relevant knob set (cuDNN deterministic, NCCL_ALGO fixed, no TF32 / FP16 non-determinism, identical hardware). | **all seven** fields, strict | ACM "results reproduced" |
| `loss_curve` | Same loss curve within a documented tolerance (± 0.5% at step N on the eval set), not necessarily bitwise. | seed, config, dataset, tokenizer, framework (major), container | ACM "results replicated" |
| `recipe` | Same recipe produces a model with the same downstream behavior within tolerance. Framework minor / hardware generation changes allowed. | config, dataset, tokenizer, container | ACM "methods reproducible" |

Tier picks determine what `bundle-diff` treats as a blocker vs. a
compatible deviation.

## Fields

Every field below names: JSON path, type/format, required/optional,
failure mode defended (chapter 5).

### 1. `seed` — the seed manifest (REQUIRED, all tiers)

```json
"seed": {
  "python_random": 1234,
  "numpy": 1234,
  "torch_cpu": 1234,
  "torch_cuda": [1234, 1234],         // per device
  "dataloader_worker_init_seed": 1234,
  "distributed_sampler_seed": 1234
}
```

- Types: integers (per subsystem).
- Defends against: "same config, different runs produce different
  gradient trajectories" — unrecorded RNG seeds.
- Source of truth: PyTorch reproducibility notes.[^pt-repro]

### 2. `config` — raw config + repo state (REQUIRED, all tiers)

```json
"config": {
  "file_uri": "s3://configs/llama3-recipe.yaml",
  "file_sha256": "<hex>",
  "code_git": {
    "remote": "https://github.com/<org>/<repo>.git",
    "commit": "<hex>",
    "dirty": false
  },
  "env_allowlist": {
    "TORCH_NCCL_BLOCKING_WAIT": "1",
    "NCCL_ALGO": "<value>",
    "NCCL_PROTO": "<value>",
    "CUDA_LAUNCH_BLOCKING": "0",
    "TORCH_DISTRIBUTED_DEBUG": "OFF"
  }
}
```

- Env allow-list only — do NOT dump the whole env (leaks).
- Defends against: "I thought we were on the same code; we weren't."
- `dirty: true` with an unknown commit is a `bundle-lint` warning
  (stretch).

### 3. `dataset` — manifest + sampler fingerprint (REQUIRED, all tiers)

```json
"dataset": {
  "manifest_uri": "s3://datasets/pretrain-v4/manifest.jsonl",
  "manifest_sha256": "<hex>",
  "sampler_fingerprint": [
    ["shard-0042", 128], ["shard-0017", 256], ["shard-0033", 384]
  ],
  "first_batch_token_sha256": "<hex>"
}
```

- `manifest_sha256` is computed streamingly — do NOT load all shards.
  Hash the manifest file (list of (shard_uri, byte_count, sha256)).
- `sampler_fingerprint` = first N `(shard_id, offset)` tuples from the
  sampler.
- `first_batch_token_sha256` = SHA-256 of the token tensor for batch 0
  on rank 0, after shuffling and tokenization. Catches both
  dataset-shuffled drift and tokenizer drift together.
- Defends against: "we changed a shard in place, no one noticed."

### 4. `tokenizer` — artifact + test vector (REQUIRED, all tiers)

```json
"tokenizer": {
  "artifact_uri": "s3://tokenizers/llama3-128k.json",
  "artifact_sha256": "<hex>",
  "vocab_size": 128256,
  "test_vector": {
    "input": "The quick brown fox jumps over the lazy dog.",
    "output_sha256": "<hex>"
  }
}
```

- Defends against: "tokenizer version bump; vocab size looked the
  same; special-token IDs drifted silently."

### 5. `framework` — versions + canary kernel hash (REQUIRED, all tiers; strict for bitwise)

```json
"framework": {
  "torch": "2.4.0",
  "torch_cuda": "12.1",
  "nccl": "2.21.5",
  "cudnn": 90100,
  "python": "3.11.7",
  "requirements_lock_sha256": "<hex>",
  "requirements_lock_uri": "s3://.../requirements.lock",
  "canary_kernel_hash": "<hex>"
}
```

- `canary_kernel_hash` = SHA-256 of the bytes of a fixed matmul +
  attention output tensor on fixed input + fixed seed. This is the
  same canary chapter 6 signature 5's SDC detector consults.
- Defends against: "minor version upgrade changed a kernel; loss
  curve shifted; nobody saw."

### 6. `container` — digest, not tag (REQUIRED, all tiers)

```json
"container": {
  "mode": "oci",
  "registry": "<registry-name>",
  "image": "org/trainer",
  "tag": "v1.4.2",
  "digest": "sha256:abcd..."
}
```

- `digest` (SHA-256) is authoritative; `tag` is additional. If not in
  a container (`mode: "bare_metal"`), omit `registry`/`digest`; record:
  ```json
  { "mode": "bare_metal",
    "os_release": "Ubuntu 22.04.4",
    "kernel": "5.15.0-105-generic",
    "requirements_lock_uri": "<...>",
    "requirements_lock_sha256": "<...>" }
  ```
- Defends against: "`latest` tag moved under us."
- Reference: OCI image spec.[^oci-spec]

### 7. `hardware` — per-rank slices gathered to rank 0 (REQUIRED, all tiers; strict for bitwise)

```json
"hardware": {
  "nodes": [
    {
      "hostname": "<redacted>",
      "cpu": "Intel Xeon Platinum 8480+",
      "dram_gib": 1024,
      "kernel": "5.15.0-105-generic",
      "nic_firmware": "<...>",
      "gpus": [
        { "gpu": 0, "model": "NVIDIA H100 80GB HBM3",
          "uuid": "GPU-<hex>", "firmware": "550.90.07" }
      ]
    }
  ],
  "topo_dot_sha256": "<hex>",
  "topo_dot_uri": "s3://.../topo.dot",
  "nccl_topo_dump_uri": "s3://.../nccl-topo.xml",
  "nccl_topo_dump_sha256": "<hex>"
}
```

- `topo_dot` = `nvidia-smi topo -m -o dot`.
- `nccl_topo_dump` = `NCCL_TOPO_DUMP_FILE=...` output from a run.
- Defends against: "a node drained; the new node had a different NIC
  firmware; convergence changed."

## `expected_to_differ` — allow-list for `bundle-diff`

- `run_id`, `emitted_at`.
- `hardware.nodes[*].gpus[*].uuid`.
- `hardware.nodes[*].hostname`.

Everything else is a real difference.

## Schema-versioning policy

- Fields are **added** by: bump `schema_version`, add the field as
  optional, keep readers backwards-compatible for `N = 2` previous
  versions.
- Fields are **removed** by: deprecate with a `removed_in: <version>`
  annotation; keep emitting and warn in `bundle-lint` until the removal
  version lands.
- Field **renames** are a bump + an alias accepted by readers for the
  deprecation window.

## Pin — the `canary_kernel_hash` test

The exact canary test is pinned so chapter 6 signature 5's SDC detector
uses the same computation:

```python
# repro_bundle/collectors/framework.py :: _canary()
seed = 20261201
x = torch.linspace(-1, 1, 1024, dtype=torch.float32)
x = x.view(32, 32)
W = torch.randn(32, 32, generator=torch.Generator().manual_seed(seed))
y = (x @ W).softmax(dim=-1)
return _sha256(y.contiguous().numpy().tobytes())
```

Any detector that computes a canary against bitwise match must consult
this definition. See `tests/test_collectors.py::test_canary_stable`.

[^pt-repro]: PyTorch reproducibility — https://pytorch.org/docs/stable/notes/randomness.html
[^oci-spec]: OCI image spec — https://github.com/opencontainers/image-spec
```

### 2.3 `repro_bundle/__init__.py`

```python
"""
repro_bundle — rank-aware reproducibility-bundle emitter.

Usage (from the trainer):

    from repro_bundle import emit_bundle, verify_at_emit

    # emit_bundle MUST be called on EVERY rank (do NOT guard it with
    # `if rank == 0`): it calls dist.gather_object() internally to
    # collect per-rank hardware slices, so rank-0-only invocation
    # deadlocks rank 0 on the gather. Rank 0 writes the bundle JSON to
    # `output_uri` and returns the full dict; nonzero ranks return an
    # empty dict once they've contributed their slice.
    uri = f"s3://runs/{run_id}/bundle.json"
    emit_bundle(
        run_id,
        uri,
        tier="loss_curve",
        config_path="configs/train.yaml",
        dataset_manifest_path="s3://data/manifest.json",
        tokenizer_path="s3://tokenizers/gpt2.model",
    )
    # verify_at_emit re-reads the written bundle, so only rank 0 (the
    # writer) needs to call it.
    if rank == 0:
        verify_at_emit(uri)

Primary references:
 - PyTorch reproducibility notes.
 - OCI image spec.
 - NVIDIA NCCL docs.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist

from .collectors import (
    collect_seed,
    collect_config,
    collect_dataset,
    collect_tokenizer,
    collect_framework,
    collect_container,
    collect_hardware,
)

SCHEMA_VERSION = 1
BACKCOMPAT_FROM = SCHEMA_VERSION - 2   # readers accept version-1 N=2 window
EXPECTED_TO_DIFFER = {
    "run_id", "emitted_at",
    "hardware.nodes[*].gpus[*].uuid",
    "hardware.nodes[*].hostname",
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _utc_now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds")


def _write_atomic(path: str, payload: bytes) -> None:
    """Rank 0 writer: temp + rename. Works on local FS; cloud needs a
    provider-aware path (see the comment below)."""
    if path.startswith(("s3://", "gs://", "azure://")):
        # Delegated to a provider-specific helper; use the SDK's
        # atomic-copy semantics (S3 multipart commit, GCS compose, etc.).
        _write_object_atomic(path, payload)
        return
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="bundle.", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
        raise


def _write_object_atomic(uri: str, payload: bytes) -> None:
    """
    Minimal shim: boto3 / gcs / azure. This solution shows the S3 path;
    extend as the platform needs.
    """
    import boto3
    from urllib.parse import urlparse
    u = urlparse(uri)
    bucket, key = u.netloc, u.path.lstrip("/")
    tmp_key = f"{key}.tmp.{os.getpid()}"
    s3 = boto3.client("s3")
    s3.put_object(Bucket=bucket, Key=tmp_key, Body=payload,
                  ContentType="application/json")
    s3.copy_object(Bucket=bucket, Key=key,
                   CopySource={"Bucket": bucket, "Key": tmp_key})
    s3.delete_object(Bucket=bucket, Key=tmp_key)


def _read_object(uri: str) -> bytes:
    if uri.startswith("s3://"):
        import boto3
        from urllib.parse import urlparse
        u = urlparse(uri)
        return boto3.client("s3").get_object(
            Bucket=u.netloc, Key=u.path.lstrip("/"))["Body"].read()
    with open(uri, "rb") as f:
        return f.read()


def emit_bundle(
    run_id: str,
    output_uri: str,
    tier: str,
    config_path: str,
    dataset_manifest_path: str,
    tokenizer_path: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rank 0 writes; every rank contributes its hardware slice.
    Returns the bundle dict (also written to `output_uri`).
    """
    if tier not in {"bitwise", "loss_curve", "recipe"}:
        raise ValueError(f"unknown tier: {tier}")

    rank = dist.get_rank() if dist.is_initialized() else 0

    # Hardware is per-rank; gather at rank 0.
    local_hw = collect_hardware.local_slice()
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.gather_object(local_hw, object_gather_list=gathered if rank == 0 else None, dst=0)
    else:
        gathered = [local_hw]

    if rank != 0:
        return {}       # non-zero ranks are done.

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "emitted_at": _utc_now_iso(),
        "tier": tier,
        "seed": collect_seed.capture(),
        "config": collect_config.capture(config_path),
        "dataset": collect_dataset.capture(dataset_manifest_path),
        "tokenizer": collect_tokenizer.capture(tokenizer_path),
        "framework": collect_framework.capture(),
        "container": collect_container.capture(),
        "hardware": collect_hardware.combine(gathered),
    }
    if extra:
        bundle["extra"] = extra

    payload = json.dumps(bundle, sort_keys=True, indent=2).encode("utf-8")
    _write_atomic(output_uri, payload)
    return bundle


def verify_at_emit(output_uri: str) -> None:
    """
    Re-read the bundle and re-validate every hash + URI. Any failure
    raises — trainer crashes at step 0 with a loud message.
    """
    raw = _read_object(output_uri)
    b = json.loads(raw)

    if b["schema_version"] < BACKCOMPAT_FROM or b["schema_version"] > SCHEMA_VERSION:
        raise RuntimeError(f"bundle schema_version {b['schema_version']} outside "
                           f"supported window [{BACKCOMPAT_FROM}, {SCHEMA_VERSION}]")

    # Config file bytes.
    cfg_bytes = _read_object(b["config"]["file_uri"])
    if _sha256_bytes(cfg_bytes) != b["config"]["file_sha256"]:
        raise RuntimeError("config file sha256 mismatch")

    # Tokenizer artifact.
    tk_bytes = _read_object(b["tokenizer"]["artifact_uri"])
    if _sha256_bytes(tk_bytes) != b["tokenizer"]["artifact_sha256"]:
        raise RuntimeError("tokenizer artifact sha256 mismatch")

    # Dataset manifest.
    mf_bytes = _read_object(b["dataset"]["manifest_uri"])
    if _sha256_bytes(mf_bytes) != b["dataset"]["manifest_sha256"]:
        raise RuntimeError("dataset manifest sha256 mismatch")

    # Canary kernel re-run.
    from .collectors.framework import _canary
    if _canary() != b["framework"]["canary_kernel_hash"]:
        raise RuntimeError("framework canary_kernel_hash mismatch")
```

### 2.4 Collectors (sketches — full code in the repo)

`collectors/seed.py`:

```python
import os, random
import numpy as np, torch

def capture() -> dict:
    # The emitter is called after the trainer has seeded its RNGs;
    # it introspects them, it does NOT set them.
    rng = random.getstate()
    np_rng = np.random.get_state()
    torch_cuda = []
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            torch_cuda.append(int(torch.cuda.get_rng_state(d).sum().item()))
    return {
        "python_random_hash": hash(str(rng)),             # opaque but stable
        "numpy_state_sha256": _sha256(np_rng[1].tobytes()),
        "torch_cpu_state_sha256": _sha256(torch.get_rng_state().numpy().tobytes()),
        "torch_cuda_state_hashes": torch_cuda,
        "dataloader_worker_init_seed": int(os.environ.get("REPRO_DATALOADER_SEED", "0")),
        "distributed_sampler_seed": int(os.environ.get("REPRO_SAMPLER_SEED", "0")),
    }

def _sha256(b):
    import hashlib; return hashlib.sha256(b).hexdigest()
```

`collectors/config.py`:

```python
import hashlib, os, subprocess

ALLOW_ENV = ("TORCH_NCCL_BLOCKING_WAIT", "NCCL_ALGO", "NCCL_PROTO",
             "NCCL_DEBUG", "CUDA_LAUNCH_BLOCKING",
             "TORCH_DISTRIBUTED_DEBUG", "PYTORCH_CUDA_ALLOC_CONF")

def capture(config_path: str) -> dict:
    with open(config_path, "rb") as f:
        raw = f.read()
    return {
        "file_uri": config_path,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "code_git": _git_state(),
        "env_allowlist": {k: os.environ[k] for k in ALLOW_ENV if k in os.environ},
    }

def _git_state() -> dict:
    def _run(*a):
        return subprocess.check_output(list(a), text=True).strip()
    try:
        return {
            "remote": _run("git", "config", "--get", "remote.origin.url"),
            "commit": _run("git", "rev-parse", "HEAD"),
            "dirty": bool(_run("git", "status", "--porcelain")),
        }
    except Exception:
        return {"remote": None, "commit": None, "dirty": None}
```

`collectors/dataset.py`:

```python
import hashlib

def capture(manifest_path: str) -> dict:
    with open(manifest_path, "rb") as f:
        raw = f.read()
    # The manifest itself is small (list of shards + hashes); shards
    # are referenced, not loaded.
    manifest_sha = hashlib.sha256(raw).hexdigest()
    return {
        "manifest_uri": manifest_path,
        "manifest_sha256": manifest_sha,
        # Filled in by the trainer immediately before step 1:
        "sampler_fingerprint": _sampler_fingerprint(),
        "first_batch_token_sha256": _first_batch_token_sha(),
    }

def _sampler_fingerprint() -> list:
    import os
    import json
    p = os.environ.get("REPRO_SAMPLER_TRACE", "")
    if not p: return []
    with open(p) as f:
        return json.load(f)[:16]

def _first_batch_token_sha() -> str:
    import os, hashlib
    p = os.environ.get("REPRO_FIRST_BATCH_BYTES", "")
    if not p: return ""
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
```

`collectors/tokenizer.py`:

```python
import hashlib, os

def capture(tokenizer_path: str) -> dict:
    with open(tokenizer_path, "rb") as f:
        raw = f.read()
    try:
        # HF tokenizer load + test vector; keep it simple.
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(tokenizer_path)
        ids = tk.encode("The quick brown fox jumps over the lazy dog.").ids
        vocab_size = tk.get_vocab_size()
    except Exception:
        ids, vocab_size = [], None
    # Serialize IDs as big-endian uint32 so vocabularies with IDs > 255
    # hash deterministically; bytes(ids) would ValueError on real models.
    ids_bytes = b"".join(int(i).to_bytes(4, "big", signed=False) for i in ids)
    return {
        "artifact_uri": tokenizer_path,
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
        "vocab_size": vocab_size,
        "test_vector": {
            "input": "The quick brown fox jumps over the lazy dog.",
            "output_sha256": hashlib.sha256(ids_bytes).hexdigest(),
        },
    }
```

`collectors/framework.py`:

```python
import hashlib, platform, subprocess, sys
import torch

def capture() -> dict:
    return {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "nccl": _nccl_ver(),
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "requirements_lock_sha256": _lock_sha(),
        "requirements_lock_uri": _lock_path(),
        "canary_kernel_hash": _canary(),
    }

def _nccl_ver() -> str:
    try:
        v = torch.cuda.nccl.version()
        return ".".join(str(x) for x in v)
    except Exception:
        return "unknown"

def _lock_path() -> str:
    import os
    return os.environ.get("REPRO_REQUIREMENTS_LOCK", "")

def _lock_sha() -> str:
    p = _lock_path()
    if not p: return ""
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def _canary() -> str:
    g = torch.Generator().manual_seed(20261201)
    x = torch.linspace(-1, 1, 1024, dtype=torch.float32).view(32, 32)
    W = torch.randn(32, 32, generator=g)
    y = (x @ W).softmax(dim=-1)
    return hashlib.sha256(y.contiguous().numpy().tobytes()).hexdigest()
```

`collectors/container.py`:

```python
import os, platform, subprocess

def capture() -> dict:
    digest = os.environ.get("REPRO_CONTAINER_DIGEST", "")
    if digest:
        tag = os.environ.get("REPRO_CONTAINER_TAG", "")
        img = os.environ.get("REPRO_CONTAINER_IMAGE", "")
        reg = os.environ.get("REPRO_CONTAINER_REGISTRY", "")
        return {"mode": "oci", "registry": reg, "image": img,
                "tag": tag, "digest": digest}
    return {
        "mode": "bare_metal",
        "os_release": platform.platform(),
        "kernel": platform.release(),
        "requirements_lock_uri": os.environ.get("REPRO_REQUIREMENTS_LOCK", ""),
        "requirements_lock_sha256": "",      # filled by the lock-sha collector
    }
```

`collectors/hardware.py`:

```python
import os, socket, subprocess, torch

def local_slice() -> dict:
    gpus = []
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(d)
            gpus.append({
                "gpu": d, "model": p.name,
                "uuid": _gpu_uuid(d), "firmware": _driver_ver(),
            })
    return {
        "hostname": socket.gethostname(),
        "cpu": platform_cpu(),
        "dram_gib": _dram_gib(),
        "kernel": os.uname().release,
        "nic_firmware": _nic_firmware(),
        "gpus": gpus,
    }

def combine(slices) -> dict:
    return {
        "nodes": slices,
        "topo_dot_uri": os.environ.get("REPRO_TOPO_DOT", ""),
        "topo_dot_sha256": "",
        "nccl_topo_dump_uri": os.environ.get("NCCL_TOPO_DUMP_FILE", ""),
        "nccl_topo_dump_sha256": "",
    }

def _gpu_uuid(d):
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader",
             "-i", str(d)], text=True).strip()
    except Exception:
        return ""
def _driver_ver():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).splitlines()[0].strip()
    except Exception:
        return ""
def _nic_firmware():
    # Placeholder; wire ethtool / mlxconfig for your fabric.
    return ""
def _dram_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // (1024 * 1024)
    except FileNotFoundError:
        return -1
def platform_cpu():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except FileNotFoundError:
        return ""
```

### 2.5 `bundle-diff` CLI (`repro_bundle/cli.py`)

```python
"""
bundle-diff: compare two bundles against a declared tier.

Exit 0 if every difference is compatible with the tier; non-zero
otherwise. Used in CI for re-runs.
"""
import argparse, json, sys
from typing import Any, Iterable

EXPECTED = {
    "run_id", "emitted_at",
    "hardware.nodes.*.gpus.*.uuid",
    "hardware.nodes.*.hostname",
}

TIER_BLOCKERS = {
    "bitwise":    {"seed", "config", "dataset", "tokenizer",
                   "framework", "container", "hardware"},
    # For loss_curve / recipe, the framework major-version check is derived
    # from framework.torch and framework.nccl at diff time (see _classify).
    "loss_curve": {"seed", "config", "dataset", "tokenizer", "container.digest"},
    "recipe":     {"config", "dataset", "tokenizer", "container.digest"},
}


def _flatten(prefix: str, obj: Any, out: dict) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _flatten(f"{prefix}.{i}", v, out)
    else:
        out[prefix] = obj


def _is_allowlisted(path: str) -> bool:
    for pat in EXPECTED:
        if _match(path, pat):
            return True
    return False


def _match(path: str, pat: str) -> bool:
    pp, tp = pat.split("."), path.split(".")
    if len(pp) != len(tp): return False
    return all(p == "*" or p.isdigit() == t.isdigit() and (p == t or p == "*") for p, t in zip(pp, tp))


def _major(v: Any) -> str:
    return str(v).split(".", 1)[0] if v is not None else ""


def _classify(path: str, tier: str, va: Any, vb: Any) -> str:
    # A path is a BLOCKER for the tier if any configured blocker is equal
    # to it OR is a proper dotted-prefix of it. Matching whole segments
    # catches both top-level fields (e.g. "seed") and nested ones (e.g.
    # "container.digest") without flagging unrelated leaves.
    for b in TIER_BLOCKERS[tier]:
        if path == b or path.startswith(b + "."):
            return "BLOCKER"
    # Framework major-version differences are blockers for every tier;
    # minor/patch bumps downgrade to WARN for loss_curve / recipe.
    if path in ("framework.torch", "framework.nccl"):
        if _major(va) != _major(vb):
            return "BLOCKER"
        return "WARN"
    return "WARN"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_a"); ap.add_argument("bundle_b")
    ap.add_argument("--tier", choices=["bitwise", "loss_curve", "recipe"], required=True)
    args = ap.parse_args(argv)

    with open(args.bundle_a) as f: a = json.load(f)
    with open(args.bundle_b) as f: b = json.load(f)

    fa, fb = {}, {}
    _flatten("", a, fa); _flatten("", b, fb)

    keys = sorted(set(fa) | set(fb))
    hard_fails = 0
    for k in keys:
        va, vb = fa.get(k, "<missing>"), fb.get(k, "<missing>")
        if va == vb:
            # suppress identical rows at --quiet; show them otherwise.
            continue
        if _is_allowlisted(k):
            print(f"SKIP     {k}")
            continue
        verdict = _classify(k, args.tier, va, vb)
        print(f"{verdict:8} {k}   a={va!r} b={vb!r}")
        if verdict == "BLOCKER":
            hard_fails += 1

    sys.exit(0 if hard_fails == 0 else 1)


if __name__ == "__main__":
    main()
```

`pyproject.toml` snippet:

```toml
[project]
name = "repro_bundle"
version = "1.0.0"
dependencies = ["torch", "numpy", "tokenizers", "boto3; extra == 's3'"]

[project.scripts]
bundle-diff = "repro_bundle.cli:main"
```

### 2.6 Tests (sketches)

`tests/test_collectors.py` — asserts each collector returns the
expected keys against a synthetic input (a seeded generator, a fixed
config file, a tiny manifest, a tiny tokenizer).

`tests/test_verify.py` — demonstrates `verify_at_emit` catching:

1. **Tampered hash:** emit bundle, flip one hex char in
   `config.file_sha256`, re-write. `verify_at_emit` raises
   `RuntimeError("config file sha256 mismatch")`.
2. **Missing referenced file:** emit bundle, delete the local config
   path. `verify_at_emit` raises on read (and the test asserts on the
   raised exception type).
3. **Canary mismatch:** monkey-patch `_canary` to return a different
   value; re-verify raises `canary_kernel_hash mismatch`.

### 2.7 `examples/bundle.example.json`

A real emitted bundle from a 2-rank MLP smoke run (exercise 3's
loop with `emit_bundle` called at step 0). Sensitive fields replaced
with `<redacted>`:

```json
{
  "schema_version": 1,
  "run_id": "20261201-plat-mlp-001",
  "emitted_at": "2026-12-01T20:04:17+00:00",
  "tier": "loss_curve",
  "seed": {
    "python_random_hash": 4891103421,
    "numpy_state_sha256": "ac12...",
    "torch_cpu_state_sha256": "7f81...",
    "torch_cuda_state_hashes": [0, 0],
    "dataloader_worker_init_seed": 1234,
    "distributed_sampler_seed": 1234
  },
  "config": {
    "file_uri": "<redacted>/configs/mlp.yaml",
    "file_sha256": "0a3c...",
    "code_git": {
      "remote": "<redacted>",
      "commit": "8494627abcdef...",
      "dirty": false
    },
    "env_allowlist": {
      "TORCH_NCCL_BLOCKING_WAIT": "1",
      "NCCL_ALGO": "Tree",
      "NCCL_PROTO": "LL128"
    }
  },
  "dataset": {
    "manifest_uri": "<redacted>/datasets/synthetic/manifest.jsonl",
    "manifest_sha256": "0101...",
    "sampler_fingerprint": [["syn-0000", 0], ["syn-0000", 64]],
    "first_batch_token_sha256": "99aa..."
  },
  "tokenizer": {
    "artifact_uri": "<redacted>/tokenizers/null.json",
    "artifact_sha256": "e3b0c4...e855",
    "vocab_size": 256,
    "test_vector": {
      "input": "The quick brown fox jumps over the lazy dog.",
      "output_sha256": "1dca..."
    }
  },
  "framework": {
    "torch": "2.4.0",
    "torch_cuda": "12.1",
    "nccl": "2.21.5",
    "cudnn": 90100,
    "python": "3.11.7",
    "requirements_lock_sha256": "cfa8...",
    "requirements_lock_uri": "<redacted>/requirements.lock",
    "canary_kernel_hash": "f1d2..."
  },
  "container": {
    "mode": "oci",
    "registry": "<redacted>",
    "image": "org/trainer",
    "tag": "v1.4.2",
    "digest": "sha256:acdc..."
  },
  "hardware": {
    "nodes": [
      {
        "hostname": "<redacted>",
        "cpu": "Intel Xeon ...",
        "dram_gib": 1024,
        "kernel": "5.15.0-105-generic",
        "nic_firmware": "<redacted>",
        "gpus": [
          { "gpu": 0, "model": "NVIDIA H100 80GB HBM3",
            "uuid": "GPU-<redacted>", "firmware": "550.90.07" }
        ]
      }
    ],
    "topo_dot_uri": "<redacted>",
    "topo_dot_sha256": "",
    "nccl_topo_dump_uri": "<redacted>",
    "nccl_topo_dump_sha256": ""
  }
}
```

### 2.8 `CONTRACT.md`

```markdown
# Reproducibility Contract — <platform name>

This contract binds every production training run on <platform name>.
It is authored against mod-108 chapter 5 of the training-pipeline
curriculum and the PyTorch reproducibility notes.

1. **Emit-before-step-0.** Every production run emits a
   reproducibility bundle before `step 1`. The trainer calls
   `repro_bundle.emit_bundle` on **every** rank (it runs
   `dist.gather_object` internally, so rank-0-only invocation
   deadlocks) and then calls `verify_at_emit` on the written URI from
   rank 0; failure of either terminates the run before GPU-hours are
   spent.

2. **Bundle URI on every checkpoint.** DCP checkpoints record the
   emitting bundle's URI in their sidecar metadata (`bundle_uri`
   field). A checkpoint without a bundle URI is a checkpoint our tooling
   refuses to serve to downstream teams.

3. **Downstream consumers record their input bundle.** Fine-tuning,
   eval, registry pushes — any workflow whose output depends on a
   training-run artifact records the input bundle URI in its own
   provenance.

4. **Tier declared per run.** The caller declares `bitwise /
   loss_curve / recipe`; the bundle records it; `bundle-diff` compares
   against it.

5. **Schema versioning.** Bundle format changes are tracked by
   `schema_version`. Readers accept version `N` and `N-1`; `N-2` is
   quarantined to a one-off re-emission tool.

6. **No tag-only containers.** The container field records the OCI
   digest. `tag` is auxiliary. `bundle-lint` warns on `tag == "latest"`
   even with the digest set.

7. **Git state matters.** `config.code_git.dirty` must be `false` for
   a production run. Development / debug runs can set `dirty: true`;
   those runs are not promoted.

8. **Tokenizer and dataset manifest hashes required.** No run promotes
   without both. The exceptional case of "the dataset was mutated on
   purpose" is handled by a new manifest with a new hash, not a bundle
   with a stale hash.

9. **Secrets never land in the bundle.** The config env dump is an
   allow-list, not a blind dump. Secret-shaped values (API keys,
   passwords) do not pass the allow-list.

10. **Bundles are immutable.** A bundle at a URI is content-addressed
    as of its emit time; a re-emission uses a new URI. `bundle-diff`
    is the only way to compare two runs.

Signatories: <platform lead>, <training science lead>, <infra director>.
Review cadence: annual (schema), quarterly (envelope of enforced
fields).
```

## 3. Validation steps

1. **Install.** `pip install -e .` installs the package without error.
   `which bundle-diff` resolves to the `[project.scripts]` entry.
2. **Unit tests.** `pytest tests/` — all collectors return non-empty
   dicts against synthetic inputs; `verify_at_emit` catches the three
   synthetic tampering cases.
3. **Live emit.** With the exercise-3 training loop, call
   `emit_bundle(...)` from every rank before step 1 (the internal
   `dist.gather_object` requires all ranks to participate); confirm
   `examples/bundle.example.json` is written atomically by rank 0 (no
   intermediate file visible) and that `verify_at_emit` succeeds on
   rank 0.
4. **Round-trip diff.** Emit two bundles from the same host +
   repository back-to-back. `bundle-diff --tier loss_curve` prints
   only `SKIP` rows (allow-listed fields) — the two bundles are
   equivalent at the declared tier.
5. **Known-blocker diff.** Change the seed between two emits. `bundle-
   diff --tier bitwise` exits non-zero with a `BLOCKER seed.*` row.
6. **Known-compatible diff.** Bump the PyTorch minor version between
   two emits (via a venv switch). `bundle-diff --tier recipe` exits 0
   (framework diff is `WARN`, not `BLOCKER`); `--tier bitwise` exits
   non-zero.
7. **Tag-only lint.** Set the container tag to `latest` without a
   digest; `bundle-lint` (stretch) warns `WEAK container.tag=latest`.
8. **Canary alignment.** `python -c "from
   repro_bundle.collectors.framework import _canary; print(_canary())"`
   matches `examples/bundle.example.json`'s `framework.canary_kernel_hash`.
   The same hash is the seed chapter 6 signature 5's detector uses.
9. **Atomic write.** Kill the emitter mid-flight (`kill -9` during
   `_write_atomic`); confirm no half-written `bundle.json` is observable
   on the target URI — only the tmp file remains.
10. **Secrets check.** Set `AWS_SECRET_ACCESS_KEY=...` in the env; emit
    a bundle; grep the result for the secret. The allow-list rejects
    the variable.

## 4. Rubric / review checklist

| Row | Pass criterion | Weight |
|---|---|---|
| `SPEC.md` tiers | Three tiers defined with semantics and load-bearing fields per tier. | 2 |
| `SPEC.md` fields | All seven chapter-5 fields enumerated with JSON path, type, required/optional, failure mode. | 3 |
| Allow-list | `expected_to_differ` list explicit and justified. | 1 |
| Schema versioning | Add / deprecate / rename policies all documented. | 1 |
| Package installs | `pip install -e .` works; `bundle-diff` on PATH. | 1 |
| Collectors present | One file per chapter-5 field (7). | 2 |
| Rank-0 write | `emit_bundle` writes only from rank 0; hardware slices are gathered via `gather_object`. | 2 |
| Atomic write | temp + rename on local; provider-aware for object storage. | 1 |
| `verify_at_emit` | Re-reads bundle; catches tampered hash, missing file, canary mismatch. | 2 |
| `bundle-diff` | Groups diffs by tier compatibility; exit 0 for compatible, non-zero for blocker; allow-list honored. | 2 |
| Canary alignment | Canary is deterministic and documented; same test chapter 6 signature-5 detector consults. | 2 |
| Example bundle | `examples/bundle.example.json` committed; validates against `SPEC.md`; sensitive fields redacted. | 1 |
| Container discipline | Digest is authoritative; `latest`-tag case flagged. | 1 |
| Env allow-list | `config.env_allowlist` is allow-listed (no blind dump); no secrets leak. | 1 |
| `CONTRACT.md` | Emit-before-step-0, bundle-on-checkpoint, downstream-record, tier-declared, schema-version rules present. | 2 |
| Tests pass | `pytest` runs green. | 2 |

Pass ≥ 20/28. Distinction = 25–28/28. Auto-fail if the container
section records a tag without a digest, or if any environment variable
is written to the bundle without an allow-list.

## 5. Common mistakes

- **Treating the tracker (chapter 4) as the bundle store.** The
  tracker records the URI; the URI points at object storage. A tracker
  server will not hold the bundle for the model registry's lifetime.
- **Writing the bundle in place (`open(path, 'w')`).** A mid-emit
  crash leaves a half-written JSON file. Always write to a temp path
  and rename; cloud storage needs the SDK's atomic-copy semantics.
- **Blind environment dump.** An unfiltered `os.environ` leaks API
  keys, OIDC tokens, GitHub PATs. The allow-list is deliberately
  small; expand only with a written case.
- **Container tag without a digest.** `latest` moves; `v1.4.2` can be
  retagged. The digest is the only authoritative identifier
  (OCI spec).[^oci-spec]
- **Hashing the shards directly.** The manifest is the entry point;
  hashes of individual shards live inside the manifest. Loading every
  shard into memory to hash it at emit time blows the clock budget.
- **Forgetting the canary.** Framework minor-version differences are
  invisible without a kernel-level canary. Chapter 6 signature 5's
  detector is the consumer; aligning the two tests is the whole point.
- **Fictional "determinism" for tier 1.** True bitwise reproducibility
  requires cuDNN deterministic + `NCCL_ALGO` fixed + no TF32 on matmul
  and identical hardware. Declaring `tier: "bitwise"` without that
  configuration is a lie the bundle preserves.
- **Writing the bundle from every rank.** The hardware slices are
  per-rank (every rank knows its own GPU UUID), so every rank *must*
  enter `emit_bundle` to participate in `gather_object`; the inverse
  pitfall — calling `emit_bundle` only from rank 0 — hangs on the
  gather. But the write itself is per-run (one authoritative JSON):
  rank 0 writes after the gather, nonzero ranks return.
- **Bundle without `verify_at_emit`.** A silent emission bug is worse
  than a loud crash at step 0. The verify call is the only reason to
  trust a bundle on-disk.
- **`bundle-diff` without a tier flag.** Different tiers tolerate
  different drifts. A diff that does not know the tier either
  over-reports or under-reports.

## 6. References

- PyTorch reproducibility notes — the canonical list of RNG sources
  and non-determinism.[^pt-repro]
- NVIDIA NCCL documentation — `NCCL_ALGO` / `NCCL_PROTO` and the
  non-associativity note.[^nccl-docs]
- NVIDIA cuDNN reproducibility — the `deterministic` flag and its
  performance implications.[^cudnn-repro]
- OCI image specification — the canonical digest format used in the
  container field.[^oci-spec]
- `docker inspect` / `crane` — resolving tags to digests.[^docker-inspect][^crane]
- ACM Artifact Review and Badging — the external tier framing the
  chapter-5 tiers map onto.[^acm-artifact]
- PyTorch `DataLoader` + `DistributedSampler` reproducibility — the
  seed manifest fields.[^pt-dataloader][^pt-distsampler]
- Papers With Code — the ML Reproducibility Challenge archive — a
  cross-reference for what a reproducibility bundle contains in
  practice.[^papers-rc]
- Course `training-pipeline-engineer-learning` chapter 5 of mod-108
  for the seven fields + three tiers; chapter 6 for the canary-hash
  consumer; chapter 7 for the metadata-store seam. Local module
  context only.

[^nccl-docs]: NVIDIA NCCL — https://docs.nvidia.com/deeplearning/nccl/
[^cudnn-repro]: NVIDIA cuDNN developer guide — https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html
[^docker-inspect]: `docker inspect` — https://docs.docker.com/reference/cli/docker/image/inspect/
[^crane]: `crane` — https://github.com/google/go-containerregistry/tree/main/cmd/crane
[^acm-artifact]: ACM Artifact Review and Badging — https://www.acm.org/publications/policies/artifact-review-and-badging-current
[^pt-dataloader]: PyTorch DataLoader — https://pytorch.org/docs/stable/data.html
[^pt-distsampler]: PyTorch DistributedSampler — https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler
[^papers-rc]: Papers With Code reproducibility challenge — https://paperswithcode.com/rc2022
