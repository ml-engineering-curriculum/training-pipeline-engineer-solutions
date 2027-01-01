# Exercise 04 — A Staging Layer Sized to Per-Step Compute

Reference solution for a **design + sizing** exercise: given a training job's
per-step compute budget, size a staging layer that sits between an object
store (S3-class) and the compute nodes so that the GPUs never wait on the
object store. The worked example uses an FSx-for-Lustre-style parallel
filesystem as the staging tier; the math applies to any POSIX-visible cache
sitting in front of S3.

The deliverable is a sizing worksheet, a cache-admission/eviction policy,
and a prefetch recipe tied to the loader. The point is to produce a staging
layer where "did we buy enough cache" is answered by a number before the
training run, not after it.

---

## 1. Solution overview

A staging layer has one job: keep the next N batches resident on fast local
storage before the training loop asks for them. Three numbers drive the
design:

- **Per-step compute budget (Tstep)** — how long one optimizer step takes
  on the training topology.
- **Per-step bytes (Bstep)** — how many bytes the loader must deliver per
  step to feed all ranks.
- **Prefetch depth (D)** — how many steps ahead the staging layer tries to
  stay.

From these you derive the **staging bandwidth** and **staging capacity**
you must provision. The two common mistakes are provisioning capacity
without bandwidth (cache is big enough, but still slower than the step)
and provisioning bandwidth without capacity (cache is fast, but churn is
so high that half of every epoch is re-downloaded).

This solution gives:

1. The sizing math and a worked example.
2. Prefetch/cache-admission/eviction choices with their trade-offs.
3. A decision rubric for the three canonical topology regimes.
4. Validation steps that convert the design into measurable claims.

> Scope note: this exercise does not pick a specific vendor. It specifies
> a tier ("parallel filesystem fronting an object store") and treats
> FSx-for-Lustre or an on-prem Lustre/WEKA/VAST deployment as the worked
> example. The sizing math is vendor-neutral.

---

## 2. Worked answer / implementation

### 2.1 The sizing identity

Let:

- `Tstep` = training step wall time (seconds)
- `Bstep` = bytes consumed by the loader per step, summed over ranks on
  the node (bytes)
- `N` = number of nodes sharing one staging mount
- `D` = prefetch depth (steps of lookahead)

Two inequalities must hold. Capacity:

```
  Staging_capacity  ≥  D · Bstep · N
```

Bandwidth (sustained read from the staging mount):

```
  Staging_read_BW   ≥  Bstep · N / Tstep
```

The staging mount's write bandwidth (its fill rate from S3) must also match
the drain:

```
  S3_to_staging_BW  ≥  Bstep · N / Tstep
```

If the three inequalities hold *simultaneously*, the GPUs cannot stall on
IO. If any one fails, pick the stressed term and fix it:

- Capacity fails → shrink `D`, or buy more cache, or use a smaller
  working-set (shuffle more aggressively so you don't need as much
  resident).
- Read bandwidth fails → shard the mount across more OSTs / storage
  servers, or add more clients, or move to a tier with higher sustained
  read.
- Fill bandwidth fails → use more parallel S3 connections per node,
  increase part size, or use S3-side acceleration (Transfer Acceleration,
  byte-range prefetch). Verify against S3 per-prefix throughput
  guidance. [^s3-performance]

### 2.2 Worked example — 8-node × 8-GPU dense pretraining

Assume:

- Model: ~7B dense transformer, bf16, FSDP2
- `Tstep` = **0.8 s/step** (measured with synthetic data in Exercise 01)
- Per-GPU micro-batch: 4 sequences × 4096 tokens × 2 bytes (uint16 token
  id pack) × 1.1 overhead (attention mask + metadata) = **≈ 36 KB per
  sample** on the wire; one micro-batch ≈ 144 KB, so one node at 8 GPUs ≈
  **1.15 MB/step**
- Dataset encoding: **≈ 250 KB/sample** uncompressed JPEG + text multimodal
  (worked example for a more stressful case); one micro-batch ≈ 8 MB; one
  node ≈ **64 MB/step**. We'll use this larger number because it's where
  the design starts to bite.
- Nodes sharing one staging mount: `N = 8`

Per-cluster per-step bytes: `Bstep · N = 64 MB · 8 = 512 MB/step`.

Required staging *read* bandwidth:

```
  512 MB / 0.8 s  =  640 MB/s        per-cluster read from staging
```

A single FSx-for-Lustre file system can be provisioned at 125–1000 MB/s of
read throughput per TiB of capacity depending on tier; the official FSx for
Lustre quickstart and the product's capacity/throughput mapping are
authoritative here. [^fsx-lustre-perf] For a 640 MB/s read requirement, a
modest ≥ 8 TiB cache at the 125 MB/s-per-TiB tier is sufficient on
bandwidth alone.

Capacity, with a prefetch depth of 100 steps (≈ 80 s of lookahead):

```
  100 steps · 512 MB/step  =  51.2 GB  (one-epoch working set, trivially fits)
```

The *dataset* is bigger than this, but the *working set resident at any
instant* is bounded by `D · Bstep · N`; the extra capacity lets you absorb
S3 latency spikes and keeps multiple epochs' worth of shuffle candidates
resident.

Required S3 → staging fill bandwidth also 640 MB/s; S3's per-prefix limit
starts at ~5,500 GET/s per prefix, so with a per-request size of ~8 MB the
fill is prefix-safe. [^s3-performance]

The design passes all three inequalities at 8 TiB × 125 MB/s/TiB, which is
the smallest FSx tier that works for this workload.

### 2.3 Prefetch strategy

With sizing done, the loader needs a prefetch that keeps the cache ≈ D
steps ahead:

| Choice | Behaviour | When to pick |
|---|---|---|
| **Pre-fetch all shards for the next epoch in parallel at epoch start** | Simple. One burst per epoch; the mount is idle the rest of the time. | Datasets that fit the cache many times over; fast epochs. |
| **Rolling prefetch of `D` shards ahead of the current cursor** | Steady-state IO; the mount is close to fully utilized. | Typical. Pairs well with WebDataset's `DataPipeline` and Streaming's `predownload`. |
| **Co-ordinated prefetch across nodes (rank-aware)** | Each node only pulls the shards *its* ranks will read, using the shard partition from `split_by_node`. | Large clusters where redundant fetches waste S3 budget. |

For the worked example, **rolling prefetch** at `D = 100` steps is the
starting point. Streaming's `predownload` knob implements this directly for
MDS shards; for WebDataset, a tiny background thread per rank pulling the
next 8 shards is enough, co-ordinated by the shard list from
`split_by_node`.

### 2.4 Cache admission and eviction

A staging cache must answer three questions:

1. **Admission** — what gets pulled from S3? For training, the admission
   set is the shard list for the current and next few epochs; no other
   writes should land on the cache. This is a per-job constraint, not a
   generic LRU.
2. **Eviction** — what gets dropped when capacity is close to the limit?
   LRU by shard, respecting the current epoch's read cursor. Shards still
   in the upcoming `D` window are **pinned** and never evicted.
3. **Validation** — how does the cache know a shard is still good? Per-
   shard content hash recorded at write time (Exercise 02 and Exercise 03
   both produce these); the staging layer verifies on first read. This is
   the control that satisfies OWASP ML02 for the staging tier.

Streaming's `StreamingDataset` implements admission + eviction natively via
`local`, `cache_limit`, and `predownload`; the staging layer underneath
simply needs to be able to serve shard reads at the bandwidth derived in
§2.1. For WebDataset, the `pipe:aws s3 cp` form streams directly from S3
with no on-node cache; to introduce a staging tier, point the pipe at the
staging mount instead:

```
pipe: cp /mnt/lustre/dataset/shard-{000000..000999}.tar -
```

…and run a sidecar loader that pulls shards from S3 into `/mnt/lustre`
ahead of the training cursor.

### 2.5 Three regime recipes

The same math produces different answers at different scales. These are
the three canonical regimes:

| Regime | Topology | Dominant knob | Cache recipe |
|---|---|---|---|
| Single node | 1 × 8 GPU | `Tstep`, local NVMe BW | Local SSD cache, no parallel FS needed. Streaming's `local=` on fast NVMe is enough. |
| Small cluster | 2–32 nodes | Staging-mount BW, S3 prefix limits | FSx/Lustre or WEKA mount at a tier that satisfies `Bstep · N / Tstep`. Rolling prefetch. |
| Large cluster | 32–1024 nodes | S3 per-prefix limits, mount sharding | Multi-mount (one FS per rack / per S3 prefix), hierarchical prefetch, explicit shard-list partitioning across mounts. |

The exercise's worked example sits in the "small cluster" regime; a
complete answer names which regime the student is in and justifies the
mount sizing inside that regime.

### 2.6 A reference design document

The deliverable is a short written artefact that fills in the following
fields. Reviewer-grade answers include all cells.

```
# Staging-layer sizing for <project>

## Inputs
- Tstep           : <seconds/step> (source: Exercise-01 synthetic baseline on <date>)
- Bstep per node  : <MB/step>      (source: dataloader instrumentation, <N> workers)
- Nodes N         : <count>
- Prefetch depth D: <steps>        (justified by expected S3 tail latency)

## Derived requirements
- Working set     : D · Bstep · N  = <GB>
- Read BW         : Bstep · N / Tstep = <MB/s>
- Fill BW         : same as Read BW   = <MB/s>

## Chosen tier
- Mount product   : <FSx for Lustre / WEKA / ...>
- Capacity        : <TiB>   (headroom factor <x>)
- Throughput tier : <MB/s per TiB>
- Expected BW     : <MB/s>  (≥ required)
- S3 prefix plan  : <one prefix / N prefixes, sharded by shard id hash>

## Policies
- Admission       : <per-job shard list>
- Eviction        : <LRU respecting D-pin>
- Validation      : <per-shard sha1 verified on first read>

## Known risks
- <S3 tail latency, hot shard, cross-AZ egress cost, …>
```

The rubric below scores a submission against this template.

---

## 3. Validation steps

1. **Confirm the per-step budget.** Report `Tstep` from a synthetic-data run
   (not a real-data run); use Exercise 01's measurement.
2. **Confirm the per-step bytes.** Add dataloader instrumentation that
   records bytes-per-batch over the first 500 steady-state steps and report
   the mean.
3. **Measure staging read BW.** `dd` or `fio` from the mount with a
   realistic block size and parallelism matching `num_workers`; compare
   against §2.1.
4. **Measure fill BW.** Issue a burst of parallel S3 `GetObject` calls at
   the per-request size the loader uses; compare against §2.1.
5. **Prefetch depth sanity.** Instrument the loader so that for each step,
   you log `cache_hit`, `cache_fill_in_progress`, and `cache_miss`. Over
   1000 steady-state steps, `cache_miss` must be `0`. Any non-zero misses
   mean `D` is too small or the fill BW is below budget.
6. **Capacity ceiling.** Set `cache_limit` to the sized working-set
   capacity and run a short soak; log high-water-mark usage and confirm
   no eviction thrash in the LRU hot set.
7. **Reproducibility of the design.** The sizing worksheet (§2.6) must
   round-trip: given only the inputs, a second person can re-derive the
   derived requirements.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Inputs pinned | `Tstep` or `Bstep` guessed | Both inputs measured, source cited | Inputs include tail-latency distribution, not just mean |
| Math | One inequality out of three computed | All three (capacity, read BW, fill BW) computed with units shown | Author shows the breaking point ("at what N does the mount saturate?") |
| Tier choice | Tier chosen by brand preference | Tier mapped to the required BW via a published spec | Author names the cheaper tier that *also* works, and why they picked the more expensive one |
| Prefetch | No prefetch, or "the loader handles it" | Explicit rolling or epoch-start prefetch, `D` justified | Co-ordinated prefetch across nodes |
| Admission / eviction | Generic LRU inherited from the FS | Per-job admission + pinned `D` window | Hash-verified on admission (OWASP ML02 control cited) |
| Risks | No risk section | S3 tail latency + hot-shard risks named | Named risks mapped to NIST AI RMF `Manage` actions |
| Reproducibility | Numbers not reproducible | Worksheet template filled in | Second-reader re-derives the design from inputs |

Pass bar: ≥ 10 / 14, with no 0 in "Math" or "Reproducibility".

---

## 5. Common mistakes

- **Sizing on capacity alone.** "The dataset is 10 TB so we bought a 12 TB
  cache" ignores bandwidth and fill rate; the cache will still starve the
  GPUs if either is below the step budget.
- **Treating S3 as infinitely fast.** S3 has per-prefix request-rate
  ceilings; a single prefix can serve many thousands of GETs/s, but a
  single shard-list laid out under one prefix will hit the ceiling long
  before a real cluster does. Use multiple prefixes or scale the prefix
  according to [S3 performance guidance][s3-perf]. [^s3-performance]
- **Ignoring tail latency.** Mean S3 GET latency and p99 differ by an order
  of magnitude. Prefetch depth `D` must absorb p99, not mean.
- **Confusing `Bstep` with disk bytes.** `Bstep` is bytes delivered to the
  loader *per step*; the on-disk shard size is larger because it includes
  samples that will be read in future steps. Do not conflate.
- **Hand-tuning the mount without instrumentation.** `fio` and a synthetic
  burst of S3 GETs are the correct measurement tools; eyeballing
  `nvidia-smi` is not.
- **Pinning the wrong value as `Tstep`.** `Tstep` is the steady-state step
  time with synthetic data — not with the current (possibly slow) loader.
  Using the current, slow value turns the design into a tautology.
- **Letting the cache serve as scratch disk.** If the cache mount is also
  used for checkpoint writes, you have two workloads contending for the
  same bandwidth. Keep them on separate mounts (or at least separate
  FSx targets).
- **No hash verification on admission.** Without it, a corrupted or
  tampered shard reaches the training loop and silently poisons the run.
  This is a direct OWASP ML02 control.

---

## 6. References

Primary — storage and object-store docs:

- Amazon S3 performance guidelines (request rates, prefixes, byte-range
  fetches): <https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html>
- Amazon FSx for Lustre — performance and capacity/throughput tiers:
  <https://docs.aws.amazon.com/fsx/latest/LustreGuide/performance.html>
- Amazon FSx for Lustre user guide (overview): <https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html>

Loader-side docs (for the prefetch knobs referenced in §2.3):

- MosaicML Streaming — `predownload`, `cache_limit`, `local`/`remote`:
  <https://docs.mosaicml.com/projects/streaming/en/stable/getting_started/dataset_format.html>
- WebDataset — `pipe:` URL semantics and multinode shard splitting:
  <http://web.archive.org/web/20240214233425/http://web.archive.org/web/20240214233425/https://webdataset.github.io/webdataset/multinode/>

Governance anchors:

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (the `Manage` function covers staging-tier failure modes — S3 outage,
  hot-shard, cache thrash — as governed risks rather than ad-hoc
  operations issues).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (ML02 Data Poisoning — per-shard hash verification at cache admission
  is the direct control).
- MITRE ATLAS — <https://atlas.mitre.org/>
  (ML supply-chain techniques at the data-staging boundary).

Version note: FSx-for-Lustre throughput tiers and the S3 per-prefix request
rate have changed over time. Pin the exact numbers from the AWS docs as of
the design date, not from a cached copy of this file.

[s3-perf]: https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html

[^s3-performance]: AWS S3 — Best practices for request rates and prefixes — <https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html>
[^fsx-lustre-perf]: AWS FSx for Lustre — Performance — <https://docs.aws.amazon.com/fsx/latest/LustreGuide/performance.html>
