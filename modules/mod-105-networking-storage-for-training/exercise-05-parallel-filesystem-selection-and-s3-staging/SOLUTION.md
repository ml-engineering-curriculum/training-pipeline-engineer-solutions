# exercise-05 — Parallel Filesystem Selection and S3 Staging — Solution

A selection-and-architecture exercise. Given a training workload and a
long-term dataset archive in object storage, the learner must (a) pick a
parallel filesystem for the hot training tier, and (b) design the
staging pipeline that moves data from S3-compatible object storage into
that tier (and checkpoints back out).

The deliverable is a short design document: two sections of trade-off
analysis (filesystem choice, staging topology) plus the resulting
architecture diagram and operational runbook sketch.

This is a **design** exercise. The solution below gives the structured
comparison, a worked recommendation, and the specific validation and
rubric points. All factual claims about each filesystem or object-store
client are tied to the respective project's official documentation.

---

## 1. Solution overview

The hot training tier and the archival tier have **different jobs** and
should be analysed separately:

1. **Hot training tier.** The parallel filesystem (or
   object-storage-with-cache) that every training rank reads from and
   writes checkpoints to during the job. Must sustain the bandwidth
   budget from exercise-04, under concurrent access by every rank, with
   predictable tail latency.
2. **Cold archival tier.** Object storage — Amazon S3 or an S3-compatible
   system (Cloudian, MinIO, OCI object storage, Ceph RGW) — that owns
   the *authoritative* copy of the dataset and the long-tail retention
   of checkpoints. Optimised for durability and cost, not latency.

The staging pipeline is the bridge between the two. The reference answer
distinguishes four staging patterns, each appropriate to a different
scale, and names the failure mode of each.

Candidate hot tiers, in categories that the learner should be able to
discuss without vendor affiliation:

- **Open-source parallel filesystems** — Lustre,[^lustre] IBM Spectrum
  Scale / GPFS (commercial, widely deployed),[^gpfs] Ceph (CephFS and
  RADOS) for cases where the same cluster owns both hot and object
  tiers,[^ceph] BeeGFS (ThinkParQ).[^beegfs]
- **AI-era parallel / scale-out filesystems** — WekaFS,[^weka] VAST
  Data,[^vast] DDN EXAScaler / Infinia,[^ddn] Intel / HPE DAOS (now
  Argonne-led).[^daos]
- **Object-storage with caching client** — Mountpoint for Amazon S3
  (mountpoint-s3),[^mp-s3] s3fs (FUSE),[^s3fs] alluxio for distributed
  caching,[^alluxio] or AWS FSx for Lustre linked to an S3
  bucket.[^fsx-lustre]

The exercise does not ask the learner to pick a single "best" product —
it asks them to **classify the candidates by how they handle the
training workload** and then pick one.

---

## 2. Implementation

### 2.1 Requirements the hot tier must meet

Pull from exercise-04's budget and from the job's operational SLO:

| Requirement | Why it matters | How to measure |
|---|---|---|
| Aggregate read bandwidth | Must exceed the exercise-04 `R_read` target under full concurrency | `fio` read workload from every rank; measure sustained GB/s |
| Aggregate write bandwidth | Must exceed `R_write` so the checkpoint window is held | `fio` write workload from every rank; measure sustained GB/s |
| Per-rank tail latency | Decides whether the slowest rank stalls the step | Sampled per-op latency at P99; stable at full load |
| GPUDirect Storage support | If exercise-04's decision was "GDS required" | Vendor documents a supported `cuFile` client[^gds-overview] |
| POSIX semantics | Many training frameworks assume POSIX (fsync, rename-atomic, O_DIRECT) | Vendor claims POSIX; `pjdfstest` or equivalent to validate |
| Snapshots / consistent read | Needed when checkpoints are backed up out-of-band | Vendor documentation |
| Metadata scale | How many files the hot tier must hold in cache | File count per the dataset layout |
| Operational cost | Headcount to run it; licence; failure drill cadence | Qualitative — document it |

Record the numeric targets *before* opening any vendor datasheet. A
recommendation that was tuned to the numbers on the datasheet instead
of to the workload is the classic failure.

### 2.2 Classify the candidates

The learner should fill in a table like the following. The columns are
*capabilities*, not *scores* — they describe the axes along which the
candidates differ.

| Candidate | POSIX | GDS path | Snapshots | Typical deployment model | Primary trade-off |
|---|---|---|---|---|---|
| Lustre (open source) | Yes | Yes (community cuFile driver on recent releases)[^gds-overview] | Yes (snapshots on ZFS OST backend) | Self-managed MDS + OSS + client; or managed (FSx, Cray ClusterStor, DDN) | Battle-tested, high aggregate BW; metadata (small-file) is the operational scar tissue |
| GPFS / Spectrum Scale | Yes | Yes[^gds-overview] | Yes | Commercial; licence + support | Rich features; licence and vendor dependence |
| WekaFS | Yes | Yes[^gds-overview] | Yes | Commercial scale-out | High single-stream + metadata performance; licence cost |
| VAST Data | Yes | Yes[^gds-overview] | Yes | Commercial disaggregated flash | High throughput, flash economics; vendor appliance |
| DDN EXAScaler | Yes (Lustre underneath) | Yes[^gds-overview] | Yes | Commercial Lustre appliance | Preintegrated Lustre with vendor support |
| DAOS | Yes (via `dfuse`)[^daos] | Yes[^gds-overview] | Yes | Open-source but operationally new | Tail latency is excellent; small operational community |
| CephFS | Yes | No first-party GDS path (as of writing) | Yes | Open source, same cluster can serve object | Convenience when you already run Ceph; throughput ceiling lower than dedicated parallel FS |
| BeeGFS | Yes | No first-party GDS claim (verify version) | Yes | Open source; commercial support available | Simpler to stand up than Lustre; smaller ecosystem |
| AWS FSx for Lustre (S3-linked) | Yes | Not GDS-first; data-repository linkage to S3 is the point[^fsx-lustre] | S3 is the backing store | Managed service linked to S3 | Pay-per-use; staging is implicit in the service |
| Mountpoint for Amazon S3 | Partial — a restricted POSIX subset[^mp-s3-semantics] | No GDS path | N/A (object semantics) | FUSE client reading directly from S3 | Direct S3 reads; **cannot** do arbitrary POSIX writes — read-heavy only |

> Confirm the GDS support column against the current NVIDIA GPUDirect
> Storage *Supported Filesystems* list before quoting in the design
> doc; this column changes release-to-release.[^gds-overview]

### 2.3 The four staging patterns

This is the central idea of the exercise. The S3 archive and the hot
tier must be bridged somehow; pick one of these four patterns, and
*only* one at the start:

**Pattern A — Pre-stage (copy into the hot tier before the job).**

The dataset is copied (once) from S3 into the hot parallel filesystem
with `s5cmd` / `aws s3 sync` / dataset-specific tooling.[^s5cmd] The
training job reads only from the hot tier. Upside: data path is
simple, predictable, and the fastest the hot tier can go. Downside:
you pay for the dataset's full size in the hot tier even for shards
the job does not touch.

**When it fits.** Fixed dataset, repeated-run experimentation,
dataset << hot-tier capacity.

**Pattern B — On-demand fetch with hot-tier cache.**

The hot tier is a *cache* over the S3 bucket; the first read of a
shard pulls it from S3 and stores it on the hot tier, subsequent reads
hit the cache. FSx-for-Lustre's data-repository linkage and WekaFS /
VAST S3-sync features are productised versions of this.[^fsx-lustre]
Alluxio is the open-source cache layer.[^alluxio] Upside: pay only for
the working set; horizon-scanning jobs do not need to pre-stage
petabytes. Downside: first-read tail latency is S3-grade, not
hot-tier-grade; cache warmth is a state the operator has to reason
about.

**When it fits.** Dataset much larger than the hot tier; jobs touch
subsets; the first epoch is acceptable to be slower.

**Pattern C — Direct object read (`mountpoint-s3` or S3 APIs from the
loader).**

The training loader reads S3 directly, either via `mountpoint-s3`
(POSIX-ish read path)[^mp-s3] or using an S3 client from inside the
data-loading library (webdataset, DALI readers, etc.).[^dali] Upside:
no hot-tier staging cost; only cost is the per-GB object fetch.
Downside: throughput per rank is bounded by the S3 API (and your
egress path), tail latency is object-store-grade, and `mountpoint-s3`
is deliberately **not a full POSIX filesystem** — writes and arbitrary
mutation are not supported, so checkpoints cannot write to the same
mount.[^mp-s3-semantics]

**When it fits.** Massive, mostly-sequential-read workloads
(pre-training on web-scale tokenised data) where every rank's loader
is coded against the restricted semantics.

**Pattern D — Hybrid (read from object, write to parallel FS).**

Reads go via Pattern B or C; checkpoint writes go to a small,
dedicated parallel filesystem tier sized to meet exercise-04's
`R_write` budget. Upside: lets you use object storage for the big
read side while still meeting the write-window SLO. Downside: two
storage systems to operate; checkpoint-to-S3 lifecycle has to be
explicit.

**When it fits.** The common AI pretraining shape — enormous read
set + moderate checkpoint write + long-term S3 retention. This is
the reference recommendation for most LLM-pretraining budgets.

### 2.4 Worked recommendation (template)

Fill in the design doc with something of this shape, with the chosen
pattern and filesystem named explicitly:

```
# Hot tier and staging for <workload>

Workload: <model>, <N_gpu>×<GPU>, <R_read> read, <R_write> write
          (numbers from exercise-04).

Recommendation.
  - Hot tier:     <Lustre | GPFS | WekaFS | VAST | DAOS | ...>
                  sized to <N_hot> TB at <provisioned R_write> GB/s.
                  GDS: <required? yes/no (from exercise-04)>.
  - Staging:      Pattern <A | B | C | D>, with S3 as cold tier.
  - Checkpoints:  Written to <hot tier>; lifecycle-policied to S3 after
                  <N> hours.

Why this pair.
  1. Read budget R_read = <X> GB/s. <chosen FS> datasheet claims
     <Y> GB/s on the planned node count; fio sweep confirmed.
  2. Write budget R_write = <X> GB/s for 60 s. <chosen FS> sustains
     this for the configured tier size.
  3. Staging pattern <P> matches dataset size <D> TB relative to
     hot-tier capacity.
  4. GDS <engaged | not engaged> consistent with the exercise-04
     decision.

Failure modes we accept.
  - <e.g. "First-epoch tail latency is S3-grade; we warm the cache
    ahead of production runs.">
  - <e.g. "If the hot tier loses its MDS, the staging job has to
    re-run; tolerated because dataset is immutable in S3.">

Next-six-months watch items.
  - GDS supported-filesystems matrix; re-verify at every FS upgrade.
  - PFC / congestion-control change on the underlay (see exercise-03).
  - S3 egress cost vs hot-tier TCO at <planned> job cadence.
```

### 2.5 Checkpoint lifecycle

Spell this out explicitly in the design:

- Checkpoints land on the hot tier (fast write).
- An asynchronous process (lifecycle job, or the training framework's
  own uploader[^dcp-async]) copies retained checkpoints to S3.
- S3 object lock / retention protects the archival copy from accidental
  deletion.
- Restore path: `s5cmd cp` back to the hot tier, then job starts.

Explicitly out of scope for the staging pipeline but worth naming:
checkpoint *integrity* (a hash in the manifest, verified on restore).
The security-adjacent anchors (NIST AI RMF, OWASP ML Top 10, MITRE
ATLAS) all treat training-artefact tampering as in-scope, so the
runbook should at least call out where the integrity check lives.

### 2.6 One-day stand-up vs. multi-month build

If the team has to pick *this week*, Pattern D on a managed hot tier
(FSx for Lustre, or a vendor appliance) is the shortest path:

- Managed service means no filesystem operator headcount day one.
- S3-linked data repository handles pattern-B behaviour out of the box.
- Checkpoints still have to be sized explicitly.

Over a 3–6 month build, revisit:

- Is the managed tier cost-competitive at your utilisation?
- Does your workload pin on metadata (small files) in a way that
  argues for a different filesystem class?
- Is the GDS path actually paying off in the measurement from
  exercise-04?

Document the "will we revisit" criteria in the design so a future
operator can tell a sunk-cost decision from a current one.

---

## 3. Validation steps

1. **Run `fio` concurrently from every rank** against the proposed
   hot tier with the write workload from exercise-04. Must sustain
   `R_write` for the full window; measure the drop-off tail.[^fio]
2. **Run a representative data-loader sweep** reading from the
   proposed staging pattern. For Pattern B/C/D, include a cold-cache
   first-epoch run and a warm-cache second-epoch run; report both.
3. **Verify POSIX semantics** if the framework depends on them.
   `rename`-atomicity and `fsync` behavior differ across filesystems;
   on `mountpoint-s3` they are explicitly restricted.[^mp-s3-semantics]
4. **Confirm GDS end-to-end**, if the budget requires it: `gdsio` from
   each client to confirm the `cuFile` path hits sustained bandwidth
   and does not silently fall back.[^gds-overview]
5. **Rehearse the checkpoint restore.** Pull a recent checkpoint from
   S3, restore it to the hot tier, and bring the job up. Time this. The
   number must be below the restart budget from exercise-04.
6. **Rehearse a partial outage.** What happens when (a) one MDS fails,
   (b) the staging job fails mid-copy, (c) an S3 region becomes
   degraded? The runbook must have an entry for each.
7. **Pin versions.** Filesystem client, kernel, OFED, CUDA, framework.
   File-system behaviour changes between releases.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Requirements first | Picks an FS before writing requirements | Requirements derived from exercise-04 budget | Includes tail latency + metadata scale + POSIX needs |
| Candidate classification | One row per vendor, "faster is better" | Capability table with POSIX, GDS, snapshots, deployment model | Also names the operational trade-off per candidate |
| Staging pattern chosen | "We'll figure out S3 integration later" | One of the four patterns named with its failure mode | Hybrid rationale shows how read and write sides map to different patterns |
| Checkpoint lifecycle | Omitted | Hot-tier → S3 retention named | Also includes integrity / tamper-evidence hook |
| Validation plan | Datasheet quoted as proof | `fio` / `gdsio` plan plus cold vs warm sweep | Includes failure-mode rehearsals |
| Honesty | Buries the limitations | Documents accepted failure modes | Lists what would make us change the recommendation |

Pass bar: ≥ 8 / 12, no 0 in "Staging pattern chosen" or "Validation plan".

---

## 5. Common mistakes

- **Picking the parallel filesystem before writing the requirements.**
  The requirements come from exercise-04. A design that reverses the
  order is picking by vibe.
- **Assuming `mountpoint-s3` is a POSIX filesystem.** It is explicitly
  a read-heavy, limited-write FUSE client with documented restrictions
  on random writes, link/unlink/rename semantics, and permissions.
  Training frameworks that assume POSIX fsync/rename will silently
  break.[^mp-s3-semantics]
- **Ignoring the dataset's small-file story.** Many pretraining
  datasets are shards of millions-to-billions of small files; metadata
  throughput and the FS's inode / directory layout matter as much as
  streaming bandwidth. The exercise's capability table must have a
  "metadata scale" row.
- **Treating "S3 is cheap" as a design conclusion.** S3 storage cost
  is the headline; the bill is often the egress and per-request cost.
  The design must name the expected request volume and transfer cost
  at steady state.
- **Mixing patterns A and D without naming it.** If you stage into the
  hot tier *and* also read from S3 at job time, you have two caches,
  two correctness surfaces, and two things to debug when reads are
  slow. Pick one; name it.
- **Forgetting the checkpoint upload.** The design often stops at "write
  to hot tier." The checkpoint only becomes durable when it is in S3.
  The lifecycle policy and SLA for that copy belong in the design.
- **No failure-mode rehearsal.** A hot tier that has never had its MDS
  failed over in a drill will fail it over in production, at the worst
  possible time.
- **Vendor-washing the recommendation.** "WekaFS because fast" is not
  a recommendation. "WekaFS because the workload demands X GB/s at Y
  tail latency, which the datasheet and our `fio` sweep confirm" is.

---

## 6. References

Primary — parallel filesystems:

- Lustre — <https://www.lustre.org/>
- IBM Spectrum Scale (GPFS) — <https://www.ibm.com/docs/en/storage-scale>
- Ceph (CephFS, RADOS) — <https://docs.ceph.com/>
- BeeGFS (ThinkParQ) — <https://doc.beegfs.io/>
- DAOS — <https://docs.daos.io/>
- WekaIO (WekaFS) — <https://docs.weka.io/>
- VAST Data — <https://www.vastdata.com/documentation/>
- DDN EXAScaler / Infinia — <https://www.ddn.com/products/>

Primary — object storage and S3 clients:

- Amazon S3 User Guide — <https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html>
- Mountpoint for Amazon S3 (`mountpoint-s3`) — <https://github.com/awslabs/mountpoint-s3>
- Mountpoint for Amazon S3 — semantics and limitations — <https://github.com/awslabs/mountpoint-s3/blob/main/doc/SEMANTICS.md>
- `s3fs-fuse` — <https://github.com/s3fs-fuse/s3fs-fuse>
- Alluxio — <https://docs.alluxio.io/>
- AWS FSx for Lustre — <https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html>
- `s5cmd` — <https://github.com/peak/s5cmd>

Primary — GPU-side storage path:

- NVIDIA GPUDirect Storage Overview — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>
- NVIDIA DALI readers (incl. S3 reader, LMDB, webdataset) — <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html>
- PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>

Benchmarks:

- `fio` — <https://fio.readthedocs.io/en/latest/>
- `gdsio` (ships with NVIDIA GPUDirect Storage) — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>

Governance / risk anchors to cite in the design doc's risk section:

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (Dataset provenance and checkpoint integrity are `Govern` and
  `Manage` surfaces; the staging pipeline is where they get
  implemented.)
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (A shared hot tier that any tenant can write to is a data-poisoning
  surface; the design must name the access-control story.)
- MITRE ATLAS — <https://atlas.mitre.org/>
  (Training-data and model-file tampering are attacker techniques;
  object lock / retention on the S3 side and integrity hashing in the
  checkpoint path are the controls.)

[^lustre]: Lustre — <https://www.lustre.org/>
[^gpfs]: IBM Spectrum Scale (GPFS) — <https://www.ibm.com/docs/en/storage-scale>
[^ceph]: Ceph — <https://docs.ceph.com/>
[^beegfs]: BeeGFS — <https://doc.beegfs.io/>
[^weka]: WekaIO — <https://docs.weka.io/>
[^vast]: VAST Data documentation — <https://www.vastdata.com/documentation/>
[^ddn]: DDN products — <https://www.ddn.com/products/>
[^daos]: DAOS documentation — <https://docs.daos.io/>
[^mp-s3]: Mountpoint for Amazon S3 — <https://github.com/awslabs/mountpoint-s3>
[^mp-s3-semantics]: Mountpoint for Amazon S3 — semantics — <https://github.com/awslabs/mountpoint-s3/blob/main/doc/SEMANTICS.md>
[^s3fs]: `s3fs-fuse` — <https://github.com/s3fs-fuse/s3fs-fuse>
[^alluxio]: Alluxio — <https://docs.alluxio.io/>
[^fsx-lustre]: AWS FSx for Lustre — <https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html>
[^s5cmd]: `s5cmd` — <https://github.com/peak/s5cmd>
[^gds-overview]: NVIDIA GPUDirect Storage Overview — <https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>
[^dcp-async]: PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>
[^dali]: NVIDIA DALI — <https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html>
[^fio]: `fio` — <https://fio.readthedocs.io/en/latest/>
