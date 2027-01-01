# Exercise 05 — Data-Pipeline Failure-Mode Drills

Reference solution for a **design-and-drill** exercise: enumerate the
failure modes a training-scale data pipeline is actually exposed to, build
a short runbook per failure, and execute each one as a game-day drill with
a measured recovery time. The output is a runbook, not a one-off fix.

The pipeline under test is the stack produced by Exercises 01–04: a tar-
or MDS-shard dataset sitting in S3, fronted by a staging mount, fed
through a streaming loader into an FSDP-style training job. The drills are
written against that stack but the template transfers.

---

## 1. Solution overview

Pipeline failures fall into five categories; every drill in this exercise
targets one of them:

1. **Data integrity** — a shard was corrupted, truncated, or tampered with
   between write and read.
2. **Data availability** — the object store, staging mount, or network to
   either of them is degraded or unavailable.
3. **Loader state** — the training-loop state (shuffle, cursor) drifts
   out of agreement with the dataset or with other ranks.
4. **Resource exhaustion** — tokenizer OOM, cache-mount full, S3
   throttling, dataloader worker pool exhausted.
5. **Silent correctness** — a change ships that shifts the sample
   distribution without an obvious error (new tokenizer version, wrong
   seed, mixed-in new shards).

A drill is one row of a runbook table containing: scenario, trigger, what
the operator sees, how to confirm it is the right failure (not a
look-alike), the recovery procedure, the recovery-time objective (RTO),
and the detection control (what should have paged first). An exercise
submission must include **all five drills** actually run end-to-end and
timed.

> Scope note: these drills are rehearsals, not security incident response.
> They touch the same stack as a real incident would but their purpose is
> operability measurement, not forensics. If a real incident shows up
> during a drill, stop the drill.

---

## 2. Worked answer / implementation

### 2.1 Drill 1 — Corrupted shard (integrity)

| Field | Value |
|---|---|
| Scenario | A shard in the training dataset is truncated or byte-flipped on disk. |
| Trigger | Pick a mid-epoch shard; truncate it at a random offset with `truncate -s <N> shard.mds.zstd`. |
| Observed | Loader worker throws a decode / hash-mismatch error; depending on handler setup, the whole DataLoader raises. |
| Confirm | Compare the shard's on-disk sha1 against the `index.json` entry (Exercise 02) or the sidecar manifest (Exercise 01). Mismatch confirms integrity failure. |
| Recovery | 1. Mark the shard as bad in the manifest. 2. Delete the bad copy from the staging mount (cache eviction). 3. Re-pull from S3; staging layer verifies hash on admission. 4. If S3 copy is also bad, restore from the write-time archive. |
| RTO (worked example) | **≤ 5 min** on a staging-mount cache; **≤ 30 min** including S3 re-pull if the cache is cold. |
| Detection control | Hash verification on cache admission (Exercise 04 §2.4) + loader-side hash check on read. |

**Loader hardening — what to ship before the drill.**

For WebDataset, set the handler so a bad shard is logged and skipped
rather than crashing:

```python
import webdataset as wds
ds = (wds.WebDataset(urls, handler=wds.warn_and_continue, ...)
        .shuffle(10_000)
        .decode(handler=wds.warn_and_continue)
        .to_tuple("jpg", "cls"))
```

For Streaming, enable `validate_hash` on the shard reader so the loader
compares the computed sha1 against `index.json` before yielding
samples. [^streaming-dataset-format]

### 2.2 Drill 2 — Staging-mount outage (availability)

| Field | Value |
|---|---|
| Scenario | The FSx / Lustre mount hangs (unresponsive) while a job is running. |
| Trigger | On a lab cluster, unmount the staging mount on one node; on prod, follow the provider's chaos-testing procedure (do **not** unmount prod blindly). |
| Observed | DataLoader workers on the affected node block on `read()`. GPU utilisation on that node drops to 0 %; other nodes may continue depending on FSDP comms pattern (some will eventually block in all-reduce waiting for the slow rank). |
| Confirm | `mount \| grep <path>` shows stale handle; `nvidia-smi` shows idle GPUs; FSDP collective timeouts in trainer logs. |
| Recovery | 1. Mark the node unhealthy in the launcher (SLURM / Kubernetes). 2. Let elastic torchrun / Kueue respawn or shrink the world. 3. On the replacement node, re-mount, verify, and resume from the last checkpoint (Exercise 02's `StreamingDataLoader.load_state_dict`). |
| RTO | **≤ 15 min** from first stall to resumed training, dominated by checkpoint load + warm-up. |
| Detection control | Per-node `nvidia-smi` utilisation alerting below a threshold for ≥ 60 s; FSDP collective timeout → launcher health probe. |

**What this drill proves.** Resume works at node-granularity, not just at
process-exit. The checkpoint cadence (Exercise 02 §2.5) must be short
enough that the "work lost" slice fits the RTO budget.

### 2.3 Drill 3 — Mid-epoch restart (loader state)

| Field | Value |
|---|---|
| Scenario | The training process on a rank dies mid-epoch and restarts. |
| Trigger | `kill -9` the Python process on one rank at a random step. |
| Observed | Launcher restarts the process. The next loss value should be contiguous with the pre-crash curve. |
| Confirm | Compare the per-batch loss curve before and after crash. A sawtooth (loss drops back) means re-start replayed samples; a vertical jump means it skipped. The uninterrupted-vs-resumed replay test from Exercise 02 §3.5 is the authoritative check. |
| Recovery | 1. Launcher restores from the most recent per-rank checkpoint. 2. `StreamingDataLoader.load_state_dict()` advances to the next unseen sample. 3. Training continues from `step+1`. |
| RTO | **≤ 2 min** from kill to first post-restart step, dominated by model and optimizer load. |
| Detection control | Launcher exit-code handling + checkpoint presence check on startup; pager if the checkpoint is older than N steps. |

### 2.4 Drill 4 — S3 throttling / tail-latency spike (resource exhaustion)

| Field | Value |
|---|---|
| Scenario | A burst of S3 503s or high tail latency from a hot prefix. |
| Trigger | Simulate with `iptables`-based packet delay on the egress interface, or (safer) with an in-loader shim that injects a 95-th percentile 10-second delay on `GetObject`. Do **not** run this against shared prod S3 prefixes. |
| Observed | Staging mount fill-rate drops below drain-rate; `cache_hit` rate falls over time; eventually the loader starts blocking on empty queues. |
| Confirm | Cache instrumentation (Exercise 04 §3.5) shows `cache_miss > 0`; mount fill BW metric below required floor. |
| Recovery | 1. If transient: back off and retry with jitter (loader-level, not application-level). 2. If sustained: scale out prefixes — `split_by_node` with per-rack prefix selection so the hot prefix is shed. 3. If still sustained: pause the job, let the staging cache warm up over fewer concurrent prefetchers, resume. |
| RTO | Best effort; the training run itself does not fail if the cache has enough capacity for `D` steps of lookahead to outlast the incident. |
| Detection control | Cache-miss counter > 0 for N consecutive steps; S3 5xx-rate alert on the loader's egress IAM role. |

**What this drill proves.** The staging capacity sized in Exercise 04 is
large enough to absorb the real-world S3 tail distribution, not just the
mean. If the drill forces `cache_miss > 0`, revisit `D` (prefetch depth).

### 2.5 Drill 5 — Silent distribution shift (silent correctness)

| Field | Value |
|---|---|
| Scenario | A pipeline change ships (e.g., a new tokenizer version, a different `num_canonical_nodes`, a different shard-list sort order) and shifts the sample distribution without any error surface. |
| Trigger | Change the tokenizer version in the preprocessing job (Exercise 03) or change `num_canonical_nodes` in the Streaming reader (Exercise 02). Re-run and compare. |
| Observed | No error. Loss curve looks similar at a glance but diverges from the baseline over hundreds of steps; downstream eval also drifts. |
| Confirm | Dataset digest changes: hash the token-id vectors of the first N batches and compare against the pre-change baseline recorded at training start. |
| Recovery | 1. Revert the pipeline change. 2. Resume from the pre-change checkpoint. 3. Re-run the dataset-digest check to confirm the stream matches baseline. |
| RTO | Days of training wasted if the shift is not caught. The RTO here is really an MTTD — mean time to detect. **Target ≤ 1 hour** from new-version ship to detection. |
| Detection control | Automated dataset-digest check at training start and on resume; token-count distribution drift alert against the baseline. |

**What this drill proves.** The run manifest (Exercises 01–03) contains
every pin that defines the sample stream, and that the loader will refuse
to proceed if the on-disk dataset's digest does not match the manifest's.

### 2.6 Drill book — the standing artefact

Collect the five drills into a single `drill-book.md` with this template:

```
# Pipeline drill-book
Owner: <team / role>
Last run: <date>
Pipeline under test: <git sha of training stack>

| # | Drill                          | Last run    | Pass/Fail | RTO (budget) | RTO (actual) | Detection control | Owner |
|---|--------------------------------|-------------|-----------|--------------|--------------|-------------------|-------|
| 1 | Corrupted shard                | <date>      | <P/F>     | 5 min        | <m>          | hash on admission | <>    |
| 2 | Staging-mount outage           | <date>      | <P/F>     | 15 min       | <m>          | nvidia-smi alert  | <>    |
| 3 | Mid-epoch restart              | <date>      | <P/F>     | 2 min        | <m>          | launcher probe    | <>    |
| 4 | S3 throttling                  | <date>      | <P/F>     | n/a          | <m>          | miss-rate alert   | <>    |
| 5 | Silent distribution shift      | <date>      | <P/F>     | 1 hr MTTD    | <m>          | dataset-digest    | <>    |
```

Run cadence: the full book quarterly; drills 1 and 3 on every major
pipeline change.

---

## 3. Validation steps

A reviewable submission includes:

1. **Drill log.** For each of the five drills, the trigger command (or
   the exact chaos-tool invocation), the observed start time, and the
   recovery completion time.
2. **RTO numbers.** Measured RTO for each drill against the budget
   above; any drill over budget comes with a documented remediation.
3. **Detection-control proof.** For each drill, a screenshot or log
   excerpt showing that the stated detection control actually fired.
   A drill that recovered on the operator noticing it (and not on an
   automated alert) does not pass the detection row.
4. **Loss-curve comparison for drills 3 and 5.** Before/after plots
   confirming no silent skip, no silent distribution shift.
5. **Hash verification for drill 1.** The actual mismatch log line, not
   a stub. If the drill did not produce a mismatch log, the integrity
   control is wrong.
6. **Run manifest update.** The run manifest (shard hashes, canonical
   nodes, tokenizer version, seed) updated and committed; the dataset
   digest check wired into the training-start code path for drill 5.
7. **Standing drill-book.** `drill-book.md` committed to the repo with
   named owners.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Coverage | Only one or two drills run | All five categories (integrity, availability, loader state, resource, silent correctness) drilled | Each drill mapped to a NIST AI RMF function + an OWASP ML control |
| Reproducibility | Drill descriptions handwavy | Exact trigger command recorded per drill | Drill scripts live in the repo and can be re-run |
| Detection controls | Operator noticed the failure | Each drill has a named automated control and it fired | Control thresholds are tuned from the drill run, not guessed |
| RTO measurement | RTO not measured | RTO measured per drill, compared to budget | Remediation noted for any over-budget drill |
| Mid-epoch resume | Restart skipped or repeated samples | Resume is contiguous; proven with loss-curve overlay | Resume demonstrated across a node-count change (elastic) |
| Silent-shift control | No dataset-digest check | Digest check present and tripped in drill 5 | Digest check is enforced at training-start and on resume |
| Documentation | No drill-book | `drill-book.md` with the template above, owners named | Cadence defined, previous runs recorded, follow-ups tracked |

Pass bar: ≥ 10 / 14, with no 0 in "Coverage" or "Detection controls".

---

## 5. Common mistakes

- **Running one drill and calling it a day.** Five categories; one drill
  minimum each. A pipeline that only survives the drill it was patched for
  has not been drilled.
- **"The operator noticed" counted as a detection control.** No. The
  question is whether the on-call would have been paged before a human
  happened to glance at `nvidia-smi`.
- **No baseline for drill 5.** Without a recorded dataset digest at
  training start, you can't tell a silent distribution shift from a
  genuinely new tokenizer rollout. Save the digest; compare against it.
- **Running drills against prod.** Drill 2 and drill 4 can produce real
  user-visible outages if you simulate them on a shared prod mount or
  shared prod S3 prefix. Do them on lab, or coordinate with the storage
  owner.
- **Measuring RTO from "fix applied" instead of "detection to recovery."**
  The clock starts when the alert fires, not when you log in.
- **Treating drill 3 as a test of the launcher only.** Mid-epoch restart
  is really a test of the dataloader's resume contract (Exercise 02).
  If the launcher restarts but the loader replays samples, drill 3 fails.
- **Forgetting the drill-book.** The deliverable is the standing document,
  not a single run. A one-shot drill with no cadence is a party trick.

---

## 6. References

Loader-side docs (mirror those in the earlier exercises):

- WebDataset — repository and docs: <https://github.com/webdataset/webdataset>, <http://web.archive.org/web/20240910010432/http://web.archive.org/web/20240910010432/https://webdataset.github.io/webdataset/>
- MosaicML Streaming — `validate_hash`, `StreamingDataLoader` resume:
  <https://docs.mosaicml.com/projects/streaming/en/stable/getting_started/dataset_format.html>,
  <https://docs.mosaicml.com/projects/streaming/en/stable/distributed_training/fast_resumption.html>

Storage / object-store docs (drills 1–4):

- AWS S3 performance and error handling:
  <https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html>
- Amazon FSx for Lustre — availability and failure handling:
  <https://docs.aws.amazon.com/fsx/latest/LustreGuide/high-availability.html>

Governance anchors (cite in the drill-book):

- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>
  (the `Manage` and `Govern` functions frame failure drills as a
  governance commitment, not an ops hobby; each drill maps to a `Manage`
  action).
- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
  (ML02 Data Poisoning — drill 1 and drill 5 are the training-pipeline
  controls; ML06 AI Supply Chain Attacks — drill 5 covers tokenizer /
  config supply-chain drift).
- MITRE ATLAS — <https://atlas.mitre.org/>
  (adversary techniques against the training data supply chain; drills
  double as validation that the mapped countermeasures actually work).

Version note: the exact loader-side knobs (`validate_hash`, `handler=`,
`StreamingDataLoader.state_dict`) have changed shape across minor
releases. Pin the versions used in the drill run inside `drill-book.md`.

[^streaming-dataset-format]: Streaming — "Dataset format" — <https://docs.mosaicml.com/projects/streaming/en/stable/getting_started/dataset_format.html>
