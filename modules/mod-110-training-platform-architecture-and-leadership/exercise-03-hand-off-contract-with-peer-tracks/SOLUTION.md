# exercise-03 — Hand-Off Contract with a Peer Track — Solution

## 1. Solution overview

The deliverable is a **hand-off contract**: the written artefact
that a training-platform engineer gives to a peer track (the team on
the other side of the fence — typically the inference / serving
track, the data-platform track, or the applied-research track) so
that:

1. Each side knows exactly what the other side is responsible for.
2. The interface between the two is explicit — artefacts, formats,
   SLOs, escalation paths.
3. When something goes wrong, an on-call engineer on either side
   can tell in <60 seconds whose problem it is.

The contract is **not** an SLA (no legal commitments) and **not** an
RFC (no new design). It is the operational interface specification.
A training platform that cannot write one is not production-ready,
regardless of its technical maturity.

This solution gives:

- The hand-off contract template.
- A worked example for the most common hand-off — training →
  inference ("here is a model, go serve it").
- A decision matrix for the second most common hand-off — training
  → data-platform ("we need this dataset ready by X").
- Grading rubric.

The contract anchors governance concerns in the three named
frameworks:

- **Artefact integrity** at the boundary — NIST AI RMF `Manage` and
  MITRE ATLAS model-supply-chain TTPs.[^nist-rmf][^atlas]
- **Training-data provenance** — OWASP ML Top 10 data-poisoning
  classes and NIST AI RMF `Map` on provenance.[^owasp-ml][^nist-rmf]

---

## 2. Worked implementation

### 2.1 Hand-off contract template

Save as `contracts/0000-template.md`. One file per peer-track
hand-off.

```markdown
# Hand-off contract: <this-track> → <peer-track>

| Field | Value |
|---|---|
| Owning teams | <this-track lead>, <peer-track lead> |
| Effective | <YYYY-MM-DD> |
| Review cadence | quarterly, or on any artefact-schema change |
| Linked RFCs | <RFC numbers that established or changed this contract> |
| Escalation | <this-track pager>, <peer-track pager> |

## 1. Purpose

One sentence. What moves across this boundary, in what direction.

## 2. Artefacts (what crosses the fence)

Table: artefact name × format × version × location × who writes ×
who reads × retention.

## 3. Schemas and manifests

Link the formal schema for every artefact. If the format is not
formally specified, that is the first finding — write the schema.

## 4. Operational SLOs

One line per SLO. Not legal; operational. Owned by the producer.

- Availability target for the artefact's location
- Latency / freshness target (when a new artefact is available)
- Error budget (consequence when the target is missed)

## 5. Change policy

How either side announces a breaking change. Minimum notice,
required dual-run window, versioning scheme, rollback.

## 6. Observability at the boundary

What the producer exposes so the consumer can tell "is a new
artefact ready and healthy?" without pinging a human.

## 7. Failure modes and ownership

A triage table: symptom × likely root cause × who owns the fix ×
who owns communication.

## 8. Security / governance

Which OWASP ML / ATLAS / NIST AI RMF entries this boundary
touches, and how.

## 9. Non-goals

Things that are explicitly **not** part of this contract and where
they live instead.

## 10. Open items

Numbered. Each with owner and target date.
```

### 2.2 Worked example — training → inference hand-off

```markdown
# Hand-off contract: training-platform → inference-platform

| Field | Value |
|---|---|
| Owning teams | training-platform (producer), inference-platform (consumer) |
| Effective | 2026-12-02 |
| Review cadence | quarterly, or on any artefact-schema change |
| Linked RFCs | RFC 0007 (DCP + S3), RFC 0012 (reproducibility bundle) |
| Escalation | train-platform-oncall@example, inference-oncall@example |

## 1. Purpose

Training produces a shippable model artefact; inference serves it.
This contract specifies what crosses the fence.

## 2. Artefacts

| Artefact | Format | Version | Location | Writer | Reader | Retention |
|---|---|---|---|---|---|---|
| Weights | `safetensors` | semver `vN.M.P` | `s3://<tenant>-models/<model>/<version>/weights/` | training-platform | inference-platform | 2 years |
| Tokenizer | HuggingFace `tokenizer.json` | pinned with weights | same prefix, `/tokenizer/` | training-platform | inference-platform | 2 years |
| Model config | `config.json` | pinned with weights | same prefix, `/config/` | training-platform | inference-platform | 2 years |
| Eval card | Markdown + JSON | pinned with weights | same prefix, `/eval/` | training-platform | inference-platform | 2 years |
| Reproducibility bundle | per `mod-108` exercise-04 | pinned with weights | same prefix, `/repro/` | training-platform | audit / security | 2 years |
| Integrity manifest | `MANIFEST.json` (sha256 for every file above, signed) | per version | same prefix root | training-platform | inference-platform (verifies on load) | 2 years |

## 3. Schemas and manifests

- `MANIFEST.json` schema: see `schemas/model-manifest.v1.json`.
- `safetensors` as published by the project.[^safetensors]
- Eval-card schema: `schemas/eval-card.v1.json`.

## 4. Operational SLOs

- **Availability** of the S3 prefix: tracks AWS S3 standard
  availability.[^s3-sla]
- **Freshness.** When a training run reaches "ready for serving"
  state, the full artefact set is published within 2 hours.
- **Integrity.** 100 % of published artefacts pass the manifest
  hash check on consumer load. A failure is a P1.
- **Deprecation lead time.** Any artefact version marked `deprecated`
  remains readable for at least 90 days before removal.

## 5. Change policy

- Backwards-compatible schema changes (new optional fields): minor
  version bump, announced in #model-handoff with 7 days' notice.
- Breaking schema changes: major version bump, new `MANIFEST.json`
  schema path, 30 days of dual-publish, 60-day deprecation of the
  old path.
- Weights format change (e.g. introducing a new quantisation): new
  prefix segment, not a replacement.

## 6. Observability at the boundary

Producer exposes:

- `model_artefact_publish_total{tenant, model, version}` — increments
  when a full artefact set is written and manifest signed.
- `model_artefact_publish_duration_seconds` — histogram over the
  publish window.
- `model_artefact_manifest_mismatch_total` — should remain 0.

Consumer exposes:

- `model_artefact_load_success_total{model, version}` and
  `model_artefact_load_failure_total{reason}` — producer alerts on
  the failure counter for its own publications.

Both sides subscribe to the shared "`#model-handoff`" channel; the
channel's bot posts `publish` events.

## 7. Failure modes and ownership

| Symptom | Likely cause | Fix owner | Comms owner |
|---|---|---|---|
| Consumer sees `MANIFEST.json` missing | Producer upload race; partial publish | training-platform | training-platform |
| Hash mismatch on consumer load | Producer wrote inconsistent state or tamper | training-platform (investigate); security-review (classify) | training-platform |
| Prefix returns 403 | IAM policy drift | whichever side changed IAM last | that side |
| Evaluation regression discovered post-publish | Training-side issue | training-platform | training-platform + product |
| Inference GPU OOM at serving-time | Model size exceeded consumer budget | consumer (resize); flagged on producer side via model-size field in `MANIFEST.json` | inference-platform |
| Tokenizer mismatch with weights | Producer published inconsistent artefact set | training-platform | training-platform |

## 8. Security / governance

- **Artefact integrity.** Covers NIST AI RMF `Manage` on training
  artefacts and MITRE ATLAS model-file-tampering TTPs.[^nist-rmf][^atlas]
  Implementation: signed `MANIFEST.json`; S3 object lock on the
  weights prefix.
- **Training-data provenance.** The eval card links back to the
  dataset manifests used. Covers OWASP ML Top 10 data-poisoning
  frame (the consumer can audit what trained the model they are
  serving).[^owasp-ml]
- **Access scope.** Only the model's producer tenant and the
  inference-platform service account may read the model prefix.
  No cross-tenant read by default (see `mod-110` exercise-01
  §2.7).

## 9. Non-goals

- **Model quantisation / compilation for a given accelerator.** Lives
  with the inference track. Training ships full-precision weights;
  conversion is on the consumer side.
- **Load-balancer / routing policy at serving.** Lives with the
  inference track.
- **A/B rollout policy at serving.** Lives with the product track.
- **Dataset quality assurance.** Lives with the data-platform track
  (see §2.3 below).

## 10. Open items

1. Formal `safetensors` signing scheme (currently signed only on the
   manifest, not per-shard). Owner: training-platform. Target:
   2027-02-01.
2. Automation for dual-publish during major version bumps. Owner:
   training-platform. Target: 2027-03-01.
```

### 2.3 Matrix for the second hand-off — training → data-platform

The data-platform track writes the dataset; training reads it. The
direction is reversed — training is the **consumer** here. The same
contract template applies; the row that matters most is "Artefacts":

| Artefact | Format | Version | Location | Writer | Reader | Retention |
|---|---|---|---|---|---|---|
| Dataset shards | project-defined (WebDataset / Parquet / Mosaic Streaming) | semver `vN.M.P` | `s3://<data-bucket>/<dataset>/<version>/shards/` | data-platform | training-platform | per retention policy |
| Dataset manifest | JSON: shard list, counts, schema, provenance, licence, PII flag | pinned with shards | `.../manifest.json` | data-platform | training-platform | per retention |
| Integrity list | sha256 per shard | pinned with shards | `.../sha256.txt` | data-platform | training-platform | per retention |
| Lineage card | Markdown: sources, filtering, dedup, licence, OWASP ML data-poisoning review notes | pinned with shards | `.../lineage.md` | data-platform | training-platform + security-review | per retention |
| Access policy | IAM | per-dataset | bucket policy | data-platform | training-platform service accounts | lifecycle of dataset |

The §7 failure table is reversed: the training-platform is the
**consumer** calling out schema drift, missing shards, or lineage
regressions. The §8 governance mapping focuses on **OWASP ML
data-poisoning**, **NIST AI RMF `Map` on provenance**, and **ATLAS
TTPs for dataset tampering**.[^owasp-ml][^nist-rmf][^atlas]

### 2.4 Decision rationale

- **Why a separate document from the RFC.** The RFC describes a
  change; the contract describes the steady state. They have
  different review cadences and different audiences — the
  contract is read by on-call engineers; the RFC is read by
  reviewers.
- **Why list artefacts first.** Everything else in the document
  references the artefact table. Readers who skim only §2 should
  still know what moves across the boundary.
- **Why operational SLOs instead of SLAs.** Legal SLAs invite
  lawyering; operational SLOs invite engineering. Both are
  honoured; the first has a tighter feedback loop.
- **Why §7 is a triage table.** An on-call engineer at 3 a.m.
  wants "who do I call?" — the table gives that in 10 seconds.
- **Why §9 is mandatory.** The most common hand-off failure is the
  seam — "I thought you owned quantisation / lineage / rollout."
  Calling the non-goals out explicitly closes that seam.

### 2.5 Operating the contract

- The contract file lives in a shared repo both teams can commit
  to. Changes go through the normal PR review on both sides.
- Any artefact-schema change triggers a contract review inside 7
  days.
- Each quarter, both on-call leads sign off that the contract
  matches reality. If it no longer does, that quarter's agenda
  item is to update it or supersede it.

---

## 3. Validation steps

1. **Read-aloud test.** Both leads read the contract out loud to
   their on-calls. Every row of §2 and §7 is understood. If a row
   requires context the on-call doesn't have, that row is unclear.
2. **Fire-drill.** Table-top one entry from §7. Walk through who is
   paged, who investigates, who communicates. Fix any gap the
   drill surfaces.
3. **Schema linting.** Every artefact listed in §2 has a schema
   linked in §3, or an open item in §10 to write one.
4. **Observability sanity.** The metrics in §6 exist in Prometheus
   today. If they do not, they are open items with a date.
5. **Governance check.** Security review confirms the OWASP ML /
   ATLAS / NIST AI RMF mapping in §8 is real and not
   hand-waved.[^owasp-ml][^atlas][^nist-rmf]
6. **Quarterly review.** On the review cadence date, both sides
   open the file and confirm each row still reflects reality.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Direction and scope | Unclear who is producer / consumer | Named in §1 and reflected in §2 | Also lists both the forward and the reverse contract if both exist |
| Artefact table | One row "model, see wiki" | Format × version × location × writer × reader × retention per artefact | Every row links to a schema |
| Schemas | Prose only | Formal JSON schema or equivalent linked per artefact | Schema versioned and under the same change policy as the artefacts |
| SLOs | Legal-style SLA language | Freshness, availability, integrity SLOs with error budgets | Error budgets wired to real alerts |
| Change policy | "Email the other team" | Minor / major bump rules, dual-publish window, deprecation window | Breaking changes also require a linked RFC |
| Observability | "They'll call us" | Producer + consumer metrics listed; shared channel named | Metrics exist; alerts configured |
| Failure table | Generic "may have issues" | Symptom × cause × fix owner × comms owner | Covers every artefact in §2 |
| Governance | "Security team approves" | OWASP ML / ATLAS / NIST AI RMF entries mapped to the boundary[^owasp-ml][^atlas][^nist-rmf] | Also names the control that covers each |
| Non-goals | Omitted | Named with alternate owner | Enforced in §7 (nothing in §7 falls outside the goals) |
| Operability | Document that is never re-opened | Quarterly review scheduled | Both on-call leads can tell its date from memory |

Pass bar: ≥ 14 / 20, no 0 in Artefact table, Failure table, or
Non-goals.

---

## 5. Common mistakes

- **Contract written by one side, delivered to the other.** The
  seam is 50/50 by definition. Both leads sign it or it is not a
  contract.
- **Mixing contract with RFC.** The RFC changed the world; the
  contract describes the world after the change. Mixing them
  means neither is kept current.
- **Vague artefact format.** "Model weights (format TBD)" is a seam
  defect. Either name the format or open an item in §10 with a
  date.
- **No integrity hash at the boundary.** The default failure mode
  of file-based hand-offs is silent corruption. ATLAS and NIST AI
  RMF both call this out explicitly.[^atlas][^nist-rmf]
- **No deprecation window.** When the producer deletes an old
  version, the consumer's rollback breaks. 90 days is the usual
  minimum.
- **"We'll Slack when we publish."** Slack is not a contract.
  Publish events must emit a metric or an atomic marker file.
- **Non-goals omitted.** The absence is the seam. Name what each
  side does **not** own; name where it lives instead.
- **One hand-off document for N peer tracks.** Each boundary gets
  its own contract. A document that tries to cover training →
  (inference + data + eval + product) covers none of them well.
- **Review cadence missing.** A contract that is not re-opened on
  a schedule drifts. Quarterly is the usual minimum; monthly during
  a rapid-change period.

---

## 6. References

Governance anchors:

- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>
- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>

Technical anchors referenced in the worked contract:

- `safetensors` project — <https://github.com/huggingface/safetensors>
- Amazon S3 SLA — <https://aws.amazon.com/s3/sla/>
- Amazon S3 Object Lock — <https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html>

Cross-references inside this track:

- `mod-103` (training-scale data pipelines) — the dataset producer side.
- `mod-108` exercise-04 — reproducibility bundle spec.
- `mod-110` exercise-01 — multi-tenant architecture (sets per-tenant
  access rules).
- `mod-110` exercise-02 — RFC template (the mechanism by which the
  contract gets changed).

[^owasp-ml]: OWASP ML Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
[^atlas]: MITRE ATLAS — <https://atlas.mitre.org/>
[^nist-rmf]: NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
[^safetensors]: `safetensors` — <https://github.com/huggingface/safetensors>
[^s3-sla]: Amazon S3 SLA — <https://aws.amazon.com/s3/sla/>
