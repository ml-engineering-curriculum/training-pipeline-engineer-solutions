# exercise-02 — Training-Platform RFC Authoring — Solution

## 1. Solution overview

The deliverable is a written RFC (Request for Comments) for a
training-platform change substantial enough that it needs cross-team
review. The scope is deliberately open — pick a change the learner's
platform actually faces. The acceptance bar is that an engineer in a
neighbouring team, who has not been in any of the design meetings,
can read the RFC alone and:

1. know what will change and why,
2. know what will **not** change (explicit non-goals),
3. find at least one place to disagree constructively,
4. understand their obligations if the RFC ships.

This solution gives:

- The RFC template the exercise accepts.
- A worked example RFC for a representative change ("Adopt PyTorch
  Distributed Checkpoint + S3 lifecycle for all production training
  runs"). The topic is chosen so the exercise connects to earlier
  modules (`mod-106`, `mod-105`, `mod-108`) without requiring the
  learner to invent new primitives.
- The review protocol and the grading rubric.

The RFC template is inspired by widely adopted public conventions —
Python PEPs, Rust RFCs, Kubernetes KEPs — and is *not* a verbatim
copy of any one of them.[^pep1] [^rust-rfc] [^keps] Where the exercise
touches security, it anchors to OWASP ML Top 10, MITRE ATLAS, and
NIST AI RMF.[^owasp-ml] [^atlas] [^nist-rmf]

---

## 2. Worked implementation

### 2.1 RFC template (the shape every RFC must have)

Save as `rfcs/0000-template.md`. Each RFC is a copy of this file with
a numeric prefix and a concrete title.

```markdown
# RFC NNNN — <short, verb-first title>

| Field | Value |
|---|---|
| Status | draft / review / accepted / superseded / withdrawn |
| Author(s) | <name, email> |
| Reviewers | <names — platform lead, each affected tenant lead, security> |
| Created | <YYYY-MM-DD> |
| Last updated | <YYYY-MM-DD> |
| Supersedes | <RFC N> or n/a |
| Superseded-by | n/a until superseded |
| Target milestone | <platform release or quarter> |

## Summary

One paragraph. What will change, expressed as a factual statement
about the platform after the RFC is accepted. No marketing words.

## Motivation

Why this change is worth the cost. Include the concrete signal that
drove it: an incident, a quarterly cost number, a capacity shortfall,
a new user requirement. Link to the evidence (dashboards, incident
reports, tickets).

## Goals

Bullet list. Each goal is a statement the proposal is responsible for
delivering.

## Non-goals

Bullet list. Things the author considered and explicitly deferred.
Equally important to the goals.

## Guide-level explanation

Explain the change as if onboarding a new user. Use a running
example. If a user-facing contract changes, show the before and
after.

## Reference-level explanation

Specify the change precisely: new / changed interfaces, data
formats, configuration, defaults, migration path, feature-flag
plan, roll-out gates. Enough that a reasonable implementer could
build it from this section alone.

## Impact on each affected system / team

One sub-section per affected surface:

- Compute scheduler (SLURM / Kueue / Volcano)
- Storage (hot tier, S3)
- Data pipeline
- Observability / dashboards
- Cost accounting
- Security review (OWASP ML / ATLAS / NIST AI RMF entries touched)
- Documentation and on-call playbooks

Each sub-section says **what changes**, **when it changes**, and
**who is responsible**.

## Alternatives considered

At least two realistic alternatives, each with its pro / con list
and the specific reason it was not chosen. "Do nothing" is a valid
alternative; name the cost of not doing it.

## Risks and mitigations

Table: risk → likelihood (L/M/H) → impact (L/M/H) → mitigation →
owner. Governance risks must name the OWASP ML / ATLAS / NIST RMF
entry they map to.

## Roll-out and rollback plan

Phases with exit criteria (see `mod-110` exercise-01 §2.10 for the
pattern). Every phase has a measurable gate. Every irreversible
step is called out.

## Open questions

Numbered list. Each question has a proposed owner and a date by
which a decision is expected.

## Dependencies

RFCs, projects, or external systems this proposal depends on.
Blocking vs. non-blocking.

## Prior art

Links to how the industry / open-source projects solved the same
problem. Not every RFC needs this section; use it when it saves
reviewers time.

## Appendices

Diagrams, benchmark data, migration scripts.
```

### 2.2 Review protocol

How an RFC moves through the pipeline. The author's job is to put
every item in §2.1; the platform's job is to drive these states.

| State | Entry criterion | Exit criterion |
|---|---|---|
| `draft` | Author has §Summary + §Motivation + §Goals + §Non-goals written | Author flips to `review` after a self-review against the rubric (§4) |
| `review` | Reviewers invited; comment period open; min 5 business days | Every `must` comment addressed; author summarises each comment and the resolution |
| `accepted` | All reviewer `must` comments addressed; platform lead signs off | RFC is immutable; changes require a superseding RFC |
| `superseded` | A later RFC takes over the surface | Pointer to the new RFC |
| `withdrawn` | Author (or platform lead, after author timeout) withdraws | Rationale recorded |

Comment classes reviewers use:

- `must` — blocks acceptance.
- `should` — strong preference; author must answer, may disagree.
- `nit` — stylistic; author may fix or ignore.
- `question` — clarification needed in the RFC text itself.

### 2.3 Worked example — RFC 0007

The topic: "Adopt PyTorch Distributed Checkpoint (DCP) with async
save + S3 lifecycle for all production training runs." This is a
concrete platform change big enough to need an RFC, small enough to
fit on a page. It explicitly reuses the primitives from the paired
modules so the worked example is realistic and does not invent
facts.

```markdown
# RFC 0007 — Adopt PyTorch Distributed Checkpoint with async save + S3 lifecycle for production training

| Field | Value |
|---|---|
| Status | draft |
| Author(s) | <platform-sre@example> |
| Reviewers | <platform-lead>, tenant leads (alpha, beta, gamma), security-review |
| Created | 2026-11-20 |
| Last updated | 2026-12-02 |
| Supersedes | n/a |
| Superseded-by | n/a |
| Target milestone | Platform Q1 2027 |

## Summary

After this RFC lands, every production training run on the shared
cluster writes checkpoints using PyTorch Distributed Checkpoint
(DCP) with async save, lands them on the per-tenant hot-tier
subtree, and has them lifecycle-replicated to the per-tenant S3
bucket within N hours. Ad-hoc checkpointing via custom `torch.save`
glue is removed from the supported path.

## Motivation

- Three of the last five production training incidents (per
  `mod-106` exercise-03 incident logbook) involved checkpoint-save
  windows exceeding the rank-timeout budget, forcing destructive
  restarts.
- Synchronous `torch.save` checkpoints stall every rank during the
  save window; DCP async save is documented to overlap the save
  with computation.[^dcp-ref]
- The current ad-hoc checkpoint-to-S3 upload has no integrity-hash
  requirement, which is a gap against NIST AI RMF `Manage` on
  training-artefact integrity and ATLAS checkpoint-tampering
  techniques.[^nist-rmf] [^atlas]

## Goals

- Every production job uses DCP async save.
- Every checkpoint is replicated to the tenant's S3 bucket with an
  integrity hash in the manifest within the retention window.
- Checkpoint save window is below the rank-timeout budget at the
  P99 of cluster load.

## Non-goals

- Changing the hot-tier filesystem (covered by `mod-105` exercise-05;
  will not be re-litigated).
- Changing the quota or preemption policy (`mod-104` exercise-05).
- Switching training framework (FSDP2 remains the production
  framework).
- Multi-region S3 replication.

## Guide-level explanation

A production trainer today writes:

```python
if is_main_rank():
    torch.save(model.state_dict(), f"{run_dir}/ckpt-{step}.pt")
```

After this RFC, the same trainer writes (as documented in the DCP
reference):[^dcp-ref]

```python
import torch.distributed.checkpoint as dcp

state = {"model": model, "optim": optim, "step": step}
future = dcp.async_save(state, checkpoint_id=f"{run_dir}/ckpt-{step}")
# training continues; future resolves asynchronously
```

The platform supplies a wrapper that adds the integrity hash and
the lifecycle-to-S3 hook so tenant code does not have to.

## Reference-level explanation

- **New library:** `platform.checkpoint` wraps DCP async save, emits
  a manifest with `sha256`, writes to the tenant's
  `hot-tier:/tenants/<t>/checkpoints/<run-id>/step-<N>/`, and
  schedules the S3 lifecycle job. Published as a pinned wheel on
  the internal index.
- **Config surface (new keys in the job manifest):**
  `checkpoint.policy = dcp` (default `dcp` after Phase 2 below;
  `legacy` removed after Phase 3); `checkpoint.cadence_steps`;
  `checkpoint.s3_retention_hours`.
- **Lifecycle job:** a cluster-scoped cronjob archives checkpoints
  from each tenant's hot-tier subtree, but **only after the DCP
  async-save has finished**. Because `dcp.async_save` returns a
  future that resolves on a background thread, the on-disk
  directory is only well-formed once that future completes — a
  naive copy-every-new-directory job can and will race it and ship
  a partial shard set. The `platform.checkpoint` wrapper therefore
  awaits the future on the save rank and atomically writes a
  `COMPLETE` sentinel (containing the sharded-file inventory and
  the expected `sha256` per shard) into the checkpoint directory;
  the cronjob skips any directory without a `COMPLETE` sentinel,
  and verifies the archived copy against the inventory in that
  sentinel (not just a round-trip hash of whatever it happened to
  copy). Only after that verification does it push to S3, write
  the manifest, and record the result in the run logbook
  (`mod-108` exercise-04 format).
- **Metrics:** `checkpoint_save_duration_seconds` (rank P99),
  `checkpoint_s3_lag_seconds`, `checkpoint_hash_mismatch_total`
  (should be 0). Alerts configured per `mod-108` exercise-01.
- **Migration:** the legacy wrapper remains available behind a
  feature flag through Phase 3; Phase 4 removes it.

## Impact on each affected system / team

- **Compute scheduler.** None — job specs are unchanged beyond the
  three new config keys.
- **Storage (hot tier).** +N % write bandwidth from async-save
  overlap. Verified against the budget from `mod-105` exercise-04.
- **Storage (S3).** +N TB/month at steady state; lifecycle rules
  updated to cap total retention.
- **Data pipeline.** No impact.
- **Observability.** New metrics and dashboard rows (`mod-108`
  exercise-01); logbook schema gains a `checkpoint.manifest_sha256`
  field.
- **Cost accounting.** S3 PUT + storage cost rolled into per-tenant
  monthly roll-up (rates from `mod-109` exercise-02). Expected
  increase per tenant: <quantified against actual usage>.
- **Security review.** Closes the checkpoint-integrity gap against
  OWASP ML Top 10 (training-time tampering), MITRE ATLAS
  model-file-tampering TTPs, and NIST AI RMF `Manage` on training
  artefacts.[^owasp-ml] [^atlas] [^nist-rmf]
- **Documentation / on-call.** `mod-106` exercise-03 class-3 and
  class-5 playbooks updated to mention the new manifest format;
  one on-call walkthrough scheduled.

## Alternatives considered

1. **Continue with synchronous `torch.save`.** Pro: no code change.
   Con: the save-window stalls caused three incidents; the cost of
   staying is the cost we are paying today.
2. **Use DeepSpeed universal checkpoint.** Pro: handles reshape at
   restore. Con: our production framework is FSDP2; adopting a
   second framework for checkpointing alone adds operational
   surface without closing the integrity gap. Revisit if we ever
   migrate frameworks.
3. **Build a bespoke async saver in-house.** Pro: fits our exact
   runbook. Con: duplicates the DCP maintainer burden; the
   upstream reference is the long-term artefact we want to
   track.[^dcp-ref]

## Risks and mitigations

| Risk | L | I | Mitigation | Owner |
|---|---|---|---|---|
| Async save introduces silent races on state dict | L | H | Round-trip restore test in CI; feature-flag gate | platform |
| S3 PUT volume increases cost unexpectedly | M | M | Retention cap; monthly cost review | finance liaison |
| Hash-mismatch alert fires without a tamper event (false positive) | M | L | Investigate every alert; retune threshold; document in playbook | on-call |
| Legacy code path left in production after Phase 3 | L | H | Hard removal in Phase 4; CI check for `torch.save` in production runs | platform |
| ATLAS model-tampering TTP in scope but not fully closed | M | H | Integrity hash is a detection, not a prevention; pair with S3 object lock; track as residual in NIST AI RMF `Manage` surface[^atlas] [^nist-rmf] | security-review |

## Roll-out and rollback plan

| Phase | Ships | Exit criterion | Rollback |
|---|---|---|---|
| 0 | `platform.checkpoint` wheel; dashboards; playbook updates; CI gate (opt-in) | Wheel published; dashboards live; 1 pilot run in `alpha` | Yank wheel |
| 1 | Pilot in `alpha`; `legacy` still default | Two weeks of production runs without regression | `checkpoint.policy = legacy` per-job |
| 2 | Default flipped to `dcp` cluster-wide; `legacy` available behind flag | 60 days without a P1 checkpoint-related incident | Flip default back; keep wheel installed |
| 3 | `legacy` deprecated; CI check warns | All tenants on `dcp` for 30 days | n/a |
| 4 | `legacy` removed; CI check blocks | n/a | Requires a new RFC |

## Open questions

1. What P99 save-window target do we commit to? (owner:
   platform lead; by 2026-12-20)
2. Does `beta` need async save disabled for their one 405B
   checkpointing run? (owner: beta lead; by 2027-01-10)
3. S3 object lock mode — governance or compliance? (owner:
   security-review; by 2026-12-20)

## Dependencies

- `mod-105` exercise-05 (hot-tier choice; staging pattern).
- `mod-106` exercise-01 (DCP async save drill, run by every tenant).
- `mod-108` exercise-04 (reproducibility bundle manifest).
- `mod-109` exercise-02 (cost model — S3 part).

## Prior art

- PyTorch DCP documentation.[^dcp-ref]
- MosaicML / Composer async-save pattern.[^composer-ckpt]
- Megatron-LM distributed checkpoint design.[^megatron-ckpt]

## Appendices

- A: One-page save-window benchmark results (from the `mod-106`
  exercise-01 drill, pinned release).
- B: Example tenant migration diff (3 lines).
- C: OWASP ML / ATLAS / NIST AI RMF entry mapping, verbatim.
```

### 2.4 Decision rationale for the template choices

- **"After this RFC lands, …" summary voice.** Pushing the author
  into present-indicative-future prose forces specificity. "We
  will consider moving to DCP" is not an RFC; "every production
  job uses DCP" is.
- **Non-goals is mandatory.** Reviewers' time goes to arguing scope;
  pre-declaring non-goals is the single highest-leverage section.
- **Impact section is one block per affected surface.** Reviewers
  skim the sections that matter to them; forcing the author to
  write one block per surface pre-maps the review to the owners.
- **Governance anchors are named by TTP / function, not vague
  "security".** OWASP ML, ATLAS, and NIST AI RMF are the frames
  security teams actually review against.[^owasp-ml] [^atlas] [^nist-rmf]
- **Phased roll-out with rollback column.** Any RFC that cannot
  state how to roll back is not ready; forcing the column makes
  the author write it.

---

## 3. Validation steps

1. **Peer-read.** Hand the RFC to someone on an adjacent team with
   no prior context. They should be able to answer (a) what will
   change, (b) what will not change, (c) what they must do if it
   ships, in under 15 minutes. If they cannot, the RFC is not
   ready.
2. **Rubric self-review.** Author grades their own RFC against §4
   before flipping to `review`.
3. **Counter-proposal check.** At least one reviewer attempts to
   write a one-paragraph counter-proposal that fits in the
   "Alternatives considered" section. If the counter-proposal does
   not fit, the alternatives section is under-researched.
4. **Risks reviewed.** Security review confirms every governance
   anchor in §Risks is a real entry in OWASP ML / ATLAS / NIST AI
   RMF.[^owasp-ml] [^atlas] [^nist-rmf]
5. **Roll-out dry-run.** Walk the phases out loud with the on-call
   lead and the first tenant lead. Each phase's rollback must be
   an operation the on-call can actually perform.
6. **Immutable after `accepted`.** Once accepted, the RFC file is
   frozen. Changes take a new RFC with a `supersedes:` link.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Summary clarity | Marketing prose or multi-paragraph | One present-indicative paragraph | Also states explicit metric the change is accountable to |
| Motivation evidence | "Everyone knows this is bad" | Links to real signals (incident, dashboard, ticket) | Quantifies the status quo cost |
| Goals / non-goals | Goals only; no non-goals | Both lists populated; non-goals plausible | Non-goals name the alternative RFC where they would live |
| Reference-level spec | High-level only | New / changed interfaces, config, defaults, migration | Also pinned versions and feature-flag plan |
| Impact surfaces | Generic "teams affected" | One block per surface with owner | Also quantifies cost / traffic / capacity impact |
| Alternatives | None or trivial | Two alternatives with pros / cons / reason-not-chosen | Includes "do nothing" with the cost of inaction |
| Risks table | Vague "may have risks" | Risk × L × I × mitigation × owner | Governance anchors (OWASP ML / ATLAS / NIST RMF) mapped to risks[^owasp-ml] [^atlas] [^nist-rmf] |
| Roll-out / rollback | Big-bang or missing | Phases with exit + rollback per phase | Each phase has a measurable gate |
| Open questions | Hidden in prose | Numbered with owner + date | Every open question has a decision-latest date before phase 1 |
| Reviewability | Written to the author's taste | Follows the template | A non-team reader can act on it in <15 min |

Pass bar: ≥ 14 / 20, no 0 in Goals/Non-goals, Alternatives, Risks, or
Roll-out.

---

## 5. Common mistakes

- **The "position paper" RFC.** A long essay about why a change is
  important, with no reference-level spec. Reviewers cannot
  push back on anything concrete.
- **"Everyone wants this."** Motivation without a signal (incident,
  ticket, dashboard, user ask). Motivation must point at evidence.
- **Missing non-goals.** Scope creep in review is the single
  largest cause of stalled RFCs. Declare non-goals up front.
- **One alternative that exists only to be rejected.** Reviewers
  spot it instantly. Alternatives must be genuine.
- **"Security: see the security team."** Not an answer. Name the
  OWASP ML / ATLAS / NIST AI RMF entries touched or explicitly
  state why none are.
- **No rollback.** If the RFC cannot be undone, say so, and name
  the gate that prevents regret. Silent irreversibility is the
  reviewer's job to flag.
- **Draft-to-accepted with no comment period.** Review needs real
  time; a rushed RFC skips the review's point.
- **Supersede without link.** Old RFCs must point at their
  replacement; otherwise the directory of accepted RFCs rots.
- **Impact on tenant teams omitted.** If tenants have to do
  anything (edit a config, pin a wheel, update a playbook), their
  work is part of the roll-out, not a footnote.
- **Confusing scope with story.** The RFC describes the change,
  not the design journey. Save the journey for the retro.

---

## 6. References

Public RFC conventions (prior art — the template is inspired by
these but is not a copy):

- Python PEPs — <https://peps.python.org/pep-0001/>
- Rust RFCs — <https://github.com/rust-lang/rfcs>
- Kubernetes KEPs — <https://github.com/kubernetes/enhancements/tree/master/keps>

Governance anchors:

- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>
- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>

Technical anchors cited in the worked RFC:

- PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>
- MosaicML Composer — checkpointing — <https://docs.mosaicml.com/projects/composer/en/stable/trainer/checkpointing.html>
- NVIDIA / Megatron-LM distributed checkpoint — <https://github.com/NVIDIA/Megatron-LM>

Cross-references inside this track:

- `mod-104` exercise-05 — quota, preemption, fair-share policy.
- `mod-105` exercise-04 — GPUDirect storage throughput budget.
- `mod-105` exercise-05 — hot-tier and S3 staging.
- `mod-106` exercise-01 — DCP async save and reshard drill.
- `mod-106` exercise-03 — incident playbooks.
- `mod-108` exercise-01 — training-run dashboard design.
- `mod-108` exercise-04 — reproducibility bundle spec.
- `mod-109` exercise-02 — GPU-hours and dollars.
- `mod-110` exercise-01 — multi-tenant architecture.

[^pep1]: Python PEP 1 — <https://peps.python.org/pep-0001/>
[^rust-rfc]: Rust RFCs — <https://github.com/rust-lang/rfcs>
[^keps]: Kubernetes KEPs — <https://github.com/kubernetes/enhancements/tree/master/keps>
[^owasp-ml]: OWASP ML Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
[^atlas]: MITRE ATLAS — <https://atlas.mitre.org/>
[^nist-rmf]: NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
[^dcp-ref]: PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>
[^composer-ckpt]: MosaicML Composer checkpointing — <https://docs.mosaicml.com/projects/composer/en/stable/trainer/checkpointing.html>
[^megatron-ckpt]: NVIDIA Megatron-LM — <https://github.com/NVIDIA/Megatron-LM>
