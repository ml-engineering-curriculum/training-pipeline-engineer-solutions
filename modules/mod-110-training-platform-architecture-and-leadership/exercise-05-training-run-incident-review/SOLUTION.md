# exercise-05 — Training-Run Incident Review — Solution

## 1. Solution overview

The deliverable is a **blameless post-incident review** for a
production training-run incident. The scope is the written artefact
the on-call team produces after an incident is mitigated and the
dust has settled — not the real-time incident response itself
(that lives in `mod-106` exercise-03's playbooks).

A good review has two jobs:

1. **Prevent recurrence.** Identify every contributing cause (not
   just the "root" cause) and name an owner for each follow-up.
2. **Improve the system, not blame the person.** Describe what
   happened as the system producing an outcome it was configured
   to produce; describe what to change in the system, not who
   should have known better.

The template and tone follow the widely published public literature
on blameless post-mortems — Google's SRE Book is the most-cited
public anchor and is the one this solution references.[^sre-pm][^sre-oncall]
Where the incident touches training-platform governance, the
review anchors to OWASP ML Top 10, MITRE ATLAS, and NIST AI
RMF.[^owasp-ml][^atlas][^nist-rmf]

This solution gives:

- The incident-review template.
- A worked example built around a **synthetic, clearly-labeled
  training incident** that re-uses primitives from `mod-106`
  exercise-03 so the example is realistic without naming any real
  team, person, or production outage.
- The facilitator's prompts and the grading rubric.

Every fact in the worked example is either labelled synthetic
`<...>` or cited back to a primary source. No real-world incident
is invoked.

---

## 2. Worked implementation

### 2.1 Incident-review template

Save as `post-incident/0000-template.md`.

```markdown
# Post-incident review — INC-<N> — <short title>

| Field | Value |
|---|---|
| Severity | sev-1 / sev-2 / sev-3 |
| Status | mitigated / resolved / in follow-up |
| Started | <YYYY-MM-DD HH:MM UTC> |
| Detected | <YYYY-MM-DD HH:MM UTC> |
| Mitigated | <YYYY-MM-DD HH:MM UTC> |
| Resolved | <YYYY-MM-DD HH:MM UTC> |
| Duration (impact) | <HH:MM> |
| Incident commander | <name> |
| Scribe | <name> |
| Facilitator (review) | <name — different from the IC> |
| Review date | <YYYY-MM-DD> |
| Attendees | <names> |

## 1. One-paragraph summary

What happened, in plain language. Written for an engineer in a
neighbouring team.

## 2. Impact

- Scope: which tenants / runs / downstream systems were affected.
- Quantified: tokens lost, GPU-hours wasted (reference `mod-109`
  exercise-02 rates to convert), customer visibility.
- Not impacted: list of things that reviewers might think were
  affected but were not.

## 3. Timeline

Table: timestamp (UTC) × event × source (log, dashboard, chat).
Every row is a fact, not an interpretation. Paste from the
logbook (see `mod-108` exercise-04) rather than retype.

## 4. Detection

- How did we find out? (alert, user report, dashboard, canary)
- Did the detection fire at the right threshold? If not, that is
  an action item.
- Time from first symptom to detection (`TTD`).

## 5. Response

- Who was paged? Who else joined?
- What runbook / playbook was used? (link; usually one of the
  five classes from `mod-106` exercise-03)
- First mitigation action and the gap to effect.
- Time from detection to mitigation (`TTM`).

## 6. Contributing causes

A list. Not one "root cause." Blameless framing: describe the
system state that made the outcome possible. Each item is
numbered; action items reference these numbers.

## 7. What went well

Specific, not generic. "The DCGM alert fired within 90 s" beats
"team responded well."

## 8. What went poorly

Specific. Describes state of the system or process, not individuals.

## 9. Where we got lucky

The counterfactual: what did not happen that would have made this
worse. The point of this section is to find the *next* incident.

## 10. Action items

Table: action × type (prevent / mitigate / detect / document) ×
owner × due × ticket link. Every item traces back to one or more
contributing causes (§6).

## 11. Governance mapping

Which OWASP ML Top 10 / MITRE ATLAS / NIST AI RMF entries were
engaged or illuminated by this incident. Not every incident will
touch all three.

## 12. Appendices

- Linked dashboard snapshots
- Relevant log slices (de-identified)
- Any customer-facing communications sent
```

### 2.2 Worked example — INC-synthetic-042

Scenario (clearly synthetic, built from the primitives in
`mod-106` exercise-03): a Class-3 NCCL timeout event on a
multi-tenant cluster. Every `<...>` is a placeholder the learner
replaces with their platform's values when they use the template.

```markdown
# Post-incident review — INC-synthetic-042 — NCCL timeout caused by hot-tier metadata hotspot

| Field | Value |
|---|---|
| Severity | sev-1 |
| Status | resolved; follow-up tracked |
| Started | 2026-11-18 14:02 UTC (first symptom) |
| Detected | 2026-11-18 14:11 UTC (alert) |
| Mitigated | 2026-11-18 14:48 UTC (job restart) |
| Resolved | 2026-11-19 00:00 UTC (dashboards green for 8 h) |
| Duration (impact) | 00:46 |
| Incident commander | <ic-name> |
| Scribe | <scribe-name> |
| Facilitator (review) | <facilitator-name> |
| Review date | 2026-11-20 |
| Attendees | training-platform (3), tenant `<alpha>` (2), storage SRE (1) |

## 1. One-paragraph summary

A tenant's production training run on the shared cluster experienced
an NCCL collective timeout after a sudden slowdown on the parallel
filesystem's metadata path. The slowdown was triggered by a
previously-unknown tenant workflow that listed millions of small
files on the same metadata server at the same time another tenant's
job was doing checkpoint rename traffic. The affected training job
restarted from the last DCP checkpoint and lost 47 minutes of
compute.

## 2. Impact

- **Scope.** One production run on tenant `<alpha>`. No other
  tenants were impacted at the workload level, though both
  `<beta>` and `<gamma>` saw step-time drift during the 10 minutes
  before mitigation.
- **Quantified.**
  - 47 min of 128-GPU training wasted
    = <N> GPU-hours
    = <$X> at the model rate from `mod-109` exercise-02.
  - No tokens of final-eval quality lost (we restarted from a
    checkpoint that was 4 min pre-incident).
- **Not impacted.** No data loss; no checkpoint corruption; no
  customer-facing model served to users during the window.

## 3. Timeline (abridged)

| UTC | Event | Source |
|---|---|---|
| 14:02 | Step time on `<alpha>`'s run doubles (step 128412 → 128415) | training-overview dashboard |
| 14:04 | DCGM shows no GPU anomaly | DCGM exporter |
| 14:06 | Tenant `<beta>`'s nightly dataset-listing job starts | SLURM accounting |
| 14:08 | Parallel-FS metadata server P99 latency rises >10× | FS vendor dashboard |
| 14:11 | NCCL watchdog timeout fires on rank 17 | trainer stdout; NCCL alert |
| 14:11 | On-call paged, incident channel opened | PagerDuty, Slack |
| 14:13 | Class-3 playbook opened (`mod-106` ex-03) | playbook link |
| 14:18 | Snapshot captured per class-3 pre-flight; fabric clear | NCCL agent log |
| 14:22 | Correlation found: `<beta>` dataset-listing job on same metadata server | FS dashboard |
| 14:28 | Decision: let `<beta>`'s listing finish (ETA 15 min) rather than kill | IC call |
| 14:40 | `<beta>` listing complete; FS metadata latency returns to baseline | FS dashboard |
| 14:48 | `<alpha>` job resumed from last DCP checkpoint (step 128408) | trainer stdout |

## 4. Detection

- **How we found out:** NCCL watchdog timeout alert + step-time
  regression alert fired within 9 minutes of first symptom.
- **TTD:** 9 minutes.
- **Threshold.** The step-time regression alert was configured at
  3× baseline; the symptom crossed 2× for 6 minutes before the
  alert fired. Action item in §10.

## 5. Response

- **Paged:** training-platform primary on-call; storage SRE
  secondary auto-paged by the FS-latency alert.
- **Playbook used:** `mod-106` ex-03 **class-3** (NCCL timeout /
  hang). Correctly invoked; the "do not restart until pre-flight
  complete" step was honoured.
- **First action:** snapshotting per class-3 pre-flight, then
  cross-tenant correlation.
- **TTM:** 37 minutes from detection, dominated by the decision
  to let the metadata-stressing job finish rather than kill it.
  Both alternatives were discussed in the incident channel;
  the decision rationale is in the appendix.

## 6. Contributing causes

Numbered. Each item is a system state.

1. **Shared metadata server.** The parallel filesystem's metadata
   server(s) are shared across tenants with no isolation. A
   single tenant's listing workload can starve another tenant's
   checkpoint-rename traffic. This is a design constraint of the
   current hot tier (`mod-105` ex-05), not a misconfiguration.
2. **Unannounced large listing job.** Tenant `<beta>`'s nightly
   job was not visible to the platform's capacity dashboard. No
   contract requires tenants to flag large metadata workloads;
   the hand-off contract (`mod-110` ex-03) does not currently
   cover metadata load.
3. **Step-time alert threshold too permissive.** At 3× baseline,
   the alert lagged the user-visible slowdown by 6 minutes. A
   2× threshold with a 2-minute window would have halved the
   TTD.
4. **NCCL watchdog timeout defaulted to 30 minutes.** The
   trainer's effective watchdog window was long enough that the
   job wasted ~15 minutes of GPU-time before it even realized it
   was wedged.[^nccl-ref]
5. **No fast-path escalation from storage SRE to incident
   commander.** Storage SRE joined by secondary alert, not by
   explicit paging from the IC. Added 3 minutes to correlation.

## 7. What went well

- Class-3 pre-flight was followed rigorously; no premature
  restart destroyed diagnostic state.
- DCP async save meant the restart cost was bounded to the
  checkpoint cadence, not the full job.[^dcp-ref]
- The "do not kill `<beta>`'s listing job" decision was discussed
  and logged in-channel, not made by one person off-channel.

## 8. What went poorly

- Detection lagged symptom by 6 minutes (see §6.3).
- Cross-tenant correlation was manual; no automation surfaced
  "another tenant's workload spiked at the same time" to the IC.
- Hand-off contract with `<beta>` did not cover metadata load
  (§6.2).

## 9. Where we got lucky

- The job that was stressing metadata was `<beta>`'s **listing**
  job, which was CPU-bound and did not write. If it had been a
  massive small-file write, the parallel-FS metadata store might
  have gone into a failover rather than just slowing down. The
  next incident like this may be worse.
- The DCP async-save cadence had just been shortened to 4 minutes
  the week before as part of RFC 0007 (`mod-110` ex-02). The
  previous 30-minute cadence would have wasted >8× as much
  compute.

## 10. Action items

| # | Action | Type | Owner | Due | Ticket | Addresses |
|---|---|---|---|---|---|---|
| 1 | Tighten step-time regression alert: 2× for 2 min | detect | training-platform | 2026-11-30 | <ticket> | §6.3 |
| 2 | Add "metadata load spike per tenant" panel to platform dashboard | detect | training-platform | 2026-12-15 | <ticket> | §6.2, §8 |
| 3 | Add "large-listing / large-rename workflow" clause to hand-off contract (`mod-110` ex-03) | prevent | training-platform + `<beta>` | 2027-01-15 | <ticket> | §6.2 |
| 4 | Investigate NCCL watchdog tuning for faster failure detection | detect | training-platform | 2027-01-31 | <ticket> | §6.4 |
| 5 | IC-escalation rule: storage SRE is a primary page, not secondary, on any NCCL-timeout + FS-latency co-occurrence | detect / process | on-call lead | 2026-12-15 | <ticket> | §6.5 |
| 6 | Explore metadata-server isolation / per-tenant metadata routing with FS vendor | prevent | storage SRE + platform lead | 2027-03-31 | <ticket> | §6.1 |
| 7 | Table-top the "metadata write surge" variant of this incident (§9) | mitigate | on-call lead | 2027-01-31 | <ticket> | §9 |

## 11. Governance mapping

- **OWASP ML Top 10 — ML-DoS / resource-abuse frame.** One
  tenant's workload degraded another's training SLO. The
  action-items 2, 3, and 6 all harden this surface.[^owasp-ml]
- **NIST AI RMF `Govern` — allocation and prioritisation.** The
  quota / preemption policy from `mod-104` ex-05 did not help here
  because the resource was metadata capacity, not GPU capacity.
  The RMF `Govern` function is where "allocation policy for
  non-GPU shared resources" should land; today it is not
  covered.[^nist-rmf]
- **MITRE ATLAS.** No ATLAS adversary technique was engaged; this
  was a self-inflicted operational incident, not a security
  event. Noted for completeness.[^atlas]

## 12. Appendices

- A: Dashboard snapshots (platform overview, parallel-FS
  metadata, DCGM GPU health) during 13:55 – 14:55 UTC.
- B: Trainer stdout from rank 17 around the NCCL timeout.
- C: In-channel decision log for the "wait for `<beta>`'s job"
  call.
```

### 2.3 Facilitation guide

Hand this to whoever runs the review meeting.

- The facilitator is **not** the incident commander. Separating
  the roles keeps the review blameless.[^sre-pm]
- Start by reading §1 aloud. Fix anything someone disagrees with
  before moving on — the summary is the only part most readers
  will remember.
- Walk §3 (timeline) line by line. Every row is a fact. Push back
  on any line that reads as interpretation; move the
  interpretation to §6 or §8.
- When discussing §6, never ask "who did X"; ask "what state of
  the system made X possible". This is the single most important
  prompt in the meeting.
- When someone volunteers for an action item, write it in §10 in
  front of them, with a ticket link opened before the meeting
  ends.
- Close by reading the action items aloud; confirm each owner
  acknowledges. Unowned action items are not action items.

### 2.4 How the review cycle closes

- Action items from §10 are tracked in the normal ticketing
  system. The platform lead reviews them at the next weekly
  on-call sync.
- If an action item's due date slips twice, the review's
  recommendations have failed to land; the facilitator re-opens
  the review for a follow-up.
- The review document is immutable after the review meeting.
  New information goes in a supplement, not an edit.
- A quarterly roll-up identifies patterns across reviews — e.g.,
  "four of the last six incidents touched metadata" — and feeds
  the next RFC (`mod-110` ex-02).

### 2.5 Decision rationale (why the template looks like this)

- **§3 is a table of facts, not prose.** Prose timelines become
  narratives. Tables stay auditable.
- **"Contributing causes" (plural), not "root cause" (singular).**
  Most training incidents have multiple contributing causes;
  picking one is political. The SRE Book literature on blameless
  post-mortems has been explicit about this for a decade.[^sre-pm]
- **§9 "Where we got lucky" is mandatory.** Teams that skip this
  section repeat near-misses as actual incidents. Writing it
  forces someone to say "it could have been worse" out loud.
- **Action items are typed.** Prevent / detect / mitigate / document
  — reviews often produce only "document" items (a wiki page); the
  typing forces the reviewer to ask why no prevent / detect items
  came out.
- **§11 is short by design.** Not every incident is a governance
  event; forcing a one-paragraph answer either way prevents
  governance-washing and prevents governance being quietly left
  out.

---

## 3. Validation steps

1. **Blameless tone check.** Grep the document for personal names
   outside the `attendees` and `owner` fields. Any match in §3,
   §6, §7, §8 is a rewrite target.
2. **Every action item traces to a contributing cause.** If it
   does not, either the cause is missing or the action item is
   speculative.
3. **Every contributing cause has at least one action item** —
   **or** an explicit "accepted risk" note explaining why not.
4. **TTD and TTM are computed from the timeline**, not quoted
   from memory.
5. **Governance mapping is honest.** If no OWASP ML / ATLAS / NIST
   AI RMF entry was engaged, say so explicitly rather than invent
   one.[^owasp-ml][^atlas][^nist-rmf]
6. **30 / 60 / 90 follow-up.** At 30 days, re-open §10 and
   confirm the "due 2026-11-30" items are landed. At 60 and 90
   days, repeat for the longer-dated items.

---

## 4. Rubric / review checklist

Score each row 0 / 1 / 2.

| Dimension | 0 — fails | 1 — meets bar | 2 — exceeds |
|---|---|---|---|
| Summary | Technical jargon; multi-paragraph | One plain-language paragraph | Also readable by a product / exec audience |
| Timeline | Prose or memory-based | Table of facts with UTC + source | Pasted from the logbook (`mod-108` ex-04) with no retype |
| Impact | "Some GPUs wasted" | Quantified GPU-hours + dollar conversion via `mod-109` ex-02 | Also notes what was not affected |
| Detection | "An alert fired" | TTD computed; alert threshold sanity-checked | Threshold-tuning action item exists if lag observed |
| Response | "Playbook followed" | Playbook linked; TTM computed | Documents decisions made in-channel |
| Contributing causes | One "root cause" | Multiple numbered contributing causes, blameless tone | Each cause names the surface it lives on |
| Lucky section | Omitted | At least one near-miss named | Near-miss becomes a table-top action item |
| Action items | Vague; no owners | Owner + due + ticket per item | Typed (prevent / detect / mitigate / document); traced to §6 |
| Governance mapping | Ignored, or hand-waved | Short honest paragraph | Each anchor's engagement explicitly reasoned[^owasp-ml][^atlas][^nist-rmf] |
| Blameless tone | Names individuals as causes | Names system state, not individuals | Facilitator ≠ IC; prompts in §2.3 followed |

Pass bar: ≥ 14 / 20, no 0 in Contributing causes, Action items, or
Blameless tone.

---

## 5. Common mistakes

- **"Root cause: <engineer X> missed the alert."** The system
  presented an alert that was missable; that is the cause. Writing
  it as a person is blame, not analysis. SRE Book literature has
  pushed back on this specific failure mode for years.[^sre-pm]
- **Single-root-cause narrative.** Real training incidents almost
  always have 3+ contributing causes. Collapsing them to one
  makes the fix brittle — you patch one and the other two still
  fire next quarter.
- **Timeline written from memory.** Two days later, half the
  details are wrong. Paste from the logbook (`mod-108` ex-04)
  and the on-call chat scroll.
- **Action items with no owner or no date.** An action item
  without an owner is a wish. Without a date, it is a wish about
  the future.
- **"Document it in the runbook" as the only action.** Document
  items are cheap; if the review produced *only* document items,
  the reviewer missed the deeper causes.
- **Skipping "Where we got lucky."** This is the single most
  productive section — it predicts the next incident. Teams that
  skip it have a pattern of re-incurring near-misses.
- **Over-mapping governance.** Not every outage is an OWASP ML or
  ATLAS event. Pretending it is a governance incident when it is
  not dilutes the frameworks and desensitises future reviewers.[^atlas][^owasp-ml]
- **Under-mapping governance.** Equally bad: training-artefact
  tampering or cross-tenant data access incidents **are**
  governance events; omitting NIST AI RMF `Manage` from §11 is a
  failure.[^nist-rmf]
- **Facilitator is the incident commander.** They have an
  implicit stake in the IC's calls looking good. Pick a
  facilitator who was not on the on-call.[^sre-pm]
- **Review happens too late.** More than 10 business days after
  mitigation and the memory curve has eaten the details. Schedule
  the review within 5 business days.

---

## 6. References

Public anchors for blameless post-mortems:

- Google SRE Book, "Postmortem Culture: Learning from Failure" —
  <https://sre.google/sre-book/postmortem-culture/>
- Google SRE Book, "Being On-Call" — <https://sre.google/sre-book/being-on-call/>

Governance anchors:

- OWASP Machine Learning Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>
- NIST AI Risk Management Framework — <https://www.nist.gov/itl/ai-risk-management-framework>

Technical anchors cited in the worked example:

- NVIDIA NCCL documentation (watchdog / timeout references) —
  <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
- PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>

Cross-references inside this track:

- `mod-104` exercise-05 — quota, preemption, fair-share policy
  (why the incident's resource was metadata, not GPU).
- `mod-105` exercise-05 — hot-tier design (the shared metadata
  constraint).
- `mod-106` exercise-01 — DCP async save and reshard (why the
  restart cost was bounded).
- `mod-106` exercise-03 — incident classification playbooks
  (class-3 NCCL timeout).
- `mod-108` exercise-01 — dashboard design (the detection
  action items).
- `mod-108` exercise-04 — reproducibility bundle (the logbook).
- `mod-109` exercise-02 — GPU-hours and dollars (the impact
  conversion).
- `mod-110` exercise-01 — multi-tenant architecture (which
  surface the contributing causes live on).
- `mod-110` exercise-02 — RFC template (where follow-up design
  work would land if an action item grows that big).
- `mod-110` exercise-03 — hand-off contract (where action item 3
  lives).

[^sre-pm]: Google SRE Book, "Postmortem Culture" — <https://sre.google/sre-book/postmortem-culture/>
[^sre-oncall]: Google SRE Book, "Being On-Call" — <https://sre.google/sre-book/being-on-call/>
[^owasp-ml]: OWASP ML Security Top 10 — <https://owasp.org/www-project-machine-learning-security-top-10/>
[^atlas]: MITRE ATLAS — <https://atlas.mitre.org/>
[^nist-rmf]: NIST AI RMF — <https://www.nist.gov/itl/ai-risk-management-framework>
[^nccl-ref]: NVIDIA NCCL — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
[^dcp-ref]: PyTorch Distributed Checkpoint — <https://pytorch.org/docs/stable/distributed.checkpoint.html>
