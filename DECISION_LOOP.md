# Decision loop v1

This future-source feature connects the existing analysis owner, independent critic and PI. It adds no agent role, scientific recipe, budget, automatic retry or time extension. Existing studies are not migrated. New scaffolding preparations pin `decision_loop_version=decision-loop-v1` in definition and RUN_MANIFEST; old runs retain their schemas.

## Report and explicit PI disposition

An analyze request can name `question`, `competing_explanations`, `discriminating_evidence`, explicit `related_job_ids`, and the decision it informs in the plan reason. An exploratory question is valid; no invented numeric forecast is required. These fields become a retained question record. Existing question identities and reanalysis reasons remain in force.

The existing reviewer returns its verdict, evidence-ID-linked claims, missing evidence and proposed next test, plus separate observations, interpretation, coverage, competing explanations and adverse findings. Concise synthesis is preferred over copying tables. Reports remain sealed under analysis_owner_v1 with exact report SHA256 and source-index identities. A partial report with a stagnation handoff remains unresolved scientific work.

Before the normal critic/PI turns, `decision_loop.packet` supplies all pending concluded/paused reports and cumulative decisions. The critic returns `analysis_checks`: question_id, exact report_sha256, assessment, controls, alternatives, coverage and conclusion_follows (yes/partly/no/unknown). The PI returns `analysis_dispositions`: matching question/report, disposition, reason, claim_change, next_action, remaining_uncertainty, stable decision_key and self-reported outcome.

Dispositions: accept, revise_claim, request_analysis, schedule_experiment, defer. A disposition does not itself dispatch work: scientific actions still require the existing bounded plans. A negative result, unresolved explanation, or decision to stop can be useful. Acceptance records a PI judgment, not scientific correctness. Critic disagreement remains in the immutable record, including when the PI decides otherwise.

Hash-linked round records live under `research_records/decision_loop_v1/rounds`. Unknown/stale/duplicate citations, omitted dispositions or absent critic checks remain explicit issues and pending reports. They do not stop the controller, launch extra calls, or change limits. A matching prior critic check on the identical report can be reused; changed report hashes cannot inherit it. Future rounds see the outstanding issue and cumulative decision history. Full role replies remain in existing saved-role records.

## Stagnation and efficiency

Existing repeated/failed retrieval detection remains. Additionally, identical synthesis with no retrieval commands across successive owned turns causes a partial PI handoff, pending explicit reassignment. The fingerprint covers assessment, verdict, uncertainties, claims, missing evidence, observations, interpretation, coverage, alternatives, adverse findings and next test. This is an exact repetition proxy, not semantic understanding and not a turn cap. Reopening requires explicit new evidence/defect rationale; no scientific failure is inferred from the pause.

`scripts/lab efficiency` includes deployment status, pending reports, hash-matched PI dispositions, distinct/repeated self-reported decision keys and currently pending stagnation handoffs. These are workflow measures. The established primary rate remains independently reviewed distinct decision-relevant outcomes per million ALL reported input+output tokens, including cached inputs separately. The PI's self-reported outcome does not populate that numerator. Without named hash-linked reviews or a complete usage denominator the rate remains null. No reward or dispatch gate is added. A repeated decision key is not a new scientific unit.

## Validation and limits

Tests use scripted role replies and synthetic run directories, not provider calls or training. They exercise the real manager's critic -> PI -> immutable record -> next-memory path; negative findings and deferral; missing/stale/tampered/duplicate records; critic-check reuse; unchanged-synthesis handoff; legacy schemas and efficiency-null behavior. Saved-study reporting is read-only, and ledger hashes are checked before/after rehearsal.

This verifies integration and record integrity. Actual model adoption and scientific decision quality require a separately authorized prospective run. Historical missing usage/CPU/isolation stays unknown; this feature neither repairs those receipts nor authorizes replay or restart.

Recorded validation: **206 relevant tests passed**. Full RED/GREEN logs, scripted rehearsal and historical read-only reports: `/workspace/work/srn-decision-loop-validation-v1/`. Both original study ledger hashes were unchanged by reporting. Offline rehearsal used 1.9132875829999998 process CPU seconds; no provider model calls or numerical jobs.

## Scientific direction and reflection

Scientific-skills tasks use existing PI `reason`, plans and dispositions for reflection. The next packet retains source-linked direction reasons and compact plan identities, including decisions without an analysis report. Ordinary planning, stalled analysis, repeated follow-ups, new findings and branch decisions surface advisory reflection cues. Continuing an informative investigation is valid. This does not resolve outstanding actions, rewrite questions, require extra model calls or measure scientific benefit. See [scientific skills](docs/cloud_open_research_v1/scientific_skills_v1/README.md).
