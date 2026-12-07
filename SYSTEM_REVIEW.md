# Autonomous experimental harness: review handoff

Start with AGENTS.md, REPO_MAP.md and PUBLICATION.md. Review reliability, scientific analysis closure, tool/prompt organization and decision efficiency. Review only: do not launch models/training, restart or migrate the stopped study, alter its records/accounting, inspect credentials/authentication homes/private logs, or access private heldout data. Scientific SQLite inspection must use `mode=ro`.

## Source versus actual deployment

This branch contains the consolidated future source through decision-loop-v1 (implementation commit `ed9301c9bf60bfc2366613208bd522824d2beacc`) plus this review package. New features include focused prompts and registry help, saved-analysis tools, descriptive efficiency reporting, timeout receipt hardening and explicit analyst -> critic -> PI handoffs. They were staged afterward, not deployed into the study below. Scripted tests and saved-data arithmetic are not proof of improved live-agent scientific efficiency.

The study `/workspace/work/srn-scaffolding-ab-24h-v2` ran original source followed by the backup-push repair source `44abc213fb86f86b42ee6814f8e28e74868f5f85` (`srn-backup-push-repair-v2`). Inspect that commit for actual deployed behavior, not this branch's newer implementation. The pair was randomized framing then catalogue, with separate histories. Framing completed at round83/budget_boundary. Catalogue stopped at round53/open_failure after a critic timeout; the final process receipt was absent. Its actual usage/CPU/isolation remains unknown; reservations are not actual spend or upper bounds. The pair is incomplete. These are dated saved observations, not current liveness assertions.

Preserve original budgets/deadlines,75% total weekly ceiling,73% dispatch stop and15 additional points per arm; no purchase, reset, replay or resource extension is implied. Do not pool previous pilots/continuations. CE is a behavioral proxy, not measured human RT. One exploratory lab per arm does not establish a causal scaffolding advantage; jobs, seeds and rows are not independent lab replicates.

## Read first

- [Postmortem and behavioral/intervention evidence](docs/cloud_open_research_v1/system_review_20261206/postmortem/REPORT.md).
- [Explicit decision loop](DECISION_LOOP.md): report, independent critic check, PI disposition, cumulative memory and stagnation handoff.
- [Prompt organization](FOCUSED_PROMPTS.md), [saved analysis tools](SAVED_ANALYSIS_TOOLS.md), [efficiency definitions](EFFICIENCY.md), [operational hardening](OPERATIONAL_HARDENING.md).
- [Validation summaries](docs/cloud_open_research_v1/system_review_20261206/validation/decision-loop/REHEARSAL.json) and [206-test log](docs/cloud_open_research_v1/system_review_20261206/validation/decision-loop/GREEN.txt). No provider/model calls or numerical jobs were launched by this rehearsal.
- [Evidence manifest](docs/cloud_open_research_v1/system_review_20261206/MANIFEST.json).

## Code map

| Area | Files |
| --- | --- |
| Lifecycle, orchestration and role schemas | experiments/cloud_open_research_v1/{manager,lifecycle,planning,tasks}.py |
| Prompt organization and tool discovery | experiments/cloud_open_research_v1/{prompt_organization,tool_registry}.py |
| Question ownership and decision closure | experiments/cloud_open_research_v1/{analysis_owner,decision_loop,memory}.py |
| Retrieval and structured delivery | experiments/cloud_open_research_v1/{evidence_service,structured_delivery,owned_artifacts,prompt_transport}.py |
| Saved analysis and efficiency | experiments/lab_tools_v1/{saved_analysis,efficiency}.py |
| Containment, timeout and usage receipts | experiments/cloud_role_runner_v1/{docker,bootstrap,timing}.py |
| A/B treatment and preparation | experiments/srn_scaffolding_ab_v1/{protocol,launch}.py |
| Source/runtime/resource authority | experiments/cloud_open_research_v1/{manifest,status,durable_backup}.py; experiments/cloud_development_search_v1/resource_policy.py |

The 206-check regression command is recorded in the development history; a read-only test subset is:

```sh
PYTHONPATH=. python -m pytest tests/decision_loop_v1 tests/analysis_owner_v1 tests/analysis_efficiency_v1 tests/focused_prompts_v1 tests/saved_analysis_tools_v1 tests/operational_hardening_v1 -q
```

Use existing dependencies; this does not authorize a model call, training or study restart. Synthetic fixtures write only temporary test runs.

## What to assess

Does the system turn evidence into justified changes of claim or next experiment, or mainly produce more artifacts? Identify concrete failure modes, repeated work, missing controls, weak handoffs and unverified benefits. Separate implementation, tested plumbing, actual saved agent behavior and scientific validity. A completed report, successful retrieval, protocol coverage, self-reported outcome or PI acceptance is not independently reviewed scientific yield. Negative/inconclusive findings may be useful. Review the metric's denominator completeness and decision-unit deduplication.

## Evidence availability

The included postmortem contains complete selected derived summaries, audits and source hashes. It is not the complete raw study history. Its local absolute paths describe original provenance and will not exist in a Git-only checkout. Analysis scripts likewise retain original workspace paths; they are archived analysis source, not a portable rerun promise.

Raw saved study replies, rounds, receipts and records remain in the workspace. Dated durable backups are on repository branch `srn-scaffolding-ab-24h-archive-v2`; recovery checkpoint manifests map retained objects. Catalogue interrupted backup recovery point recorded by the postmortem is `f29cc4639421b593aa62f83778c37a8826cc3eca`; framing final backup is `880956f76506c0f4a5b5ab3cd81549690d5efff6`. Do not mistake archive snapshots for proof of current process liveness. Missing source evidence should be reported as unavailable rather than inferred from a summary.

## Review repairs: question-fidelity-v1

This branch now also implements the four review findings: exact comparison contracts and both assay contrasts; question-specific completeness; persistent follow-up actions through failed plans/reassignment; and independent relay receipts plus call-identity usage coverage. Start with [QUESTION_FIDELITY.md](QUESTION_FIDELITY.md) and the portable [offline benchmark](benchmarks/question_fidelity_v1/README.md). The original study/postmortem files above remain preserved. These are future-source repairs and offline/scripted checks, not a deployed study continuation or demonstrated live-agent improvement.
