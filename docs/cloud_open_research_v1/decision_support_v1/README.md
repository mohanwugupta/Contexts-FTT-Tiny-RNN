# Question, diagnosis and decision support

Reuses sealed research records, verified evidence tables, existing inbox and restricted worker/ledger. Live activation replaces only the read-only companion. The frozen experiment controller, targets, evaluator, accounting and original deadline remain unchanged. No extra model/training call is made by this feature.

## Dedicated numerical diagnoses

`PYTHONPATH=.:src python -m experiments.cloud_open_research_v1.decision_support --run RUN --destination NEW_EXTERNAL_DIRECTORY`

Exports complete per-job loss changes, phase/block learning, signed switching contrasts separated by measurement kind/trial/destination/checkpoint, controls and intervention residuals. Missing and adverse results remain explicit. Exact duplicate rows are distinguished from raw row counts; neither is an independent trained seed. Sources and hashes remain linked. The live companion stores one content-addressed diagnosis per unchanged table identity under `research_records/decision_support_v1/diagnoses`. The seven current jobs produce about28MB of human-readable machine-readable diagnoses; these are reused, not regenerated as duplicate per-round copies.

## Decision memory and access

`research_records/decision_support_v1/CURRENT.json` points to immutable question/efficiency snapshots. Each question links to the original decision/prospective predictions, full computed answer and existing sealed agent assessments. Assessment availability is not independent verification or automatic scientific closure. Older questions missing structured fields remain retained; fields are advisory, never dispatch gates.

Optional `request_json.decision_question` contains `uncertainty, alternatives, diagnosis, intervention, predictions, if_supported, if_contradicted, inconclusive`. Continue using existing prospective `research_log`. Diagnostic retrieval example:

```json
{"diagnostic_query":{"job_id":"<saved job>","section":"switching","columns":["trial_id","kind","incoming_context","step","signed_mean"],"limit":8}}
```

Use action `defer`. Sections:losses,learning_by_phase,learning_by_block,switching,controls,interventions. Existing declarative filters/grouping/aggregates/paging apply. No Python or SQL from an agent is executed. Each four-plan batch now exposes four answers, and total companion text stays below5000characters within the existing6000character inbox. Packet column omissions and paging are explicit; full answers remain sealed. Inclusion is not proof the coordinator understood or acted on a result.

Resource snapshots retain actual versus reserved CPU, reconciled versus pending tokens, cached tokens, execution counts and tokens/job. Dollar costs and scientifically resolved-question counts remain null when unavailable; no job-count reward or automatic novelty/quality score is introduced.

## Independent frozen-model testing

`experiments.cloud_open_research_v1.heldout.freeze(root, vault, identity, program, parent_job, cases, protocol)` freezes exact program/checkpoint/input identities before inference. Supply a dedicated0700private vault outside the repository/run and prospectively chosen same-domain cases. Training/development input overlap is rejected. Only a commitment enters live research records; labels remain private.

`heldout.evaluate(..., definition, store, original_deadline)` is an explicit API using existing `engine.run_job(mode='evaluate')`, restricted worker and reconciled budget accounting. It dispatches no LLM role, provides no labels to the worker, permits one attempt, retains failure, and withholds scores. It never resets a deadline. `heldout.release` requires completed study and drained/reconciled calls/jobs before publishing scores.

This API is implemented/tested but is not automatically invoked in this ongoing run. No held-out case set or candidate is silently chosen. Endpoint generalization is not evidence of the full behavioral signature. Independent training-seed replication still requires prospectively specified fresh training experiments; an unseen evaluation input or sequence seed is not a fresh trained-model seed. A prediction interface does not formally prove the submitted implementation performs no transient fitting; use source audit and declared method scope as well.

## Validation

RED tests precede implementation.131 deployed controller, baseline, companion, backup and new support tests pass. Tests cover signed/missing outcomes, duplicate counting, four-answer delivery under the actual inbox budget, unchanged read-only SQLite, diagnostic field validation, immutable heldout commitments/checkpoints, overlap/symlink rejection, label-free restricted dispatch, one-attempt behavior and delayed release. Native query tests for functionality absent from the frozen controller are not claimed as deployed or enabled.
