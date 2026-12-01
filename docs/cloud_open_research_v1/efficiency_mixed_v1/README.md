# Review efficiency, prediction readiness, Mixed evaluation and 1,000 rounds

The owner requested fixes for repeated reviews and missing-checkpoint evaluations, added Mixed cue `[0.5, 0.5, 0]`, and raised the round cap to **1,000**. The existing 72-hour deadline, 50% total weekly ceiling / 48% dispatch boundary, CPU/storage constraints, and original unknown-usage hold are preserved. The controller accepted an owner maintenance handoff at round225 without cancelling a live experiment or model turn.

## What caused the waste

The repeated affine report was24,055–24,143bytes, while the old reader supplied only its first12,000characters. The model kept requesting the missing data. `compact_history` also dropped most review conclusions and lost revision audit/deferred fields whenever a program id was present. These were controller information-flow defects, not evidence that the scientific hypotheses failed.

The old worker automatically predicted after every successful numerical job, including standalone diagnostics that saved no model. All17 saved failed evaluations checked during maintenance would be prevented by the new prediction-readiness guard. Their original failed rows, CPU charges, tracebacks and diagnostic artifacts remain unchanged.

## Repairs

- Read complete compact JSON when it fits. Larger documents receive an explicitly partial structured index and support `json_path`, `offset` and `limit`; source audits support `include_source`, `source_symbol`, `source_offset` and `source_limit`. Partial views are never labeled as complete.
- Retain review assessments, next actions, uncertainty, source audits and deferred work in the next critic/PI context. A bounded durable review-memory index carries content identities. Old raw evidence remains archived.
- Cache reviews by exact program-source hash, artifact-content hash and selected evidence page. An unchanged summary reuses the saved interpretation without another model call. A genuinely new question can request fresh analysis using `question` and `reanalysis_reason`; a reused review does not pretend to answer a different new question. Only28 historical reviews that actually received a complete artifact were seeded. Historical truncated previews were excluded.
- Stop resending duplicate full source on ordinary artifact reviews. A source audit can explicitly retrieve source or a named function/class. Historical result indexes replace repeated raw numeric cells in routine prompts; original archives remain saved.
- Check persisted prediction artifacts before reserving prediction CPU. Programs can declare `prediction_artifacts` or `checkpoint`; existing checkpoint names remain supported. A diagnostic without a prediction artifact is saved with an explicit not-applicable evaluation result. File presence is not a semantic proof: incompatible or invalid checkpoint code can still fail and receive normal feedback.
- Known metered plan-role output failures become feedback. Unknown usage or unresolved isolation is still held rather than automatically retried.

These are resource and information-flow changes. They do not narrow the scientific method space, change host labels, introduce a success cutoff, or treat agent interpretation as independent scientific proof.

## Mixed evaluation

Fresh preparations include A,B,C,NoContext and Mixed. Training examples remain A/B only. Mixed is passed as the actual cue `[0.5,0.5,0]`; NoContext remains `[0,0,0]`. Averaging A/B output probabilities is not a Mixed evaluation.

For the current run, `EVALUATION_MIXED_v2.json` adds28Mixed cases to the original112 cases. Filtering out Mixed reproduces the original cases exactly, and the original evaluation file/report is retained unchanged. New results use `open_evaluations_v2`, identify the five-context version/hash, and report `legacy_four_context_scores` separately from the five-context pooled score.

One restricted inference-only check used the existing v13 checkpoint and source, with no retraining or model/API call:

| Condition | Accuracy | CE |
| --- | --- | --- |
| A | 92.86% | 0.169082 |
| B | 92.86% | 0.169318 |
| Mixed | 92.86% | 0.195983 |
| C | 64.29% | 0.771026 |
| NoContext | 82.14% | 0.605935 |

The original four-context aggregate remains83.04%; the five-context aggregate is85.00%. That difference comes from adding a high-performing condition, not from learning or retraining. This remains a development evaluation and does not establish splitting, switching costs, selective-learning tolerances or held-out confirmation.

## Deployment and verification

The 1,000-round ceiling is explicitly owner-approved for the open workflow. The old300-round validation remains for definitions without that approval. Fresh open preparation also accepts `--round-cap 1000`.

Deployment archives the old definition/state, keeps the old evaluation bundle, records an operational maintenance result, and resumes at the next round under new source pins. The maintenance stop directive is archived rather than delivered repeatedly. Actual stopped/evaluated evidence is preserved; the original clock, allowance counters and unknown failed-call row are not reset.

Validation: **227passed, 8fixture-dependent skips, 14warnings**, in18.75seconds. Includes complete/partial evidence coverage, retained conclusions, justified reanalysis, refusal to seed partial historical previews, prediction readiness/custom artifacts, no wasted prediction dispatch, five-context score compatibility, and approved1,000-round persistence. Real Mixed inference receipts are in [VALIDATION.json](VALIDATION.json); the historical readiness audit is in [LEGACY_FAILURE_AUDIT.json](LEGACY_FAILURE_AUDIT.json). The first regression failure was retained and memory compression corrected while preserving the existing eight-recent-round behavior for ordinary bounded previews.
