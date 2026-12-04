# Saved-evidence tables and read-only analysis

The owner requested a fix for repeated reviews of incomplete large evidence packets. This adds deterministic numerical extraction, bounded table queries, and a persistent question/review index. It changes no scientific objective, evaluator, acceptance criterion, agent model, experiment source, checkpoint, quota or deadline.

## What changed

`evidence_tables.py` reads only recognized JSON artifacts after verifying their SHA-256 identity against the immutable job manifest. Every explicitly identified trial is retained, including manifest-only failed trials, missing outcomes and negative gains. It exports machine-readable JSON plus CSV tables for trials/configurations, per-block losses and signed gains, early/middle/late summaries, signed context contrasts, destination-matched history assays, single-context comparisons and local gradient interventions. The two switching measures remain explicitly distinguished. Phase thirds follow planned block count; fields that are not recognized or present remain unavailable. Source references identify the exact job, artifact hash and JSON path. Group statistics are descriptive; repeated blocks/orders are not independent seeds.

`query` supports only literal filters, selected columns, grouping and numerical aggregates with explicit paging. It cannot execute Python, SQL, expressions, shell commands, imports or checkpoint deserialization. Requests are bounded to12filters,4group fields,8aggregates,200returned rows and20,000serialized row characters. `complete`, `total_rows`, `returned_rows` and `next_offset` describe the actual coverage. Query results retain source identity and provenance. Changed or escaped source artifacts are rejected. Tables are cached by source identity and extractor version, once per job rather than once per review.

Future controller starts support `analyze` plus `request_json.table_query` directly, returning computed values without a reviewer/model call. Compact decision history retains those numbers instead of replacing them with a narrative summary. The planning prompt documents the interface.

## Live integration without restarting the controller

The existing baseline controller is frozen, so it continues unchanged. A separate trusted read-only companion scans completed jobs, writes append-only derived records under `research_records/evidence_tables_v1`, and supplies compact numerical data through the existing inbox. It opens the campaign database only with `mode=ro`; it does not reserve roles, launch numerical jobs, train or modify ledger rows. Original owner messages are untouched. Superseded companion-owned messages are retained in `messages_retired`; previously frozen role packets are unchanged.

The live coordinator can request a query through its existing `defer` action. Example `request_json` value (JSON object encoded as a string in the role response):

```json
{"table_query":{"job_id":"open-581886944afd4deff97c0c66b978eefd","table":"trials","where":[{"field":"schedule","op":"eq","value":"alternating"}],"group_by":["context_mode","context_scale","learning_rate"],"aggregates":[{"field":"active_gain_mean","op":"mean","as_name":"active"},{"field":"inactive_gain_mean","op":"mean","as_name":"inactive"}],"limit":20}}
```

The companion answers through a later normal inbox packet and records the exact decision hash, plan index, source identity, result and coverage under `query_results`. No extra model reviewer or training job is used. Native future controllers can use the same object under `analyze`, with `parent` selecting that completed job.

Prior review questions, interpretations, incomplete-coverage flags and requested follow-ups are indexed in `question_memory`. Closure is never inferred merely from a review or an inclusion receipt; scientific interpretation remains the coordinator's job. This index supplements the existing durable review cache rather than replacing it.

The automatic dashboard shows the largest completed sweep by trial count and recency, never by favorable outcomes. It provides the complete alternating-context factorial overview when it fits, with other controls and per-seed/order records available through queries. Explicit limits apply to inbox previews; full data remain saved. No new strict gate forces the PI to query or prevents it from conducting a useful experiment.

## Validation and operation

200 tests passed across the table/query adapter, open controller, role runner and prior benchmark suites. Tests cover all72trials, last-trial negative outcomes, failed/missing reports, grouping and paging, forbidden executable inputs, hash mutations, zero-reviewer native queries, preservation in compact history, immutable export, idempotent live queries, original message preservation and unchanged SQLite bytes in the fixture.

Live validation extracted trial counts1/72/72/8, including6,048gradient-intervention rows for the longer sweep. The first extraction/publication used1.16CPU seconds and1.19wall seconds, with zero model calls or numerical jobs. Static authority hashes before/after matched for START, definition, authorization, protocol and all existing artifact manifests. See `LIVE_VALIDATION.json`. A second dashboard check confirms all9alternating factorial groups are delivered, including both recurrent and readout conditions; it is not just the first page of the old report.

The companion runs from `/workspace/srn-evidence-tables-code-v1` against `/workspace/work/srn-behavior-baseline24-v1`. Its status, measured extraction CPU time, errors and source index are in `research_records/evidence_tables_v1/COMPANION.json`; its liveness is in `HEARTBEAT.json`. Existing durable backups automatically include this journal and derived CSV/JSON through the research-record directory. The baseline's original admission deadline and completion grace remain unchanged. The companion exits after completion/drain or the existing grace deadline.

Remaining limits: schemas are recognized explicitly rather than guessed from arbitrary nested metrics; unsupported artifacts get an extraction error, not fabricated results. Ordinary host arithmetic does not independently validate reported training trajectories or optimizer updates. Equal-total-update control rows retain their actual exposure counts and must not be called exposure-matched. Full source files, failures and adverse outcomes remain available for reconstruction.
