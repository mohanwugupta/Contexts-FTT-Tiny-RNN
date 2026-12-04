# Analysis access v2

The verified600row learning request and540row boundary request were rejected solely by a200row page cap. A second20KB response cap could remove rows after an accepted request. Source metadata needed for matched comparisons also existed in raw human traces but was not exposed as table columns.

## Changes

- No fixed row/page/column/filter/membership/group/aggregate count limits. Omit limit or use null/"all" for the complete selected table. Explicit numeric limits are honored, naturally bounded by existing rows. No20KB result truncation.
- Full requested rows and descriptive numerical statistics are retained in immutable JSON and CSV exports, cached by result identity. Matrix inbox previews report full-result versus preview coverage and offer grouping/paging; presentation size does not invalidate computation or stop the service.
- Human tables expose explicit setting_index, config_* model-spec fields, initialization identity and declared reset policy from the source trace. Settings are never guessed from trial names.
- A new query-engine version re-evaluates saved read-only requests once, including old failed/byte-truncated requests, into new receipts with supersedes links. Old receipts remain byte-identical. This is not a model, optimizer, training or ledger retry.
- Ordinary wide responses use retained exports/compact summaries and actionable presentation guidance. Oversized query specifications no longer crash the whole companion. Additive AGENTS.md operating guidance records this policy for future implementation.

The live frozen controller, study definition, target, evaluator, source artifacts, budgets, weekly accounting and original deadline are unchanged. Only the analysis companion is replaced. Security/integrity restrictions remain: no arbitrary Python/SQL execution, no paths beyond verified scientific artifacts, no credential access, no checkpoint deserialization, no source-hash bypass, no containment/accounting changes. Source JSON reading retains the existing64MiB numerical artifact budget as a memory/resource bound; it is not a query row cap.

## Usage

```json
{"table_query":{"job_id":"<saved-job>","table":"human_learning","limit":"all"}}
```

Use the existing defer action. For compact model-visible comparisons, group/filter over all saved rows (e.g. setting_index/config_*, seed, condition and late block ranges), then request appropriate aggregates. Both full original rows and aggregate results remain retrievable. Numeric summaries are descriptive over requested rows, not independent-seed inference, a scientific verdict or a reward.

Exports: research_records/evidence_tables_v1/query_exports/<result_identity>/RESULT.json and ROWS.csv. Versioned answers: query_results/<logical_query>-saved-query-v2.json. The rolling COMPANION.json query index points to current receipts; older failures remain available under their original paths.

## Validation

142core/deployed-path and new tests passed. Tests cover600row output above20KB, all/null/default selectors, formerly restricted dimensions, negative values/full-result summaries, immutable repair of an old failed query, unchanged read-only SQLite, cached full exports, actual inbox-budget delivery and explicit metadata provenance. Native-controller tests for unactivated functionality remain excluded as before.

Actual saved-data validation returned all600learning rows and all540boundary rows, including the last trial and all six explicit settings, from open-edc09ec8e6b985f5f022b0dc27ba06c9. No model or training request was made for that validation. Activation uses the existing service lock and graceful companion handoff, leaving in-flight controller roles alone.

Recovery hardening: full CSV exports publish atomically. If a process stops after sealing a response but before updating COMPANION.json, the next cycle reuses the sealed response and its original timestamp instead of trying to overwrite it. A dedicated interruption regression passed alongside the adapter tests.

Unambiguous shorthand is accepted: where={"condition":"alternating_A"} means equality filters; a single field/op/value filter object, null filters, one column/group name and one aggregate object are normalized. Query engine saved-query-v3 creates another versioned receipt when repairing these former format-only failures; v2 and legacy errors remain preserved. Unsupported/ambiguous operations still receive local feedback rather than executing code.

Large-result preview construction now uses logarithmic prefix search rather than repeatedly serializing every descending prefix. This keeps complete large results usable without introducing a replacement row cap; a deterministic regression bounds serialization calls for1024rows.
