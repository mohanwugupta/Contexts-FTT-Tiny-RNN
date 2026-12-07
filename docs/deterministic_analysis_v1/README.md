# Deterministic analysis v1

Future catalogue preparations pin `deterministic_analysis_version=deterministic-analysis-v1` in definition and RUN_MANIFEST. No active/completed study is migrated. Existing roles, scientific objectives, privacy boundaries, clocks, resource limits and unknown-usage holds remain authoritative.

## What changed

- A shared `trial_identity` adapter recognizes explicit configuration aliases and parameter objects. Tables, saved summaries and boundary comparisons use it. Conflicting labels remain unknown; trial-name prefixes never establish identity. Parameter mismatches prevent matched-control claims.
- Focused analyst prompts provide argument schemas directly. Help is cached documentation, not a new scientific measurement, and duplicate documentation alone does not trigger scientific stagnation. Existing deadline/resource enforcement and substantive no-progress handoffs remain.
- Exact delivered scientific packets are registered by question/job scope with immutable source/hash citations. Analysts can select delivered or locally acquired evidence handles. Unknown or wrong-scope packets remain invalid. A citation is not proof of scientific validity or complete inspection.
- Critic and PI response schemas offer host-issued report handles. The host binds question, report and comparison identities. Stale handles and contradictory manually supplied identities fail; legacy saved responses remain readable.
- `behavior-query` provides typed, deterministic saved-data arithmetic. An explicit PI request computes once before the existing analyst turn, without another model/role or training job. The ordinary CPU ledger meters host work, including failed operations; interrupted reservations are not guessed away.
- Analysis state preserves the requested operation, hash-linked answer, computation coverage, transport completeness, unresolved requirements and exact next retrieval command. The report seals this state for critic/PI review. Explicit same-program/job follow-ups inherit verified evidence and operations. Prose similarity never silently merges scientific questions.

## Typed request

The existing analyst tool accepts `kind=behavior-query` and a JSON object string in `payload_json`. PI can place the same object under `request_json.saved_behavior_query` in an `analyze` plan whose parent equals job_id. Actual saved IDs replace this example:

```json
{
  "job_id": "saved-job",
  "selection": {"configurations": [0], "seeds": [1, 2, 3]},
  "windows": {"early": [1, 5], "late": [6, 10]},
  "metrics": ["identity", "learning", "boundaries", "trajectories"]
}
```

Selectors are configurations, seeds, conditions or exact trial_ids. Windows use inclusive bounds within blocks1–10; an explicitly contiguous block list is normalized to equivalent bounds. Noncontiguous/ambiguous lists are rejected, never filled in silently. Metrics outside the supported enum are explicitly unsupported. Investigators choose the selection, windows, contrast and interpretation.

The host returns selected identities/effective parameters, per-trial/window signed gains and starting losses, deterioration/reversal counts and block records, sequence2–10 block CE, mean absolute and mean signed boundaries, and matched A_only/B_only/NoContext contrasts. A boundary uses incoming sequence2 minus previous sequence10; abs is applied per boundary before averaging. Boundary windows omit block1, which has no preceding block. NoContext active-context gains are explicitly not applicable; A/B gains remain available. Block matching is not equal context-exposure matching. These values do not measure motor RT or establish a causal mechanism.

Expected coverage comes from explicit selectors plus the saved design. Without sufficient design information, expected coverage remains unknown. Missing/duplicate trials, missing numeric measurements, incomplete schedules, unknown initialization and conflicting parameters remain visible; unavailable contrasts are null, not zero. The result never chooses a winner, threshold, scientific verdict or new direction.

The compact response contains all selected summary rows, trajectories and adverse block events in full-precision columnar tables, not just the first configurations. Full per-block details remain in the hash-linked retained result, indexed by full_row_index. Larger outputs still use existing lossless paging; transport completion and computational coverage are distinct.

CLI, exporting outside the scientific run:

```sh
scripts/lab behavior-query --run /path/to/existing/run \
  --request-json '{"job_id":"saved-job","selection":{"configurations":[0]},"windows":{"early":[2,5]},"metrics":["identity","boundaries"]}' \
  --out /path/outside/run/fresh-export
```

For ownership, use `analysis_owner_id` with the exact question and explicit reanalysis_reason to resume a paused owner. Use `followup_owner_id` for a new explicitly linked question on the same program/job and comparator scope. Evidence/hash verification remains mandatory. Completed results and original failed records are immutable.

## Validation and limitations

Fixtures cover scoped delivered citations, conflicting/stale identities, equivalent windows, incomplete/missing/adverse data, parameter-mismatched controls, explicit follow-ups, CPU reconciliation and the complete request → computation → analyst → independent review → PI disposition path. Synthetic judgments exercise wiring only; they are not scientific adjudications.

A read-only replay of the completed pilot answers the earlier candidate-selection request with15 intended trials, three seeds, five conditions,30 window rows and36 matched-control comparisons. The compact response fits its first transport page; the original ledger is unchanged. This verifies deterministic arithmetic/delivery over retained data, not agent adoption, scientific benefit or a new live experiment.
