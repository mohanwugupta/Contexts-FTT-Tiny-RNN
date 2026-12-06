# Question fidelity v1

Future preparations only, based on review branch cbf8cfb. No stopped-study migration, restart, model/training call, replay, resource extension or historical accounting reconciliation is performed. New scaffolding preparations pin `question_fidelity_version=question-fidelity-v1` alongside decision-loop-v1; old role schemas remain unchanged.

## Exact comparison contract

The optional `request.comparison` is a comparison-v1 object with `metric`, `varies`, `held_fixed`, `match_keys`, `filters`, `windows`, `expected_cells`, and `version`. An exploratory question can leave it unspecified. The exact object and SHA256 travel with the question, tool output, analyst report, critic check and PI disposition. Analysts echo `answered_comparison_sha256`; critics/PI echo `comparison_sha256`. An analyst cannot conclude a question using another comparison identity. Owned saved-analysis commands inherit the question contract and return actionable feedback for explicit substitutions. Custom named metrics can be preserved without inventing their computation; unsupported tools return a limitation rather than a scientific verdict.

For cloned-update assays:

- `fixed_probe`: varies update_context; holds probe_context fixed; keys `["record","requested_updates"]`.
- `fixed_update`: varies probe_context; holds update_context fixed; same keys.
- Filters can explicitly select trial_id, block, when, configuration, seed or condition. Seed/condition metadata, when required, is read from the same job's hash-verified trace.
- `expected_cells` counts A/B contrast cells: two per matched snapshot–horizon pair. The output returns all four primary constituent gains, both named contrasts, starting-loss CEs and reported-versus-recomputed provenance. Additional NoContext gains remain visible.
- Exact pre-update A/B probabilities must agree across paired branches; cloning/optimizer and displacement-norm claims remain program-reported. Unknown, duplicate or missing branches cannot produce a complete reciprocal answer.
- Legacy `A_selectivity` and `B_selectivity` remain aliases for fixed_update, **not** fixed_probe. Old exports are not rewritten.

Example analyst payload:

```json
{"job_id":"saved-job","comparison":{"version":"comparison-v1","metric":"fixed_probe","varies":"update_context","held_fixed":"probe_context","match_keys":["record","requested_updates"],"filters":{},"windows":{},"expected_cells":240}}
```

Both `scripts/lab assay-summary` and `behavior-summary` accept `--comparison-json` with the same object. Their full and compact outputs distinguish discovery coverage, expected/matched cells, probability recomputation, reported-only rows, missing/duplicate branches and unequal starts. Top-level `complete` means answerable measurements, not merely a scanned directory. Disabled assays remain unrequested/unavailable evidence, not negative findings. Without an explicit expected count, cloned-assay completeness is limited to observed records and labeled accordingly.

For boundary controls use metric `absolute_boundary_controls`, varies `condition`, held_fixed `seed_configuration_block`, keys `["seed","configuration","block"]`. Named windows contain inclusive block bounds. Comparison cells are restricted to their union, or all saved boundaries when windows are empty. Matching requires unique trial/control identities, matching initialization and complete schedules. Results retain individual reversals, ties, positive/negative signed changes, per-window counts and mean individual absolute changes. These are descriptive correlated cells, not independent experiments.

## Acknowledgement versus resolution

New PI dispositions additionally provide `followup_plan_indices` and `resolves_action_ids`. Request-analysis/schedule-experiment dispositions create immutable follow-up actions, even if their plan is missing, invalid, stopped or fails. Manager plan outcomes link actual proposal IDs/results; future PI context includes outstanding actions and failed attempts. Successfully scheduling/running work is not answering the question.

Only an explicit later accepted/revised PI claim can resolve an action, citing a new answering report with the same comparison and related question lineage (or linked follow-up analysis). The exact critic check must match. Unknown/unrelated/stale resolution references are feedback, not silent closure. Failed/missing plans do not trigger retries or block the rest of the controller.

Explicit reassignment of a paused question replaces supplied comparator IDs, refreshes initial evidence and any supplied comparison contract, clears stale repetition fingerprints and retains previous assignment source/hash and context. Old evidence/reports remain immutable and retrievable. A changed question/program still requires a distinct identity.

## Independent receipt and usage evidence

Malformed/missing/nonfinite/negative relay CPU receipts cannot prevent host receipt publication. Known role CPU, cleanup, timeout and isolation observations remain retained; relay CPU stays null and acceptance fails. Host receipt publication is atomic and the worker lock closes even on publication failure. Historical missing role/total CPU and tokens remain unknown.

New replies include call_id. Efficiency reporting requires a one-to-one usage-consistent mapping to reconciled ledger calls. Legacy mapping requires the exact retained request label and linked receipt, not filename/count inference alone. Duplicate, missing, extra, ambiguous or usage-mismatched replies invalidate the denominator, as do unresolved calls. Cached inputs remain included in input tokens; no monetary cost is inferred. External named evidence-linked adjudications remain necessary for scientific yield.

## Portable offline evaluation

```sh
PYTHONPATH=. python -m experiments.lab_tools_v1 question-replay \
  --bundle benchmarks/question_fidelity_v1 --out /tmp/new-question-replay
PYTHONPATH=. python -m pytest tests/question_fidelity_v1 -q
```

The bundle contains published program probabilities, exact scientific PI requests, original artifact hashes, frozen arithmetic/claim limits and an input manifest. It needs no workspace study, provider call, model execution or authentication. The replay checks both genuine questions and missing/duplicate branches, unequal starting predictions, reported-only values and a swapped comparison. Scripted report/critic/PI functions exercise the real handoff and cumulative memory. Separately tested manager scenarios retain failed actions and refresh adverse comparators.

Golden arithmetic: 160 snapshot–horizon pairs; fixed_probe 320/320 positive, fixed_update316/320 positive. Boundaries:24/162 reversals (9 A_only,8 B_only,7 NoContext), no ties;43 positive and11 negative signed changes. Original PI windows2–5 and6–10 yield0.13085379028505392 and0.042214879977708814 mean absolute CE changes. Correcting27 to24 does not reject attenuation. These retrospective calculations were unfinished during the study; they do not show alternating training created the effect, a unique mechanism, independent representations, human RT agreement or a scaffolding advantage.

The replay reports tool arithmetic, scripted analyst use, scripted critic correction and scripted PI disposition separately. It does **not** measure live-agent judgment, blinded adjudication, efficiency improvement or scientific yield. That requires a separately authorized prospective evaluation.

Validation: **286 relevant checks passed**. [Frozen-input replay and validation evidence](docs/cloud_open_research_v1/question_fidelity_v1/VERIFICATION.json) records exact arithmetic, original protected-file hashes, source hashes, read-only usage identity results and separately metered offline preparation CPU. [Regression log](docs/cloud_open_research_v1/question_fidelity_v1/GREEN.txt) and RED evidence are retained. Framing's existing identity mapping verified; catalogue's remains incomplete because its unresolved call is still held. No historical usage was reconciled.
