# Saved evidence and declarative predictions

`diagnostics.build_evidence_packet(root, history=None)` returns a saved-only prompt packet, bounded to 10,000 JSON characters. It summarizes DEFAULT and the last two registered nodes at update0, the first saved positive checkpoint, and330. The packet identifies available exact queries and saved sources; absent results stay unassessed. `history` is an integration-compatible argument and does not authorize additional files or computation.

`diagnostics.execute_requests(root, requests, round_number=None)` accepts one to twelve requests. Allowed fields are `kind`, `candidate_id`, optional `update` (integer0–330), and optional `cue` (`A`, `B`, `C`, `Mixed-average`, `NoContext`). Candidate IDs must be Store nodes or the explicit `matched-control` DEFAULT alias.

| Kind | Saved evidence returned |
| --- | --- |
| `candidate_summary` | Registered config, checkpoint availability, initial/first/endpoint cells and competence |
| `checkpoint_metrics` | Actual seed/task/cue/checkpoint CE, accuracy and saved integer correct counts |
| `competence_breakdown` | Per-context saved CE/correct/useful values, original criterion and exact prior identities |
| `bias_controls` | Static readout metrics, saved predicted/target class frequencies, empirical constant-predictor CE floor and uniform four-class CE |
| `paired_gains` | Signed candidate-minus-DEFAULT CE/accuracy cells with explicit unmatched counts |

Only completed jobs are consulted. Config equality resolves cache aliases, including imported jobs. Competence matches the model/prior portion because target-only operators cannot alter the same prior evidence. Shared prior identities do not add independent replicates. Pairing requires seed, task ID, actual task-content hash, evaluator identity, checkpoint and physical cue. Ambiguous duplicate cells are rejected. No `.pt` or pickle is opened.

Requests use read-only SQLite, fixed filenames, root containment checks, 1,024 job/node limits, 8MB per file, 64MB total, 200,000 CSV rows, eight wall seconds and five CPU seconds per Evidence instance. Source bytes and selected registry rows are hashed. Receipts include module SHA256, source SHA256s, read counts and observed timing. The compact packet carries a source-set digest and bounded examples; full query receipts carry every consulted source hash. Requests do not execute training, new rollouts, arbitrary expressions, SQL or filesystem paths. The floor diagnostic is descriptive and does not change an evaluator threshold.

`predictions.prediction_schema()` is an **array** schema for one to eight distinct specs. Each has `update`0–330, `metric` CE or accuracy, physical `cue`, `direction` less/greater, `aggregate` median, `compare` DEFAULT and `per_seed_criterion` all/majority. A requested missing checkpoint remains missing rather than substituted.

Integration order:

1. Register the validated candidate in Store without starting a job.
2. Call `register_predictions(root, candidate_id, specs)` once. This exclusively creates private `predictions/<id>/REGISTRATION.json`, including immutable config/spec hashes, capture time, evidence snapshot hash and matching already-attempted job IDs. A config alias with previous attempted or completed work is exploratory. Caller-provided timestamps are informational and cannot retroactively create registration.
3. Run authorized numerical work through the existing trusted worker.
4. Call `assess_predictions(root, candidate_id, specs, registration=record)`. It verifies the persisted record and hashes, pairs saved cells exactly and reports signed paired differences, paired medians, per-seed task medians and the number of independent seeds meeting the registered direction. All/majority criteria use those seed medians. Missing/nonfinite/unpaired cells force unassessed support; zero effects do not satisfy strict directions. Historical data without a verified prospective record is exploratory. The per-seed/task rows remain available for audit; no task-level confidence interval is constructed.

No authentication, model calls, threshold changes or training occur in either module. The existing campaign budget and deadline remain the controller's responsibility.

Validation: `test_deliberation_diagnostics.py` contains deterministic fixtures for request rejection, completed-only reads, negative effects, missing pairs, task identity mismatch, private exclusive registration, forged-record rejection and source containment. Set `CLOUD48_SAVED_EVIDENCE` to an existing run root for the optional read-only real-data test. RED and GREEN receipts are alongside this document.

Review update: the default sourcefacts packet now fits **5,000 UTF-8 bytes**; it deduplicates configuration details into config hashes and changes from DEFAULT. Competence summaries include original AND criterion, per-context CE/correct ranges and useful counts, and overall pass/planned probes. DEFAULT is explicitly not labeled a target-only intervention; `competence_shared_with_DEFAULT` identifies its shared prior contract separately.

Predictions additionally allow `ce_gain` and `accuracy_gain`. Each arm's CE gain is its own CE0 minus CEn, and accuracy gain is accn minus acc0. The paired gain contrast is candidate gain minus DEFAULT gain. Missing own-step0 observations leave gain unassessed. Raw `ce` and `accuracy` contrasts remain available separately, with all negative signs preserved.

Before delivering full query feedback to roles, use `compact_responses(root, responses, round_number=None, max_chars=6000)` (or its singular `compact_response` wrapper). The API saves every full exact response to a private content-addressed JSON artifact in `diagnostics/roundNN/` and returns its relative path and byte SHA256. A focused query normally preserves all eight exact paired seed/task cells. If a batch exceeds its character allowance, it explicitly marks raw rows omitted and supplies per-seed/cue medians; those broad medians may span updates, as the omission note states. If that remains too large, only artifact references survive, with an explicit numeric-omission notice. Full artifacts are never overwritten and retain exact cells plus every source hash. String enums/constants have explicit JSON Schema string types for provider structured-output compatibility.
