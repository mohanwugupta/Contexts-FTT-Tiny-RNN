# Saved-evidence delivery repair

Three concrete defects were reproduced:
1. Full query exports existed, but small text previews sometimes returned zero numerical rows, or only1–5rows from much larger requested slices.
2. Condition-list shorthand was evaluated as literal equality instead of membership.
3. Explicit configuration_index labels were not available through the common setting_index field.

The repair reuses the existing query engine, immutable exports, inbox, role prompt construction and ledger. Structured scientific payloads now carry columns/rows at full precision, including nested values and negative results. Short routing text remains separate. Complete requested slices are delivered when they fit a soft48KiB presentation target; larger slices automatically continue after an actual successful reconciled PI reply explicitly acknowledges an included page. At least one complete record is supplied even when large. No row/format rejection or scientific stop gate is added. Full exports stay available. Inclusion alone does not advance a page, and transport acknowledgement never declares scientific understanding or hypothesis support.

List shorthand is normalized to membership for scalar columns; explicit equality is unchanged. Original configuration labels remain present, with the alias source recorded. Conflicting labels remain unresolved instead of guessed. Empty filtered results report source counts and observed-value examples without silently relaxing filters. Human trial/row coverage is reported separately from legacy generic-report counts. Extractor/query versions are advanced; superseding results retain old answers and hashes.

Real saved-query replay recovered20,20,18and27rows from four previously empty queries.60-row requested slices formerly previewed as3/5rows are now delivered completely.540/600/5400-row slices remain complete in exports and honestly paginated in delivery. Tests verify original numeric values, negative signs, precision, nested data, oversized records, dataset-versus-slice completeness, duplicate pending queries, restart persistence and acknowledgement proof. An existing prompt-path test verifies that >6000characters of structured scientific data actually survives the normal inbox into the native role prompt.

No model/training/optimizer/evaluator/target/budget/deadline/credential changes are part of this repair. Controllers and candidate code stay frozen. The replacement is a versioned read-only companion, with the same original grace deadline, public scientific request/reply verification and sqlite mode=ro. Old messages, predictions, source artifacts, receipts and failures are retained.

The catalogue arm has already completed. Any live exposure in the framing arm is therefore a mid-run infrastructure intervention and prevents a clean causal attribution of an A/B difference solely to scaffolding. Record actual first inclusion and acknowledgement separately from deployment. No extra scientific run or extension is authorized by this repair.

## Deployment outcome

The framing controller independently blocked at round14 before the attempted live handoff: revision call round-0014-open_revision_0 exited3 without actual model-usage metadata. Its32000token unknown reservation remains; CPU and cleanup were reported. The controller was not restarted. Consequently no agent has consumed repaired delivery yet, and no improvement in scientific judgment is claimed.

Only the still-authorized read-only companion was replaced, retaining the original grace deadline. Actual inbox publication was verified: complete18-row and27-row boundary results and a paginated800-row learning result.42 relevant tests passed; two independently reproduced pre-existing native-analyze API cases remain excluded as documented by the inherited baseline failure log. Original START, definition, human protocol, training/evaluation files and accounting hold were verified unchanged. New repair outputs are durably backed up on the existing archive branch. The monitoring tasks now distinguish the superseded companion PID from the replacement and retain the blocked-run warning.

Both arms executed under old delivery before this repair. A later authorized continuation with repaired delivery must be labeled a new infrastructure phase; it cannot silently be treated as the original clean A/B comparison.
