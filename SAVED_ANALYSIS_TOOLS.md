# Saved analysis tools v1

Four complete saved-artifact computations share the existing lab CLI and persistent analyst command interface. They do not construct models, train, call an LLM, dispatch jobs, read credentials/heldout vaults, or write the accounting ledger. Only artifacts in an existing completed/failed job's published, hash-verified manifest can be read. All operations preserve unavailable/malformed/ambiguous outcomes. Generic JSON search never follows path strings.

## Commands

Run from this versioned checkout; exports must be outside the scientific run. Full JSON and nonempty row tables as CSV are written with hashes and no silent overwrite of changed results. Nested CSV cells contain exact JSON rather than flattened/truncated previews.

```sh
scripts/lab saved-compare --run RUN --left-job ENABLED --right-job DISABLED --checkpoints --out OUT
scripts/lab behavior-summary --run RUN --job JOB --out OUT
scripts/lab assay-summary --run RUN --job JOB --out OUT
scripts/lab evidence-locate --run RUN --job JOB --field update_assay --out OUT
```

`saved-compare`: default pairing keys are explicit configuration identity, seed and condition. Configuration uses the first available explicit config_index/config_id/configuration_id/setting_index/configuration/config value; no trial-ID parsing. Override with `--keys seed,condition,config_index` when appropriate. Missing identity, duplicate keys and unmatched trials are retained. Sequence rows match block/sequence/context; probes match block/before-or-after. All selected numeric elements are traversed, with first mismatch, mismatch count, maximum absolute difference, nonfinite count, row coverage and initialization identity. Empty or incomplete traces cannot certify equality: require all100 sequence rows and20 probes per pair and valid probability rows. Equally truncated artifacts are not a successful audit. Pairing does not prove all configuration fields or optimizer history equal; inspect source metadata. Exact equality does not use a retuned tolerance.

`--checkpoints` additionally uses per-trial explicit checkpoint references, manifest hashes and `torch.load(weights_only=True,map_location='cpu')`, without model construction or unsafe unpickling fallback. All safely loaded tensors are compared, including buffers or optimizer tensors if the checkpoint contains them. Serialization hashes are not numerical tensor equality. Unsupported legacy checkpoints remain unavailable; in the retained-data rehearsal, primary probabilities could be compared but legacy checkpoint globals prevented safe tensor loading. Never substitute a guessed tensor equality.

`behavior-summary`: extends the same host probability scorer used by existing `pattern-report`. Recomputes all sequence and probe CEs against the pinned human protocol. Emits10block means using exactly seq2–10, phases incoming blocks2–4/5–7/8–10, mean(abs(each boundary)) and mean signed boundary, signed active/inactive gains, starting losses, negative gains and reversals. Per-phase coverage and per-block expected9rows are explicit; partial phase means remain labeled incomplete. Joins A_only/B_only/NoContext controls by configuration and seed, reports matched initialization, control differences and comparison validity. Emits exposure-matched same-context CE differences using cumulative scored seq2–10 exposures; seq1 still belongs to the training protocol but is excluded from the performance average. No implicit model-to-RT transformation or automatic best-setting claim. Independent lab replication is not increased by these rows.

`assay-summary`: scans all published JSON for every nested update_assay and separate cloned-update records. Keeps exact artifact names and JSON paths. Cloned branches retain requested update horizons, incomplete/duplicate context pairing, reported clone integrity/norms and probability-recomputed A/B/NoContext gains; they are not equal-norm interventions. Disabled assays are availability records, not negative scientific evidence. Unknown assay schemas and malformed JSON are explicit coverage gaps. Exports branch identity/path, missing expected branches, starting losses, reported and probability-recomputed signed gains, context-minus-other gains, requested/actual displacement norms and norm recomputation from named_actual_displacement_tensors when present. Preserves gradient products and explicitly saved first-order predictions separately. Pairs raw_A/raw_B/equal_norm_A/equal_norm_B for compact comparisons and exact norm differences; variant names remain visible as branch rows with missing expected names rather than guessed semantics. Empty generic interventions tables do not imply absent assays. No causal boundary or independent-representation claim follows automatically.

`evidence-locate`: searches all published JSON field names case-insensitively for a requested substring. Returns full JSON paths, types, sizes, dictionary keys, bounded scalar examples and reference/content labels. Full scan and match counts are explicit. Presence of a field is not validation of its measurements.

## Analyst interface

The existing `kind` enum now accepts the same four operation names. Examples:

```json
{"kind":"saved-compare","payload_json":"{\"left_job\":\"enabled-job\",\"right_job\":\"disabled-job\",\"checkpoints\":true}"}
{"kind":"behavior-summary","payload_json":"{\"job_id\":\"saved-job\"}"}
{"kind":"assay-summary","payload_json":"{\"job_id\":\"saved-job\"}"}
{"kind":"evidence-locate","payload_json":"{\"job_id\":\"saved-job\",\"field\":\"update_assay\"}"}
```

The adapter performs the whole computation once and seals full results under the question's existing `artifacts/computed/` directory. It returns a compact summary with full retained source/hash. Large previews use the existing lossless transport with a separately retained preview identity. Use `kind=retained` selecting relevant full-result JSON paths, not repeated raw-artifact requests. The returned source hash describes exactly the saved computation and its input manifests. No prompt preview is presented as computational coverage.

No live scientific controller is hot-patched by installing these tools. Current A/B histories/source pins remain unchanged; updated analyst instructions take effect only when that version is explicitly prepared/deployed. Command-line saved-data reports are usable immediately from this checkout.

## Verification

Tests include late-array mismatch, NaN, shape mismatch, missing/duplicate trial keys, equally incomplete traces, mutated artifact hashes, negative gains, probability-vs-reported gain disagreement, hand-computed CE, absolute-before-mean, missing branches, safe tensor mismatch, complete CLI exports, unchanged ledger and retained-result access. The retained-data rehearsal checked10trial pairs,40complete schedules,20assay states/100branches and searched9JSON artifacts, with zero model calls/training and an unchanged closed-arm ledger. This establishes tool behavior on those saved artifacts, not scientific validity or a measured improvement in future analyst decisions.

## Question-fidelity additions

Saved-analysis-tools-v3 preserves fixed_probe and fixed_update as different named contrasts and verifies paired starting probabilities. Optional comparison-v1 inputs specify exact matching, filters, windows and expected cells (`--comparison-json` on the CLI). Discovery and measurement coverage are separate; compact `complete` means the requested answer is available. Existing A_selectivity/B_selectivity aliases still mean fixed_update. Behavior-summary now provides question-specific individual boundary/control comparisons, reversals, ties and window counts. See QUESTION_FIDELITY.md and the portable benchmarks/question_fidelity_v1 bundle.
