# Cumulative evidence and experimental decision flow

Fresh open preparations enable `research_cycle_version=evidence-cycle-v1`. Existing prepared definitions, source pins, frozen INPUT packets and completed campaigns are unchanged. No automatic migration or launch is supplied.

## What changed

`research_cycle.py` derives a source-linked board from existing sealed `research_records`, `open_jobs`, saved artifact manifests and review history. It separates original predictions and recording times, numerical observations, model interpretations/assessments, unresolved questions and local engineering repairs. Every executed job and every saved proposal remains retrievable, including failure, rejection and no-execution outcomes. Program hypotheses and alternatives accompany observations. Original predictions are never rewritten.

PI and critic receive a compact view in their existing turns. The full index/snapshots remain saved; omitted previews and index entries are counted explicitly. Older results can be retrieved using the existing artifact/source interface. No additional model role or routine review call is introduced.

Plans can describe competing explanations and their distinct metric predictions through `request_json.research_design`. The design includes the question, what supported/contradicted/inconclusive results would imply, a stage and rationale for advancing or skipping stages. Corresponding metric predictions belong in the existing sealed `research_log`. Missing design fields produce advisories, never rejection. Methods, pretraining and architecture choices remain open within the existing scientific scope.

Suggested stages are interface check, cheap pilot, development and independent replication. Confirmation remains separately unauthorized; a planning label cannot enable it. Interface checks run through existing restricted numerical execution, never through host imports. The existing PI decides whether to repair, gather evidence or change branch. A `repair_of` reference links a newly identified follow-up to a failed job/proposal; a completed follow-up closes only the runtime issue, not the scientific question. Nothing automatically retries a failed/unknown call, clears a reservation, extends time or weakens isolation.

Saved-result summaries compute cross-entropy from archived probabilities and the hash-matched host evaluation inputs without rerunning a model. Auxiliary summaries compute context loss gains, active/inactive gain contrasts and signed switched-versus-repeat destination CE from matched raw pairs. Negative differences and context names remain intact. They report unknown parameter-freeze status rather than infer it. Program-reported data do not become independently validated experiments through arithmetic. No behavioral acceptance criteria, dataset, evaluator, target or reward was changed.

The productivity counter now recognizes `completed_optimizer_updates_this_run`, as well as older field names. Conflicting, invalid or unavailable counts remain unknown; counts remain program-reported rather than an enforced optimizer meter. Extraction jobs without a count are not automatically called training or zero-update diagnostics.

## Preservation and storage

Completed rounds seal `research_cycle/rounds/NNNNNN.json`; unchanged cards reuse the existing content-addressed research-record snapshot store. `EVIDENCE_BOARD.json` is only a rolling pointer. Full raw histories/checkpoints are referenced, not copied into each snapshot. A conflicting write to a sealed round fails visibly. No ranking/pruning/candidate archive was added.

Readers process only bounded, regular, hash-verified JSON artifacts (8 MiB per summary input); larger artifacts stay available through existing paged retrieval. Malformed auxiliary measurements are reported as unavailable rather than blocking planning. Artifact hash disagreement is visible and the affected values are excluded; existing mandatory integrity/isolation/accounting policies still apply. No checkpoint is unpickled and no agent source is imported.

## Read-only historical export

```bash
PYTHONPATH=.:src python -m experiments.cloud_open_research_v1.research_cycle \
  --run /path/to/completed-run --destination /path/to/new-analysis-directory
```

The destination must be new and outside the campaign. The database is opened `mode=ro`, with a consistent read transaction. The export writes only the derived full board and compact context to the new destination. It does not create a campaign or reconstruct any ledger.

## Limits and validation

This implements decision support, not proof of improved scientific throughput. Competing predictions and stage progression are guidance, not a new experimental grammar. Independent seeds cannot be inferred from trial labels alone. Host endpoint scores do not establish selective learning, transient switching, representation separation or held-out generalization. Existing proposal-chain verification has a historical container-path portability issue; this feature does not claim to repair or certify those references.

See RED/GREEN/regression logs and `VALIDATION.json`. New tests cover matched/unmatched switching pairs, negative signs, separate interpretations, altered/symlinked artifacts, unknown counts, local repairs, immutable snapshots, snapshot reuse, read-only export, existing-turn integration and preserved confirmation restrictions. All validation uses saved artifacts or fixtures; no live role or new neural experiment is launched.

The paper-recovery benchmark is designed separately in [KNOWN_RESULT_RECOVERY.md](KNOWN_RESULT_RECOVERY.md); the separately authorized [calibration pilot](../known_result_pilot_v1/REPORT.md) is now complete. It was not substituted for the linear-activation research task.
