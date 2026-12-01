# Research logging and artifact preservation audit

This update documents the existing open research workflow. It does not change its experiment actions, search strategy, roles, neural objectives, evaluator, acceptance criteria, quota or deadline. No model or training calls were launched for validation.

## Existing functionality and gaps

| Area | Already present | Gap and amendment |
| --- | --- | --- |
| Proposals and reasoning | Immutable inputs, PI decisions, role replies, hypotheses, alternatives, reasons and outcome criteria | Versioned experiment IDs and sealed pre-execution notes now link motivation, changes, rationale, metric predictions and interpretation criteria. Original rejected author replies and unexecuted plans remain indexed. |
| Results and interpretation | Job ledger, raw returns/predictions, independent CE scores, critic/PI replies and content-cached reviews | Host observations and agent interpretations have separate records. Existing critic/PI turns compare predictions with results and record supported / partially_supported / contradicted / inconclusive, plus implications. No extra reviewer call or scientific acceptance gate is introduced. |
| Configuration and lineage | Immutable program/source identities, arbitrary request settings, parent jobs, training/evaluation hashes, checkpoints and auxiliary reports | A single lookup joins proposals, physical jobs, sources, configuration declarations, inputs, raw artifacts, metrics and receipts. Fresh execution records also capture baseline source references, pinned image and dependency versions. |
| Costs and interruptions | Signed CPU/wall/process/cleanup receipts and actual role-token ledger, including unknown usage | Available failure/interruption evidence is indexed, never retried by this feature. Shared round-level token costs remain shared; no invented per-experiment charge or currency estimate. |
| Storage | 64 MiB per worker, 10 GiB study admission ceiling, free-space floor, no score-based model pruning; completed CLI snapshots already shared; legacy trace compression exists | Completed experiment artifacts now also share identical bytes through hard links. Every original artifact path/hash remains valid. No checkpoint is deleted. The legacy trace compactor remains available for its registered trace format; it is not applied blindly to open artifacts. |

## Preservation policy

All successful, unsuccessful, diagnostic and unexecuted proposals are retained. A lower score is never a deletion reason. The SQLite job/program/cost ledger and existing artifact directories remain authoritative; `research_records` is an append-only cross-reference layer, not a formal candidate archive.

Each numerical job records its exact program snapshot, supplied request, parent, pinned training/evaluation identities, environment references, execution status, artifacts and CPU receipts. Raw probability vectors remain in the evaluation job's `artifacts/RETURN.json`; host-derived metrics remain in versioned evaluation reports. Checkpoints and training histories retain their original paths. Failed and interrupted attempts keep whatever bytes were captured, even if incomplete.

Future program authors are instructed to save `RESEARCH_METADATA.json` with complete effective architecture (including dimensions, activations, recurrence and parameterization), training hyperparameters and schedule, initialization parameters, seeds/RNG, input representation, objective, dataset generation/version, dependency versions, and optimizer/data-cursor continuation state. Save raw behavioral measurements and histories as artifacts, and declare checkpoint filenames using the existing interface. Configuration declarations and program-generated histories remain untrusted until reviewed against source and data.

If a checkpoint cannot fit the existing worker envelope, record `storage_omissions` naming each unsaved item and its reason, plus enough settings/state to reconstruct it where feasible. Missing or incomplete metadata is a visible completeness limitation, not a new behavioral rejection. This implementation does not automatically discard checkpoints or relax storage admission. If storage becomes prohibitive, an explicit documented decision is required; no reconstruction guarantee is made when seeds, random state or other information were never saved.

## Integrity and timing

New predictions are sealed before any plan executes. Fresh execution-start records also hash-link the pre-execution proposals. IDs are `exp-r000250-p00` for a PI plan and `open-…` for a physical job. Repeating an identical completed request links existing execution; it is explicitly not a new prospective replicate. Parent job IDs preserve lineage, and every program revision retains its own source snapshot.

Records use exclusive publication, fsync, read-only files and SHA256 envelopes. Later observations and interpretations append new records. Closed-round manifests hash-link original replies, proposals, outcomes and available execution records. Reads can recursively verify references; overwrite attempts are rejected and modified source/artifact bytes fail verification. This is application-level integrity, not external timestamp certification or protection against a privileged host owner rewriting every anchor.

Historical indexing never backfills invented predictions or hypothesis verdicts. Existing free-text reasons/outcome criteria and original critic/PI/review files are linked as historical evidence. Their index creation time is not presented as pre-registration. Unstructured historical assessments remain unclassified rather than being guessed from favorable scores.

## Validation and observed coverage

The [saved-data audit receipt](receipts/SAVED_AUDIT.json) records the audited snapshot: 100 jobs (76 completed, 24 failed), 552 artifact files, 100 exact source matches, and 30 saved CE reports independently recalculated from archived probability vectors and the matching evaluator inputs. All checked hashes and CE values matched. The audit verified 447 proposal/author records. It reported 29 jobs with checkpoint-named files; this is file coverage, not a count of distinct validated trained networks. Diagnostic/evaluation jobs need not contain a trained model.

The audit took about 0.8 seconds. Historical indexing occupied about 14 MiB at that snapshot. [Storage sharing](receipts/STORAGE.json) reclaimed about 5.0 MiB across 426 duplicate artifact paths while discarding zero artifacts. The active controller continued progressing during the read-only audit. These are measurements on the saved run, not a guarantee of fixed overhead at every scale.

[Offline regression](GREEN.log) covers pre-execution ordering, successful and failed results, interruption with unknown CPU, immutable records, artifact tampering, retrieval/export, rejected plans, historical read-only indexing, completed-request reuse, shared checkpoint preservation, logging schema compatibility, and the unchanged count of agent turns. Fixture plans use mocked numerical/model transports; no network, paid model calls, or scientific retraining are needed. Existing open/legacy workflow suites are included. RED evidence is retained in [RED.log](RED.log).

The one historically acknowledged unknown token-usage hold stays unknown; this update does not reconstruct or reset it. Exact optimizer-step accounting for arbitrary agent code remains unverified. Dependency versions are captured, but binary dependencies and the Docker image are not copied into every experiment bundle. Checkpoints are opaque host-side files; loading and semantic reconstruction must use an appropriately isolated compatible runtime. Historical missing configuration/history fields cannot be recovered merely by adding logging.

## Retrieval and reconstruction

From the repository, with the saved run mounted at `$RUN`:

```bash
PYTHONPATH=.:src python -m experiments.cloud_open_research_v1.records show \
  --out "$RUN" --experiment exp-r000001-p00
PYTHONPATH=.:src python -m experiments.cloud_open_research_v1.records verify \
  --out "$RUN" --experiment open-a844b88b1dff5cb5fe67f6f4ef058a29
PYTHONPATH=.:src python -m experiments.cloud_open_research_v1.records export \
  --out "$RUN" --experiment exp-r000001-p00 --destination /tmp/experiment-export
PYTHONPATH=.:src python -m experiments.cloud_open_research_v1.records audit --out "$RUN"
```

`export` creates a new directory with a machine-readable `EXPERIMENT.json` envelope and hash-verified referenced files, including exact program source, inputs, checkpoints and raw outputs where retained. It never scans authentication homes. Follow `parent_job` / `parent_experiment_ids` and export parents too when an extension or evaluation depends on them. Use the recorded pinned image and dependencies to restore the original program in isolation. Review explicit settings and continuation/RNG state before claiming reproducibility; verification checks identity, not numerical equivalence, and these commands never rerun training.

Use `research_records/proposals/*.json` to enumerate logical experiments; `research_records/executions/<job>/` holds execution starts and observation history. `interpretations/<experiment>/` holds append-only agent assessments. Original scientific files remain under `open_programs`, `open_rounds`, `open_attempts` and `open_evaluations*`. `import-history --out "$RUN"` can index missing saved records using read-only SQLite; it does not manufacture prospective timestamps, change budgets or launch work. Store the run or exported bundles on durable storage: the live Cloud filesystem alone is not an off-machine backup.

## Activation on the ongoing run

The coordinator stopped with no plans at round249 for the requested maintenance. [Activation](receipts/ACTIVATION.json) pinned commit `1501c15` and resumed at250, preserving all100 existing job rows, all existing CPU rows, the unknown-usage hold, allowance, original start/deadlines, and scientific configuration. The fulfilled one-shot maintenance directive was archived byte-for-byte with its packet/reply/resolution evidence so it cannot request another pause. A fresh critic reply then used the new assessment schema during the normal ongoing run. [Saved success/failure exports](receipts/RETRIEVAL_EXPORT_VALIDATION.json) verified retrieval without loading models or repeating training.
