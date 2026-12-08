# Human-task-matched SRN lab retrospective

The lab recovered important qualitative ingredients of the target behavior, but a full replication of the human findings is not established. A shared simple recurrent network learned preferentially in the practiced context and showed larger absolute block-boundary discontinuities when contexts alternated. Substantial transfer remained; the model did not capture the initial human alternating-condition slowdown. It did not recover or test the original paper's initialization-scale mechanism.

This is a saved-data, post-hoc descriptive audit. No training, model calls, heldout evaluations, or human-data fits were run for it.

## What was run

This report covers only /workspace/work/srn-human-matched-v1. It does not pool the earlier behavior-only cohort.

There were 15 training jobs and 15 evaluation attempts (14 successful, one failed). The saved traces contain 647 complete model schedules, of which 646 have unique primary trajectories. These are combinations of settings, seeds and control conditions, not 646 independent experiments. Explicit seed labels span 0–23; a fixed setting has fewer independent seed replications. One assay-on/off pair shares an exactly identical primary trajectory and is counted once in scientific summaries.

The final complete factorial contained 40 schedules: four context-feature settings × two fresh seeds (22/23) × five conditions. Conditions were A-first alternating, B-first alternating, A only, B only, and no context. The final model family used a shared 12-unit tanh SRN, shared output head and identical sequence/targets in both contexts. The agents varied additive context cues and context-modulated symbol inputs. They did not vary the initial weight scale used in the paper's mechanism.

The task matched ten blocks of ten sequences, excluded the first sequence of each block from primary curves, and modeled ten-second breaks without weight updates. Prediction cross-entropy (CE) is a performance analogue, not human response time. Human familiarization and advance awareness of the alternating condition are not fully modeled.

## What the saved evidence supports

1. **Preferential learning is possible in a shared SRN.** In the combined-feature setting at learning rate 0.06, six distinct seeds with identical source/configuration showed mean late-block CE improvements of 0.0801 in the practiced context and 0.0344 in the other context. Both alternating starting orders were averaged within each seed before summarizing seeds. Practicing one context therefore helped it more, while also helping the other context.

2. **Context features enlarge the paper's absolute boundary metric.** For those same six seeds, the alternating/single-context ratio of mean absolute discontinuities averaged 4.22, with seed values 1.91–7.74. The archived human ratio is approximately 2.03. These ratios are descriptive: the observables, participants, uncertainty and learning trajectories differ. They do not establish a quantitative human fit. Small control discontinuities can enlarge the ratio; raw values are retained.

3. **The null controls work.** With both context features zero, A and B probes were identical and the boundary ratio was exactly 1. Additive cues alone produced some preferential learning and boundary enlargement. Context-modulated symbol inputs produced stronger selectivity in the inspected fixed settings. Neither observation proves that one manipulation is uniquely necessary.

4. **Matched intervention evidence supports local learning specificity.** There are 306 auxiliary one-update assay records: 102 each for A-update, B-update and no-update. All no-update branches had exactly unchanged logged probabilities. Before-probability hashes match across each three-branch comparison. In the final combined-feature cell, all 20 updated branches at block 8 favored the updated context. These include controls and directions within seeds; they are not 20 independent replications. State-restoration flags are all true, but remain program-reported. This audit independently recomputed the CE changes from saved probabilities, not the optimizer execution itself.

5. **The primary trajectory is unaffected by one tested assay toggle.** The matched assay-on/off pair produced exactly identical primary sequences and block probes. This is an isolation check, not new scientific replication.

## What remains unconfirmed

- **Independent context-specific skills or separate representations:** the unpracticed context still received substantial benefit. In the combined-feature 0.06 setting, its average improvement was about 43% of practiced-context improvement. This descriptive fraction is not a fitted latent coupling parameter. No hidden-state geometry, latent-state model comparison or independent-skills test was performed.
- **The full human curve pattern:** the model's first-block alternating and corresponding single-context losses were exactly equal in all 258 matched comparisons. It cannot explain the human alternating group's initial slowdown through this implementation. It also lacks a fitted RT mapping.
- **A uniform signed switching impairment:** signed boundaries are mixed. The paper's primary metric is absolute discontinuity, so mixed signs do not invalidate that metric, but absolute jumps alone do not establish a causal switching cost.
- **Recovery of the paper's particular mechanism:** the new feature encoding partly supplies context-specific sensory separation. The shared recurrent model may exploit this. That differs from demonstrating that the original initialization-scale × context interaction was independently rediscovered.
- **Confirmatory human replication:** this was an adaptive search, followed by a retrospective. Fresh seeds support repeatability of specific settings, but no private heldout test, preregistered success decision, human raw-data refit, or formal cross-model inference was performed.

## Comparison figures

- **paper_comparison.png / .pdf / .svg** juxtapose archived Figure 4C with the final combined-feature model curves, then show all four fixed feature cells at learning rate 0.06. Dots are trained seeds, not blocks. The illustrative curves use final seeds 22/23; quantitative summaries use every matching seed of the same program/configuration.
- **final_factorial_all_cells** shows all four final settings, both orders, and all five boundary controls. It prevents selecting only the most favorable cell.
- **overall_learning_comparison** juxtaposes archived Figure 4B with model group curves and makes the missing initial alternating-condition slowdown visible.

Human panels are rendered from page 15 of the archived manuscript, including observations and fitted curves where originally shown. They are not digitized raw human observations. The boundary summary CSV matches its registered SHA-256 in the paper release manifest. Human source: Gupta & Taylor, *Same Movements, Different Skills: How Context Shapes Learning in Humans and Neural Networks*, https://doi.org/10.64898/2026.11.08.764653.

## Operational assessment

The run reached its original wall-clock ceiling and completed; this was not a controller crash. It made 281 reconciled model calls and ended at 25% reported weekly usage. The final scientific backup is commit 5bd5c1a74ffb9e045c4c30fe6810f13403fad43f on srn-human-matched-archive-v1. Administrative round labels do not measure independent scientific work.

The system successfully generated revised programs, fresh-seed controls and matched assays. Its bottlenecks included one early program ignoring the requested grid, one missing-config evaluation failure, and difficulty getting complete saved-data comparisons into coordinator-visible replies. The final coordinator had not produced this integrated synthesis. More discussion rounds were not equivalent to more new numerical evidence.

A final timed-out preflight left a new unresolved 120-CPU-second reservation, in addition to the historical 80-second hold. Cleanup was reported verified; actual CPU accounting for that preflight remains unknown. This audit preserved both holds and all budget/deadline records. It did not restart anything or repair accounting.

## Integrity, retrieval and reconstruction

Artifacts were looked up by job ID and verified against their saved artifact manifests. Registered program sources were checked against job source hashes. Primary CE, signed/absolute boundaries and probe gains were recomputed directly from saved probabilities and agreed with saved host audits to 1e-12. All analyzed schedules contain 100 sequence records. In 115 full five-condition sets, initialization artifact bytes are identical across conditions. Fourteen earlier sets have matching declared initialization hashes but lack independently inspected initialization blobs.

The two independent arithmetic unit tests pass. Protected run inputs were hashed before/after analysis and remained unchanged. No checkpoint was deserialized or executed. Optimizer/update counts remain program-reported.

AUDIT.json lists input paths/hashes, scope, duplicates and protected inputs. trials.csv maps every schedule to job, program/source hash, configuration and seed. sequences.csv, learning.csv, boundaries.csv and assays.csv retain complete derived rows. fixed_setting_seed_comparisons.csv retains per-seed paired controls; fixed_setting_summary.csv provides descriptive aggregates. job_inventory.json preserves failed/ignored-grid context, and source JSON snapshots preserve registered program text. The bundle includes the analysis scripts and tests, plus a SHA-256 product manifest. The sealed run and scientific backup retain original checkpoints and raw probability artifacts for deeper reconstruction; the analysis bundle does not duplicate these large files.

To regenerate from the same workspace, run the following from the analysis checkout:
    PYTHONPATH=.:src python3 -m experiments.srn_human_retrospective_v1.analyze --run /workspace/work/srn-human-matched-v1 --out NEW_OUTPUT_DIRECTORY --paper /workspace/paper-recovery-reference-v1
Then call experiments.srn_human_retrospective_v1.figures.figures(NEW_OUTPUT_DIRECTORY, PAPER_CHECKOUT).
Dependencies are Python, pandas, numpy, matplotlib and PyMuPDF; the tests use pytest.
