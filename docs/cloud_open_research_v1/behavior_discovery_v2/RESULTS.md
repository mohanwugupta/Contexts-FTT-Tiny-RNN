# Behavioral-pattern SRN discovery: completed pilot

The stronger test recovered **partial behavioral signatures, not the full finding**. Agents received the paper's behavioral patterns and a next-symbol task, then wrote their own minimal SRN code. They received no paper source, fixed model recipe, winning settings or earlier results. The independently chosen implementation used 16 tanh units, one shared prediction head, signed context inputs and plain SGD (420 parameters). Model pretraining exposure cannot be excluded.

Two independent authors, a critic and coordinator completed two planning loops. The coordinator revised one implementation, then tested two initialization seeds in both starting orders. Four training jobs and four separate saved-checkpoint evaluations completed. Each training job contained alternating, context-blind, A-only and B-only control networks from matched reported initial tensors; these are four experiments with two independent seeds, not sixteen independent replications. Each ran 640 primary steps per control and saved its checkpoint, initial states, optimizer/RNG state, configuration, raw history and diagnostics. The program reports 10,312 optimizer updates including auxiliary branches; this is not an independent optimizer meter.

| Seed | First context | Host endpoint CE | Positive returns into A | Positive returns into B |
|---|---|---:|---:|---:|
| 17 | A | 0.008135 | 15/15 | 13/15 |
| 17 | B | 0.008408 | 15/15 | 1/15 |
| 29 | A | 0.006237 | 15/15 | 3/15 |
| 29 | B | 0.006200 | 15/15 | 1/15 |

“Positive return” means incoming-context loss exceeds outgoing-context loss at the same weights. This is a descriptive context contrast, not a causal switched-versus-repeat cost. Negative effects are retained.

All 128 measured blocks improved both contexts and improved the active context more. However, inactive-context gains were **61–92%** as large as active-context gains: substantial transfer, rather than the desired near-selective improvement. Positive return contrasts were reliable into A but often reversed into B. Absolute loss gaps would have hidden those reversals. Contrasts and absolute selectivity shrank near convergence, where loss-floor confounding limits interpretation.

The saved controls and 36 bidirectional assay states support a local shared-gradient account. Context-blind controls learned equally well or slightly better at the endpoint. Single-context controls retained trained-context advantages while still reducing untrained-context loss by roughly 91–98% from initialization. At identical assay starting weights, both A and B updates improved both losses; each context benefited more from its own update than from the opposite update. No-update branches were unchanged. Gradient predictions tracked these local changes, but this neither identifies a unique mechanism nor establishes separate representations.

![Saved behavioral evidence](behavioral_evidence.png)

## System repairs and validation

Numerical evidence now takes priority over long planning prose; redundant evaluation rows cannot crowd out training observations. Saved execution errors reach compact repair context. The integration test verifies that the second planning loop receives the first loop's measurements.

The live pilot also exposed an evidence-tool mismatch: multi-file `files/analysis_task` requests silently became source-only reviews, and the second job reused that source-only cache. Explicit, bounded, hash-verified multi-file retrieval now handles these requests; cache identity includes parent job and file identities. Unsupported directory requests raise an explicit local error. Large files retain honest incomplete indexes. The affected reviews and original final assessment remain preserved. One corrective final review received the existing control, trajectory and assay measurements; it added no training or third coordinator loop, preserved the original deadline, and used a separate linked ledger without reopening terminal ledgers.

All 186 regression tests passed. Verification confirms 68 numerical artifact hashes, recomputed host endpoint CE, prospective prediction timestamps before each execution, 20 passing role isolation/cleanup receipts, and eight cleaned-up scientific numerical processes. Historical cohort hashes and the original completion record remain unchanged. `VERIFICATION.json` links every training job to its immutable proposal/outcome; first-loop program bindings were completed through outcomes after code development.

Total recorded model usage: **521,289 tokens**, including 130,432 cached input tokens. Ten live role calls reconciled; no unknown model usage remains. Latest quota receipt: **7% weekly usage**; inherited cumulative allowance accounting remains intact. The historical unknown preflight CPU reservation of 80 seconds remains held. The pilot and corrective review stopped within about 23 minutes of the original two-hour window. No new-seed validation was launched because the original final critic nominated no candidate.

## Retrieval and remaining limits

`SUMMARY.json` maps job IDs to plans, configurations, metrics and receipts. `ARTIFACT_INDEX.json` lists file sizes and SHA-256 identities. Under `study/open_attempts/<job-id>/artifacts/`, retrieve `checkpoint.pt`, `config.json`, `RESEARCH_METADATA.json`, `training_history.json`, `report.json`, `diagnostics.json` and prediction outputs. `study/open_programs/` retains full generated source; `study/research_records/` retains sealed predictions, code/environment snapshots, failed/rejected proposals and outcomes. Git source versions are in `CODE_VERSION.json`. Restore the pinned Docker image and compatible recorded dependencies, and load generated checkpoints only in the restricted transport.

Endpoints are independently recomputed from saved probabilities on the same fourteen supplied prefixes; this is not held-out item generalization or a quantitative fit to human data. Intermediate trajectories and intervention checks are source-audited program reports, not independently reexecuted assays. Only two seeds were tested. The paper's initialization-factor interaction, a unique mechanism, representational splitting, and the separate C/no-context/mixed-transfer extension are not established by this pilot. The next useful test is more counterbalanced seeds with a prespecified loss range that retains meaningful learning headroom, followed by signed directional and exposure-matched control comparisons.
