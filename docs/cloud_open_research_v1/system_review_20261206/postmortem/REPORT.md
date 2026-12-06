# SRN scaffolding 24h-v2 postmortem

Assessment: useful scientific progress, incomplete analysis closure, and an interrupted operational run. This is not a completed or decisive A/B test. Framing completed its allocation; catalogue remains blocked. No restart, new model call, training or heldout evaluation was performed for this review.

## Outcome and resources

| | Framing | Catalogue |
|---|---:|---:|
| Terminal state | Completed normally, administrative round83 | Blocked, round53 critic |
| Elapsed arm window to terminal record | 8.08h | 6.15h |
| Completed training/assay batches | 11 | 7 |
| Completed evaluations | 11 | 7 |
| Reconciled model calls | 544 | 426 |
| Unknown model calls | 0 new | 1 new |
| Known reported input+output tokens | 35,057,945 | 30,760,817 |
| Analysis-owner replies | 369 (67.8%) | 309 (72.5%) |
| Analysis-owner share of reported tokens | 71.9% | 68.9% |

Both arms had24h admission windows as maxima, not guaranteed24h of work. Framing reached its15additional-point allocation in about8h. Catalogue stopped on a role error after about6h, before its original deadline. Last recorded weekly usage rose43% to70%, a27point change; the overall ceiling remains75%. No dollar or credit cost is inferred. The failed call's32,000token reservation is not actual usage or an upper bound; actual token usage is unknown. Its120CPU-second reservation is also not actual CPU usage. Historical200CPU-second and prior-cohort token holds remain separate and unknown.

All36 scientific jobs (18training/assay batches plus18evaluations) have completed receipts; no failed/cancelled numerical jobs are recorded. This does not mean there were no engineering errors: source/patch validation failures can happen before a job is launched. Optimizer counts and internal probe timing remain program-reported, not independently metered. CPU lineage must not be summed across arms because catalogue inherits prior usage.

## What the agents pursued

Both arms concentrated on contextual forcing and learning dynamics: cue magnitude, learning rate, starting order, controls and seeds. Framing additionally varied cue placement and hidden size8versus16, and explored equal-displacement local updates. Catalogue used a24unit SRN, refined context strength × learning rate, and implemented cloned A/B updates with1and10update horizons. They did not isolate the initialization-scale mechanism as an explanatory discovery. Lack of a discovery here does not show that it is impossible or that a longer run would find it.

The working explanation was context-dependent plasticity in a shared network: the cue can alter update consequences, improving the updated context more while allowing transfer. Competing explanations included prediction offsets, starting-loss headroom and unequal update magnitude. These are hypotheses about local computation, not demonstrations of independent representations.

## Saved-data behavioral check performed for this postmortem

I used the new read-only summary code to recompute CE, boundaries and learning gains from published, hash-verified saved probabilities. The representative regimes were selected by the agents during exploration, so this is post hoc and not a heldout comparison:

- Framing: job `open-5279459b95c21eba7d6a725f49581ccb`, configuration3,8hidden units, cue4, SGD rate.015, seeds3–5, both orders and all controls.
- Catalogue: job `open-25e7c8a090b5f816ca50089a09519fd7`,24hidden units, cue3, rate.06, seeds6–8, both orders and all controls.

The settings differ; the figure is not a controlled comparison of scaffolding treatments. Three training seeds per arm are not three independent lab replicates. No prior cohorts are pooled.

| Saved-data feature, alternating conditions | Framing regime | Catalogue regime |
|---|---:|---:|
| Early mean individual absolute boundary, incoming blocks2–4 | .10532 | .15294 |
| Late mean individual absolute boundary, incoming blocks8–10 | .04642 | .02967 |
| Late signed active probe gain | .01711 | .08110 |
| Late signed inactive probe gain | .00516 | .00431 |
| Positive late phase-mean excess over matched controls | 17/18 descriptive cells | 18/18 descriptive cells |

Each control cell is a phase-mean comparison of a seed/order against A_only, B_only or NoContext. Cells are correlated and are not independent experiments. Positive phase-mean excess does not imply every individual boundary exceeds controls. Both regimes have nonmonotonic/order-dependent boundaries; the framing regime learns comparatively weakly. Negative signed boundaries contribute their magnitude before averaging. The stronger catalogue learning curve cannot be attributed to the lever list because architecture, settings, histories, timing and seeds differ.

![Saved behavioral curves](behavior.png)

These results support conditional preferential learning, transfer, learning curves and context-linked boundaries that attenuate in selected regimes. They do not establish numerical human agreement, causal switching costs, a unique mechanism or separate representations. CE has no conversion to human milliseconds. No original human response-time data are plotted; this is a qualitative behavioral-proxy comparison against the prespecified target, not a direct overlay on the original paper.

## Saved intervention audit: new retrospective evidence, not an agent conclusion

The agents ended with this audit incomplete. I inspected the separate `cloned_update_assay.json` artifacts and recomputed their before/after CEs and signed gains from saved probabilities:

- `open-4bb15d05f267a05cf4ee199ab8818368`:20saved assay records,80branches; all were readable.
- `open-8b5108d50159d094f8de8efe6ff23236`:60records,240branches; all were readable.
- Across the320branches, the largest discrepancy between recomputed and reported CE/gain was approximately2.35e-7. This is an observed discrepancy, not a retuned acceptance threshold.
-316branches had a positive update-context-minus-other-context gain;4had negative contrasts. All4adverse cases came from NoContext-trained seed7states. All128inspected alternating-condition branches had positive contrasts. These are correlated diagnostic observations at selected states, not320independent experiments.
- A complete enabled/disabled comparison matched5primary trials: all100sequence and20probe rows per trial matched, including initialization identifiers. This establishes equality of the saved primary probabilities in this comparison, not independent instrumentation of optimizer state or final parameter tensors.

This gives bounded support for context-dependent update consequences rather than only static prediction differences. It does not isolate the source of that dependence: starting loss, update magnitude and finite-step effects can still matter, and no causal link to human response-time boundaries follows. Cloning/optimizer-state claims remain program-reported. Raw records and all adverse outcomes are retained in CLONED_AUDIT.json.

## Decision-making assessment

What worked:

- Agents proposed interaction sweeps and follow-up seeds rather than relying solely on endpoints.
- They distinguished positive transfer, selective learning and inactive deterioration, and retained exceptions.
- Catalogue refined a promising regime and tested additional seeds rather than claiming a universal result.
- They recognized that missing evidence was not a null effect and generally avoided repeating training to fix retrieval problems.
- Research logs and saved replies make these decisions auditable.

What failed:

- Too much model reasoning was used for artifact discovery, paging and arithmetic assembly.678of970reconciled replies were owned-analysis turns, about70%.
- Framing's26questions ended with6supported judgments,5unresolved conclusions,14paused unresolved handoffs and1working question. Catalogue's23questions had6supported judgments,6unresolved conclusions and11paused unresolved handoffs. Supported includes administrative/configuration results; these counts are workflow states, not scientific yield.
- The no-new-evidence handoff mechanism eventually stopped repeated reads, but different pages could continue to count as new evidence without completing the comparison.
- Catalogue repeatedly sought branch arrays through empty/incorrect indexes before source inspection found the separate assay artifact. It then spent late turns repairing syntax for a diagnostic that the postmortem could compute directly from saved JSON.
- The run remained anchored to cue/learning-rate/plasticity questions. No substantive literature-query use is recorded in this cohort, despite a bounded note library. That does not prove the agents never drew on model knowledge, but supplied notes are not evidence of actual reading.
- No validated decision-efficiency score exists yet: named evidence-linked adjudications are still needed. Question closure and token counts should not be substituted for scientific value.

High turn count is not intrinsically bad. The evidence of inefficiency is repeated failure to close tractable saved-data questions and a scientific allocation ending while their results remained unsynthesized. Some careful analysis prevented overclaiming and was valuable.

## Comparison with previous pilots

| Cohort | Completed training batches / evaluations, both arms | Reconciled calls | Known reported tokens | Interpretation |
|---|---:|---:|---:|---|
| Pilot v1 |12/12 |199, plus1unknown |9.40m | Framing required a distinct repair/continuation; delivery problems limited conclusions. |
| Pilot v2 |13/12 |198 |11.15m | Both arms completed normally; persistent selectivity/transfer, mixed boundaries and unfinished synthesis. |
| Current24h-v2 |18/18 |970, plus1unknown |65.82m | More informative behavioral regimes and interventions, but analysis remained unfinished and catalogue blocked. |

These are separate exploratory cohorts with different infrastructure and study scope; they are not pooled experiments or a controlled efficiency trend. The current run used about5.9times the reported token volume of pilotv2 for substantially richer analysis and only5additional training/assay batches. Job counts are not the objective, but the unresolved comparisons show that increased resource consumption did not deliver proportional closure. Different historical signed/absolute reporting conventions also limit direct scientific comparisons.

The longer run therefore improved the evidence, not enough to settle whether catalogue scaffolding outperforms framing. There is one independent lab per arm, sequential execution, different agent-selected models, posthoc regime selection, a framing repair phase and an incomplete catalogue arm.

## Reliability assessment

Three operational problems affected this run:

1. Framing round45 backup push failure. Retained snapshots were recovered; bounded backoff and sanitized diagnostic categories were added in the active repair source. The original precise Git/network cause was not retained and remains unknown.
2. Completed framing companion did not recognize the continuation finish record. Cooperative stop released the supervisor to admit catalogue; a permanent completion fix is saved in future source.
3. Catalogue round53 critic timed out at600seconds. Its final PROCESS.json was absent and output directory empty. Cleanup was recorded, but actual token usage, CPU usage and runtime isolation verification were unavailable. There is no evidence establishing the inner cause of the timeout. The correct accounting guard blocked continuation rather than fabricate usage.

The terminal error is a role/infrastructure failure, not a failed neural experiment. Recovery point: interrupted catalogue backup `f29cc4639421b593aa62f83778c37a8826cc3eca`, December6,2026at1:43p.m.Eastern. Framing final backup is `880956f76506c0f4a5b5ab3cd81549690d5efff6`. Catalogue remains blocked; this review has not reconciled its unknown usage or authorized an unsafe restart.

The newer saved-analysis tools, focused prompts and efficiency report were implemented after the active source was frozen. They have NOT been used by the models in this run. Prompt replay reductions of about49%/12% are character-count evidence only, not measured improvements in scientific decisions.

This review also found a specific readiness gap in the new toolkit: its generic assay-summary scans diagnostics.json/report.json for update_assay objects and currently returns0rows for catalogue's separate cloned_update_assay.json format. The measurements are present. That adapter/discovery path needs coverage before another long run; do not assume the new tool handles every agent-authored schema. Legacy checkpoints unsupported by the safe tensor reader also remain explicitly unavailable.

## Recommended next steps

1. Finish the compact saved-data synthesis and preserve these retrospective audits separately from the agents' original conclusions. Do not pay for new training to rediscover already saved measurements.
2. Cover the catalogue assay schema and verify discovery-to-summary behavior on artifacts from BOTH arms, including absent/malformed data and negative cases.
3. Diagnose the timeout receipt path and validate accounting/isolation on controlled failure fixtures before another unattended run. Fixing future receipt handling cannot retroactively invent the missing usage of this call.
4. Exercise one complete analyst-to-PI handoff with the new tools and focused context; measure actual consumption, evidence access and decision closure under the same budget. A smaller prompt alone is not success.
5. Use multiple independent labs per scaffolding arm before attributing differences to the catalogue. Longer windows alone do not guarantee broader hypothesis search or24hours of work when quota is binding.

This postmortem adds no live interventions, changes no budgets/deadlines, reads no private heldout/authentication material, and purchases no credits.
