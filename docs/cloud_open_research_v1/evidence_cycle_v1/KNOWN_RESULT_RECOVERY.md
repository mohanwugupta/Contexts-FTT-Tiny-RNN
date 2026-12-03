# Known-result recovery before novel research

Recommendation: use a staged benchmark before another extended novel-hypothesis campaign. Reproduction and recovery answer different questions, so report them separately.

## Reference identity

Gupta and Taylor, *Same Movements, Different Skills: How Context Shapes Learning in Humans and Neural Networks*, bioRxiv 2026.11.08.764653, posted November 12, 2026. DOI: https://doi.org/10.64898/2026.11.08.764653 . The linked bioRxiv PDF was inaccessible to the web reader. The official abstract and the manuscript PDF in the authors' linked repository were read instead:

https://github.com/mohanwugupta/Same-Movements-Different-Skills/tree/8b236b7d28b10770c1121ba88d8c514aceeb30e9

`REFERENCE.json` pins the inspected PDF, model and configuration hashes. This does not assert byte identity between the GitHub manuscript and the inaccessible bioRxiv PDF. Reference materials are external and were not copied into the lab's role context.

The manuscript Methods (pp. 26–29) specifies six **tanh** recurrent units, a linear four-class output, Gaussian-smoothed token inputs (sigma 0.7), Adam learning rate .005, and the identical sequence/targets under A and B. Scale and context strength are manipulated through initial weight standard deviations (.02 versus 2), not by simply changing the numerical cue vector. The published context vector has two dimensions. Shared sequence/targets are intentional: the task asks whether irrelevant context can separate learning of the same movements. Paper analyses of familiar content should not be criticized as failed held-out transfer; novel-content transfer is a different claim.

The reported target is stronger context-dependent learning/separation for high-scale + high-context than the comparison conditions; weakly coupled network learning states are not fully independent representations. This is a tanh-network result, and does not establish that increasing weight scale will solve the current linear-activation task. C/no-context/Mixed transfer goals of the current lab are separate extensions, not requirements retrospectively imposed on the paper.

## A. Non-blind reproduction: can the implementation recover the published contrast?

Use exact reference architecture, encoding, initializers, optimizer, chronology and transition-cost definitions. Read the repository's verification and exclusion policies before execution. Start with a cheap small fixture, then use the published low/high factorial and seed pairing in a separate authorized benchmark. Preserve failures and report both primary/exclusion and all-run robustness policies where provided. Reuse archived numerical references rather than silently treating reanalysis of saved training as newly trained replication.

Compare the factorial ordering, loss trajectories, transition costs and representational geometry using published definitions; do not replace them with the lab's endpoint scorer or a newly selected metric. Pin the source/data/dependency identities and prospective comparisons before looking at benchmark outcomes. Numeric tolerances must come from numerical reproducibility/error analysis or reference verification; none are invented here. Multiple transitions from a trained seed are not independent seeds.

Passing establishes reproduction of a known setup, not autonomous discovery.

## B. Answer-withheld recovery: can the lab find an explanatory solution?

Use a fresh cohort with a restricted *information boundary*, not just a request in the prompt to ignore answers. Give agents the task interface, permitted methodological search scope, behavioral examples and success description. Do not include the paper title, manuscript, factorial answer, published winning settings, checkpoint names, past lab hypotheses or reference outcomes. Keep the evaluator and published comparisons outside role mounts/prompts. Existing `/baseline`, source snapshots and persistent owner messages can reveal the answer; the current prepared environment is therefore NOT a valid blind benchmark. New mounts, contexts and network/tool exposure require a separately reviewed, versioned setup.

Seal an evaluator-only manifest of the withheld contrasts and reference identities. Validate its information boundary with canary/fixture tests before a metered pilot. This tests controlled access, not proof that an LLM never encountered the paper in pretraining. Call the condition 'answer-withheld recovery', not incontrovertibly blind discovery.

Require competing predictions, cheap discriminating pilots and documented revisions. Evaluate whether it finds configurations showing the known behavioral pattern, preserves adverse comparisons, predicts results on withheld seeds/schedules, and articulates a mechanism consistent with interventions. Do not require verbatim parameter recovery: multiple mechanisms/configurations may reproduce a signature. Exact-paper reproduction and a broader functional solution must have different labels. Keep held-out assessment outside the search loop and avoid selecting thresholds after seeing search outcomes.

Use saved evidence to compare information gained, misleading claims, repair overhead, time to decisive comparison and actual reconciled model usage. Jobs/rounds alone are not discovery. No formal candidate archive, diversity metric, optimizer baseline or single-agent comparison is introduced here.

## C. Linear-activation extension

After reproduction/recovery is assessed, run the owner-approved linear-activation task as a separately versioned problem with unchanged loss-based objectives. Failure to reproduce tanh behavior under linear activations can be a scientific result. Do not quietly add tanh or engineered private branches to declare success on a benchmark intended to test a fixed original SRN.

## Execution status

Design only. No model calls, training, new data collection, dependencies, runtime build, campaign preparation, new quota allowance or deadline was created for this benchmark. Choose the future run's scientific scope, window and accounting from an explicit launch instruction; the expired prior campaign window is not reset.


## Later execution update

The owner subsequently authorized a fresh two-hour calibration window, at most two coordinator loops per arm, retaining the50% weekly ceiling. The [separate pilot report](../known_result_pilot_v1/REPORT.md) records its completed reproduction, answer-withheld configuration search, held-out seed tests and evidence-context repair. The design-only execution status above describes this document’s initial preparation; historical campaign deadlines/ledgers remain unchanged.
