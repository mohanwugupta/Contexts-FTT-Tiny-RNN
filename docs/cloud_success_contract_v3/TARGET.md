# Owner-approved success target, version 3

Predictive cross-entropy **loss** is the primary scientific outcome: whether it improves and shows the context-dependent behavioral loss signature. Accuracy is a secondary descriptive diagnostic. High or perfect accuracy is not a prerequisite, and loss improvement remains informative when accuracy stays flat. There is no accuracy floor or new quantitative acceptance gate.

Training in A should primarily lower A loss while preserving B's learned capability, and conversely for training in B. Small beneficial spillover is acceptable; substantial cross-context gains that make both contexts improve similarly do not demonstrate the intended specificity. Report loss levels and signed changes over training in each context.

A recognizable behavioral loss gap and transient switching cost between A and B should persist throughout training, although their magnitude may shrink. Assess excess loss after switching relative to a matched repeat-context baseline. Distinguish temporary context-dependent expression or adjustment from forgetting: previously learned capability should remain available. Aggregate loss reduction alone does not establish splitting; matched inputs, switching and retention controls, and reproducible trajectories are needed.

As A/B learning accumulates, C and NoContext loss should also improve without directly training those conditions. This desirable transfer has no small-spillover restriction. Include loss under the Mixed cue `[0.5,0.5,0]`, distinct from NoContext `[0,0,0]`. No particular Mixed ordering or effect magnitude has been prescribed.

Two internal accounts remain open: differentiated A/B representations, or one shared representation expressed in context-specific ways. Matched-input centroid separation is a minimum observation to investigate, but shared representations with offsets or transformations can also separate centroids. Behavioral loss patterns and centroid distances alone do not distinguish these accounts.

Lead reports with loss changes, switching, preservation and transfer findings; put accuracy afterward. Still to specify prospectively: small versus substantial spillover, switching timing, persistence, transfer and representation assays, controls and decision tolerances. Unmeasured aspects remain unassessed; do not invent thresholds or retrospectively reclassify results.

Fresh preparations use `owner-success-and-efficient-tests-v3`. The [v1](../cloud_success_contract_v1/TARGET.md) and [v2](../cloud_success_contract_v2/TARGET.md) targets remain available verbatim for historical definitions. The active run receives this clarification through its existing owner inbox; its pinned source and historical scores remain preserved. No quota, deadline, scorer or accuracy gate changes accompany this amendment.
