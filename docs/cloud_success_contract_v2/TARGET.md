# Owner-approved success target, version 2

This description governs the intended scientific question for future preparations. It is a language-level research target. Numerical tolerances and executable assays have not yet been selected; no historical scorer, threshold or result is changed.

Training in context A should primarily improve A while preserving B, and training in B should primarily improve B while preserving A. A small beneficial spillover to the inactive context is acceptable; exact zero improvement is not required. Learning should remain meaningfully context-specific. Substantial cross-context gains that make the two contexts improve similarly do not demonstrate the intended specificity. Previously learned capability should remain available. These improvements must reflect useful learning rather than making every context insensitive to training.

The model should retain a recognizable behavioral gap and transition cost when switching between A and B throughout training. That cost may diminish as learning progresses, but the context-dependent pattern should remain reproducible. A transient switching/expression cost is different from forgetting: the other context's learned capability should remain available.

As learning accumulates under A and B, C and NoContext should also improve, without directly training those conditions. The target is transferable improvement alongside accumulated A/B learning. The small-spillover qualification between A and B does not restrict desirable transfer to C/NoContext, and learning in A is not expected to damage B.

Two internal accounts remain open:

1. **Differentiated representations.** A and B maintain distinguishable internal organization during learning. Matched-input centroid separation is a minimum observation to investigate, not proof of distinct underlying representations.
2. **Shared representation with context-specific expression.** One underlying representation is shared, while context controls how it is expressed or accessed. The same behavioral signature can arise through this route.

A shared representation with context-dependent offsets or transformations can also have different observed centroids. Behavioral gaps and centroid distances alone therefore do not discriminate these accounts. A scientific success is to reproduce the desired behavior and obtain evidence that distinguishes its internal explanation; agents should not be rewarded for declaring one account true regardless of evidence.

Still to define prospectively: what counts as “small spillover” versus substantial cross-context improvement, the switching procedure and timing, the persistence window, how accumulated transfer to C/NoContext is assessed, the representation readout/alignment controls, and the evidence distinguishing separation from context-specific expression. No numeric cutoffs are invented by this document. Unmeasured claims remain unassessed.

This amendment applies to future preparations under `owner-success-and-efficient-tests-v2`. The [original v1 target](../cloud_success_contract_v1/TARGET.md), saved pilot prompts, results and earlier definitions remain preserved. No quantitative tolerance, scorer, quota or deadline changes are introduced.
