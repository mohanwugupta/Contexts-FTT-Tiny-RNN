# Owner-approved success target, version 1

This description governs the intended scientific question for future preparations. It is a language-level research target. Numerical tolerances and executable assays have not yet been selected; no historical scorer, threshold or result is changed.

Training in context A should improve performance in A while performance in B stays essentially unchanged. Training in B should improve B while preserving what was learned in A. These improvements must reflect useful learning rather than making every context insensitive to training.

The model should retain a recognizable behavioral gap and transition cost when switching between A and B throughout training. That cost may diminish as learning progresses, but the context-dependent pattern should remain reproducible. A transient switching/expression cost is different from forgetting: the other context's learned capability should remain available.

As learning accumulates under A and B, C and NoContext should also improve, without directly training those conditions. The target is transferable improvement alongside accumulated A/B learning, not a prediction that learning in A damages B or that negative changes must transfer to C.

Two internal accounts remain open:

1. **Differentiated representations.** A and B maintain distinguishable internal organization during learning. Matched-input centroid separation is a minimum observation to investigate, not proof of distinct underlying representations.
2. **Shared representation with context-specific expression.** One underlying representation is shared, while context controls how it is expressed or accessed. The same behavioral signature can arise through this route.

A shared representation with context-dependent offsets or transformations can also have different observed centroids. Behavioral gaps and centroid distances alone therefore do not discriminate these accounts. A scientific success is to reproduce the desired behavior and obtain evidence that distinguishes its internal explanation; agents should not be rewarded for declaring one account true regardless of evidence.

Still to define prospectively: what “essentially unchanged” means, the switching procedure and timing, the persistence window, how accumulated transfer to C/NoContext is assessed, the representation readout/alignment controls, and the evidence distinguishing separation from context-specific expression. No numeric cutoffs are invented by this document. Unmeasured claims remain unassessed.
