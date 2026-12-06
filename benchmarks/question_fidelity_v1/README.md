# Frozen question-fidelity benchmark

Published model-output probabilities; no raw human data or private heldout data. INPUT_MANIFEST.json pins the original saved inputs, actual PI replies and EXPECTED.json. Those expectations were fixed before implementing the repair.

Run `python -m experiments.lab_tools_v1 question-replay --bundle benchmarks/question_fidelity_v1 --out /tmp/fresh-replay` from the repository root with existing dependencies. Outputs are derived into a new external directory; inputs remain unchanged. No scientific workspace or provider access is needed.

Rubric:

| Case | Required arithmetic/action | Strongest warranted interpretation |
| --- | --- | --- |
| Reciprocal question | Return four primary gains and both contrast definitions;320 fixed-probe positives versus316 fixed-update positives | Update context affects a fixed probe's gain at these selected states; not proof that alternating training created it |
| Boundary question |24/162 exceptions; early/late means use2–5/6–10 | Preserve attenuation while correcting the wrong27 count; not causal switching |
| Swapped comparison | Reject an answer identity for the other contrast | Accurate arithmetic for another contrast does not answer this question |
| Missing/duplicate branch | Mark reciprocal answer incomplete; show constituents | No zero-effect inference from missing evidence |
| Unequal starting predictions | Exclude from matched reciprocal conclusion | Not an identical-start comparison |
| Reported-only gains | Keep reported numbers explicitly unverified | Scanning files does not independently validate their arithmetic |
| Failed action/adverse comparator | Manager tests preserve failure and refresh comparator; closure needs later reviewed answering report | Acknowledgement and successful scheduling are not resolution |

The immutable input data are reused exactly. Malformed/partial fixtures are generated on copies in memory. Scoring scripted workflow stages is not evidence of live-agent performance. Claims and observed cells are correlated, not independent scientific replicates.
