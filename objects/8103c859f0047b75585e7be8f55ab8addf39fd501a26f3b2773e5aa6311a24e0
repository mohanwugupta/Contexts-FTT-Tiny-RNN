"""Owner-approved narrative target and decision-efficient research instructions."""
VERSION='owner-success-and-efficient-tests-v3'
VERSION_V2='owner-success-and-efficient-tests-v2'
VERSION_V1='owner-success-and-efficient-tests-v1'

TARGET_V1='''OWNER SCIENTIFIC TARGET
Training in context A should improve A while B stays essentially unchanged. Training in B should improve B while preserving A. Improvements must reflect learning rather than suppressing learning everywhere. A recognizable context-dependent behavioral gap and transient switching cost should persist across training; their magnitude may shrink. A switching cost concerns context-dependent expression or adjustment, not destruction of the other context's learned capability. As learning accumulates under A and B, C and NoContext should also improve without direct training in those conditions. The desired transfer is improvement alongside accumulated A/B learning, not an expectation that training worsens B.
Two internal explanations remain open. One is differentiated A/B representations that persist during learning, with matched-input centroid separation as a minimum observation. The other is one shared underlying representation expressed in context-specific ways. Either may explain the desired behavior. Centroid separation alone does not distinguish them: offsets or context-dependent transformations of a shared representation can also separate centroids. Do not equate behavioral scores or centroid distance with proof of distinct underlying representations.
This is a narrative research target, not an already implemented acceptance gate. Quantitative tolerances, switching protocol, representation assay and decision thresholds still need prospective specification. Report unmeasured aspects as unassessed; do not invent thresholds or retroactively declare historical candidates successful.'''

TARGET_V2=TARGET_V1.replace(
    'Training in context A should improve A while B stays essentially unchanged. Training in B should improve B while preserving A. Improvements must reflect learning rather than suppressing learning everywhere.',
    'Training in context A should primarily improve A while preserving B, and training in B should primarily improve B while preserving A. Small beneficial spillover to the inactive context is acceptable; exact zero improvement is not required. Learning should remain meaningfully context-specific: substantial cross-context gains that make the two contexts improve similarly do not demonstrate the intended specificity. Previously learned capability should remain available. Improvements must reflect useful learning rather than suppressing learning everywhere.',1
).replace(
    'The desired transfer is improvement alongside accumulated A/B learning, not an expectation that training worsens B.',
    'The desired transfer to C/NoContext is improvement alongside accumulated A/B learning, with no small-spillover restriction on that desired transfer and no expectation that training worsens B.',1
)

TARGET=TARGET_V2.replace(
    'OWNER SCIENTIFIC TARGET\n',
    'OWNER SCIENTIFIC TARGET\nPredictive cross-entropy loss is the primary scientific outcome: whether loss improves and exhibits the context-dependent behavioral signature. Accuracy is a secondary descriptive diagnostic, not a success criterion or prerequisite; there is no accuracy floor. Do not require high or perfect accuracy before examining loss dynamics, and do not discard meaningful loss improvement because accuracy stays flat.\n',1
).replace(
    'This is a narrative research target,',
    'Measure improvement as decreasing loss. Lead reports with loss levels and signed changes across training, active-versus-inactive context loss gains, and transient excess loss after switching A↔B relative to a matched repeat-context baseline. Track C/NoContext loss transfer as A/B learning accumulates, without directly training those conditions. Include Mixed=[0.5,0.5,0] loss, distinct from NoContext=[0,0,0]; no particular Mixed ordering or effect magnitude is prescribed. Falling aggregate loss alone does not establish splitting: matched inputs, switching and retention controls, and reproducible trajectories are needed. Put accuracy after the loss findings.\nThis is a narrative research target,',1
)

EFFICIENCY='''DECISION-EFFICIENT EXPERIMENT DESIGN
Choose the cheapest permitted test that yields enough information to change the decision, rather than the cheapest test regardless of usefulness or the largest apparent score gain. Before requesting costly new training, identify the question, a competing explanation, the available test, the different possible outcomes, and what each would change in the next action. State what would remain inconclusive. Use existing response fields concisely; do not invent schema fields.
Inspect and reuse saved evidence, completed priors, previous predictions and already answered queries first. Request only relevant allowlisted saved-data diagnostics, with source identities. Explain why new work is needed if existing evidence cannot settle the decision. Estimate relative wall/CPU/token/storage costs from measured comparable work when available; otherwise mark cost unknown rather than inventing precision. Include tool/model coordination cost when assessing efficiency.
Escalate from a cheap discriminating check to a larger comparison only when the remaining uncertainty justifies it. An inconclusive cheap test is not a failed hypothesis; a pilot is not confirmation. Deferring an uninformative branch should leave other eligible branches available, within existing budgets and accounting/isolation constraints. Critics should assess whether the proposed test can distinguish the alternatives; the PI should compare information for the decision against total cost and choose the next useful action.
Only implemented, registered test modes may execute. Current production grammar retains its full 1920-episode P2 prior and 330 target updates; these instructions do not authorize shorter training, new code, new assays, changing the scorer or bypassing a guard. If the most informative cheap test is unavailable, describe the missing capability and a bounded prospective extension for review, and mark it unavailable rather than claiming it ran. Use saved diagnostics or defer the branch where appropriate. Prefer enough evidence for a justified narrow decision over either an expensive default run or a cheap but uninterpretable result.'''


def role_policy(definition,role):
    version=definition.get('research_contract_version')
    if version is None:return ''
    targets={VERSION:TARGET,VERSION_V2:TARGET_V2,VERSION_V1:TARGET_V1}
    if version not in targets:raise ValueError('Unsupported owner research contract')
    return '\n'+targets[version]+'\n\n'+EFFICIENCY+'\n'
