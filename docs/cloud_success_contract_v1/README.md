# Success target and efficient experimentation instructions

The [accepted narrative target](TARGET.md) and the efficiency instructions are now included in **all role prompts of newly prepared lab runs**, for both the original and deliberation role formats. `definition.research_contract_version` pins `owner-success-and-efficient-tests-v1`; controller source hashes pin the implementation. Existing definitions without that version preserve their previous prompt behavior. The active run is unchanged, and no new campaign, model request or neural training was launched.

The implementation is `experiments/cloud_development_search_v1/research_contract.py`. Prompt insertion occurs before complete-prompt bound validation. Roles retain their existing JSON schemas: explanations and decision plans use their existing hypothesis/prediction/alternative/reason fields. The narrative target is not falsely advertised as a new deterministic acceptance gate.

The instructions ask agents to:

* Identify the decision, hypothesis and strongest relevant alternative.
* Choose the cheapest **permitted** test that supplies enough information to change that decision. Cheap but uninformative is not efficient.
* Inspect saved evidence, completed priors and already answered queries before requesting new training or repeated diagnostics.
* State possible outcomes, what each changes, and what would remain inconclusive.
* Compare total experimental and coordination costs. Use measured costs where comparable; label unknown costs rather than inventing estimates.
* Escalate only when remaining uncertainty justifies larger work. A pilot is not confirmation, and an inconclusive test is not a disproven hypothesis.
* Defer uninformative branches in favor of other eligible work while keeping genuine usage/isolation/budget protections.
* Describe a missing test capability when necessary; do not claim unsupported tests ran or silently shorten the frozen schedule.

**Important boundary:** this change adds the target and research instructions, not a new short-training executor. Current cheap executable actions are allowlisted saved-data diagnostics and exact artifact/prior reuse. Shorter pilots, representation assays and multi-field interventions require their own prospective grammar/runner version. The distinction prevents prose instructions from granting nonexistent capabilities or changing the meaning of recorded results.

## What the experiment grammar is

The grammar is the combination of proposal format, allowed parameter values, cross-field validation, and trusted runner behavior. It was constructed in this repository as an initial controlled search space; it is not a fundamental limit of LLM agents or a demonstrated optimum from a paper.

1. A role returns a structured proposal: identifier, hypothesis, prediction, alternative and complete model/prior/target configuration; deliberation roles also include declarative predictions and diagnostic requests.
2. The host checks the JSON/schema and candidate identifier, then invokes the registered candidate validator and the stricter Cloud proposal policy.
3. An admitted proposal is translated into deterministic job IDs and concrete tasks. A restricted numerical worker runs the registered implementation; it does not execute arbitrary model-written Python.

Current allowed changes:

| Area | Current choices / range |
| --- | --- |
| Hidden width | 8 or 32 |
| Activation | Linear only under the Cloud policy; recurrence remains present |
| Nominal initialization scale | 0.1–10 |
| Recurrent-weight normalization | 0.1–2, or no normalization; this does not remove recurrence |
| Centering | On/off |
| Cue timing | Continuous or onset |
| Registered gate | On/off, subject to implementation compatibility checks |
| Background cue rotation | On/off |
| Readout initialization multiplier | 0.01–4 |
| Target update rule | Native; slow recurrence; reset first moment; freeze context; readout only |

Additional restrictions: **exactly one field changes from DEFAULT**, the P2 prior stays at **1,920 episodes**, target training stays at **330 updates**, and the campaign uses **two initialization seeds and four development tasks**. Scoring, target task/cue handling and resource policies remain fixed. Some parameter combinations are also rejected by the underlying implementation validator.

For example, width 8→32 is one permitted proposal. Width 8→32 **and** recurrent norm 0.9→1.2 is rejected by the current one-field rule. Asking for “50 updates first, then decide” is also not currently executable through this grammar. Agents can describe those ideas, but cannot make the runner perform them merely by writing them in a rationale.

This design makes single-variable comparisons interpretable, supports exact prior reuse and keeps execution reproducible. Its cost is a narrower scientific search: interactions, new architectures, new learning rules and new representation tests cannot be explored until implemented. Four numerical workers increase throughput over this existing grammar; they do not expand it.

The next grammar discussion can separately consider registered short pilot modes, staged competence checks, targeted representation diagnostics, and small controlled combinations. None was silently added in this change.

## Validation

Tests verify fresh preparation records the policy version, old definitions remain unchanged, unsupported versions fail clearly, all role types receive the target/efficiency text, and both original and deliberation prompts contain the policy before dispatch. Prompt tests stop at the validation boundary with mocked authentication/quota adapters; no authentication is read and no model call occurs. Existing controller and four-worker tests are included in the regression run. Logs: [RED](RED.log), [prompt delivery](PROMPT_VALIDATION.log), [regression](VALIDATION_FINAL.log).
