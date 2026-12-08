# Automated neural cognitive discovery: migration handoff

Source: mohanwugupta/Contexts-FTT-Tiny-RNN, srn-scientific-skills-v1, pinned at e904f27106b94ff8502b6895af230da17374f718 (single catalogue lab with held-resource admission).

Destination: a new private repository mohanwugupta/automated-neural-cognitive-discovery. Do not fork or push the original Git history: it includes older research and solutions. Make a fresh source-only repository.

## Goal

Reuse the operating lab to discover neural network models of cognition from behavioral targets. Do not rebuild the agent framework or launch a new experiment as part of migration. First preserve the current lab's working behavior, then generalize its task boundary.

## Transfer

From an authenticated existing checkout of the original repository, fetch this handoff branch and the pinned source. Execute the exporter from this handoff, with the original repository path and a fresh destination directory. It only reads tracked source at the pinned commit and writes a separate directory. It exports core orchestration, role runner, resource/accounting, evidence and analysis tools, scientific skills, relevant tests, minimal compatibility modules and static Python import dependencies. It excludes historical run outputs, trained weights, raw datasets, study records, credentials, old Git history and target-specific literature notes. It reports copied paths, hashes and inferred dependencies; it is an initial migration, not proof of dependency completeness.

```sh
python docs/cognitive_discovery_transfer_v1/export_seed.py \
  --source /path/to/original/checkout \
  --destination /path/to/automated-neural-cognitive-discovery
```

Read the generated TRANSFER_MANIFEST.json and review the source-only snapshot for accidental embedded scientific answers, sensitive configuration or additional dependencies before publishing. Source code and regression fixtures can contain scientific answers even without data. Keep legacy compatibility modules and fixtures host-only; do not grant research roles unrestricted access to the checkout. Do not copy the existing run, private vault, auth homes, Docker credentials or accounting store. The existing authorized resource authority must remain external and must be reconciled before any later launch. Fresh repository does not mean fresh weekly budget.

Run only targeted offline/synthetic tests after installing the pinned dependencies in an isolated environment. No provider calls, training, heldout evaluation, old run replay or runtime launches unless separately authorized. Resolve missing package imports, runtime assets, dependency versions and hardcoded paths explicitly; do not claim the exporter produces a standalone runnable lab until verified. Keep prior source hashes and record every change. The export retains original module paths to minimize churn.

After review and offline checks, initialize and publish the fresh repository using the authenticated coding environment:

```sh
cd /path/to/automated-neural-cognitive-discovery
git init -b main
git add .
git commit -m "Import pinned autonomous research harness"
gh repo create mohanwugupta/automated-neural-cognitive-discovery --private --source=. --remote=origin --push
```

If the destination repository already exists, inspect it and stop rather than overwrite it. Report the new repo URL, source pin, copied components, offline test results, unresolved dependencies and excluded content. Do not change main or the original science branches.

## Generalize in small steps

1. Keep the current controller, scientific skills, question fidelity, role isolation, evidence/decision loop, saved-artifact tools and accounting.
2. Introduce one task adapter contract: protocol, allowed inputs, observable responses, trial schedule, behavioral targets, developmental evaluator and independent frozen evaluation. Replace SRN-specific four-label, schedule, CE and human-protocol assumptions at the adapter boundary (including heldout and numerical evaluator). Do not merely relabel the old task.
3. Preserve the existing single-catalogue path, but use a neutral task description and fresh scientific history. For non-SRN tasks do not expose old literature, task catalogues, scientific examples or archived solutions. Adapt domain-specific skill examples to neutral examples when needed, with new content hashes.
4. Implement the first benchmark only, then add others through the same adapter after an authorized bounded pilot. Do not implement a new model-search service or study of scaffolds.

## Initial suite (owner planning, not agent task text)

- Associative blocking: published solution; useful smoke target.
- Transfer and interference: published solution; match actual behavioral contrasts and learning profiles rather than impose a monotonic relationship across all task similarities.
- Shepard category learning: published solution; relative learning curves rather than final accuracy.
- Private generated category or continual learner: known to the owner, withheld from agents.
- Candidate open targets: define specific empirical gaps and audit literature before claiming no solution.

Assign solution status (published / partially solved / private known / candidate open) in evaluator-only metadata. No reference solutions or heldout data in agent inputs, the role source mount, help, tool outputs, accessible Git history or literature. Keep private generators and withheld evaluation outside the repository and run directory with existing isolation checks. Published status is a contamination risk, not evidence the model memorized a solution. Evaluate behavioral reproduction, generalization and mechanistic claims separately.

This handoff authorizes migration and offline verification only. Ask the owner for the exact budget and launch approval before starting scientific runs.
