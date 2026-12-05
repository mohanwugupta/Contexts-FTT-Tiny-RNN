# Borrowing experimental infrastructure

Sources inspected: [PreTrainBench](https://github.com/PreTrainBench/PreTrainBench), Princeton [AutoCog paper](https://arxiv.org/html/2606.26448v1) and [AutoCog repository](https://github.com/akjagadish/autocog). AutoCog here means the automated cognitive scientist, not unrelated projects with the same name.

| System | Experimental interface | What to borrow |
| --- | --- | --- |
| PreTrainBench | Agent workspace plus GPU run/status/log/wait/cancel/budget commands, independent scoring and scripted end-to-end checks | Small repeatable commands, stable artifacts, scorer/execution separation and a workflow rehearsal |
| AutoCog | Specialized scientific loop with experiments, executable theories, metrics, simulation and competing-theory revision | Explicit task/model/observation contracts and prospective predictions that make experiments discriminating |
| Our toolkit | Commands over existing contained numerical worker, status projection, saved data and usage ledger | Keep Codex as agent runtime; make scientific actions and outputs explicit without another provider loop |

AutoCog has a substantial experimental harness. Its [Experiment interface](https://github.com/akjagadish/autocog/blob/main/src/experiment.py) represents tasks and trial-by-trial interaction and exports observations. Its [Theory interface](https://github.com/akjagadish/autocog/blob/main/src/theory.py) exposes executable prediction and parameter interfaces; its [Metric interface](https://github.com/akjagadish/autocog/blob/main/src/metric.py) represents measurable statistics and uncertainty/sample information. The scientific loop proposes designs that distinguish competing theories, checks simulated outputs before observing new data and revises theories against accumulated observations. It also orchestrates LLM agents itself. These are specialized scientific commitments, beyond general coding-agent execution.

Its current repository focuses on multi-attribute decision-making; earlier category-learning prototypes are not all shipped there. It is research software, not a generic GPU execution service. Its offline analyses, explicit skipped checks, committed outcomes and source-linked statistics are useful reproducibility practices. We should borrow interfaces and checks, not assume the complete framework fits SRN learning experiments.

## Implemented now

1. Stable run/status/logs/results/compare/verify/report commands and JSON response contracts.
2. Complete saved exports and source hashes; independent CE/boundary arithmetic; validity, measurements and interpretation kept separate.
3. Explicit matching keys with missing/ambiguous outcomes preserved, never silently pooled.
4. Prospective experiment metadata: competing explanations, predictions, comparison and decision. This is advisory scientific structure, not a new arbitrary admission gate.
5. A deterministic analytical fixture through offline and real contained-worker execution, with no model calls or training; legacy regression checks preserved.

## Worth considering before the next study

- A task-specific scripted reference experiment that exercises the exact future model and evaluator pipeline under an independently authorized small budget. The analytical fixture only checks infrastructure.
- Stronger independent evaluator checks on checkpoint identity, causality, repeatability and frozen evaluation, beyond recomputing saved probabilities. Program-emitted traces alone cannot establish these properties.
- Prospective discriminating predictions and negative controls attached to each substantive hypothesis, followed by explicit unresolved findings rather than indefinite retrieval.
- A compact claim/counterevidence table linking every conclusion to exact saved rows and configurations; agent acknowledgment is transport evidence, not scientific validation.
- Separately authorized heldout/generalization tests and genuinely replicated independent labs before judging scaffolding superiority.
- Backend-specific GPU run/log/cancel adapters only if GPU experiments become necessary; preserve the current resource/accounting interface.

Do not copy AutoCog's particular two-theory design or significance thresholds as universal restrictions. Do not copy PreTrainBench's resource scale or replace existing controls merely to resemble its public command surface. Both have substantial infrastructure underneath their simpler agent interfaces. No heldout evaluation, literature access expansion, GPU provision or new study launch was performed here.
