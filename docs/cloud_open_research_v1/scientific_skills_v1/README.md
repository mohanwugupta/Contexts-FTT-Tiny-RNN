# Scientific reasoning skills v1

Versioned reasoning guidance for future autonomous labs, not a new research study or an active deployment.

## Purpose

Make the lab better at solving scientific problems: reproducing a phenomenon, discovering computational explanations, making predictions, and testing those explanations. A successful system should work on open problems and recover known-but-withheld solutions from evidence, without being told the answer. The engineering objective is useful scientific work, not a publication about scaffold comparisons.

These are general reasoning aids, not SRN-specific recipes. Preserve creative exploration and the investigator's ability to change direction when justified. Existing task, protocol, isolation, budget, source pinning and accounting rules remain authoritative.

| Skill | When it helps |
|---|---|
| [frame-question](frame-question/SKILL.md) | A new question or analysis is commissioned, or its meaning becomes unclear. |
| [generate-explanations](generate-explanations/SKILL.md) | A phenomenon needs explaining, or current accounts fail. |
| [design-informative-experiment](design-informative-experiment/SKILL.md) | Choosing among analyses, experiments or exploratory searches. |
| [evaluate-evidence](evaluate-evidence/SKILL.md) | Interpreting results, making claims or reviewing them. |
| [update-research-direction](update-research-direction/SKILL.md) | Turning findings into the next research decision. |
| [reflect-on-research](reflect-on-research/SKILL.md) | Reorienting to the original research objective; detecting tunnel vision; learning across runs. |

Reflection is a core PI behavior, not just a postmortem. The other skills support it. Do not run all skills on every turn or introduce a new agent role for each.

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for integration and a small engineering pilot. The guidance is integrated and checked with scripted/saved inputs; it has not been tested in a live research run.

Design inspiration: Cursor's [pstack skills](https://github.com/cursor/plugins/tree/main/pstack/skills), particularly sharpen, in-your-own-words, principle-explain-the-number, principle-attack-the-premise, show-me-your-work, reflect and principle-encode-lessons-in-structure. The scientific guidance here is newly written; no upstream skill text or scripts are vendored.

## Implemented integration

The implementation starts from draft commit `3f275af`, reconciled with question-fidelity source `4f59a9a`. `experiments/cloud_open_research_v1/scientific_skills.py` is the single registry. Future human/scaffolding tasks snapshot all six canonical files, descriptions and SHA256 hashes into their immutable TASK. The run manifest and definition pin the skill-set identity. Existing tasks without this field remain legacy; the human entry point now loads its saved task instead of regenerating one from current source.

Focused inputs contain exact short excerpts: PI framing/direction/reflection; scientists explanation/design; analyst and critic framing/evidence. Full texts are available through existing `help` topics `scientific-skills` and `skill:<name>`, including analyst commands, PI deferred help queries and `scripts/lab tool-help`. Run-specific help reads the pinned snapshot, not whatever files happen to be current. Source-only help is explicitly labeled. The existing full-input retained reference also contains the complete pinned registry at JSON path `task.scientific_skills`.

Every existing PI planning boundary includes a brief reflection opportunity, including apparently successful local progress. Additional inspectable cues name paused analysis handoffs, outstanding actions, successive analysis follow-ups, newly assessed evidence and branch planning. These are workflow observations, not a scientific score or threshold. The original objective appears once at prompt start; its exact criteria remain in the stable contract and pinned task. PI records a concise continue/redirect/broaden/consolidate/defer judgment in its existing `reason`, and uses existing plans and dispositions. No response schema, agent role, compulsory extra model call, dispatch gate or automatic pivot is introduced.

The organized role-input archive retains exact presented excerpts, registry identity, original objective/criteria identity and full pinned skill contents. Its audit references that input. Existing request records retain the final submitted prompt; analyst/companion help responses retain retrieved text and hashes. These records distinguish guidance presented/retrieved from agent reading, scientific correctness or benefit. Existing decision-loop rounds supply cumulative direction reasons; prompts show the latest three compact direction decisions with links to all full records. The short skill/reflection cue stays inline even when the full context is paged. Exact-question checks and pending-action accounting remain authoritative.

Cross-study reflection can propose evidence-linked future revisions; active versions are never edited or deployed automatically. Skills contain no hidden pilot solution. Historical study records and runtime are unchanged. See [VALIDATION.md](VALIDATION.md) for wiring checks and [PILOT_PROPOSAL.md](PILOT_PROPOSAL.md) for proposed scientific work, which has not been launched.

The owner's subsequent preference is [catalogue-only future experiments](CATALOGUE_DEFAULT.md). Its one-hour successor preparation entry point retains all prior admission checks; it does not authorize clearing historical holds.
