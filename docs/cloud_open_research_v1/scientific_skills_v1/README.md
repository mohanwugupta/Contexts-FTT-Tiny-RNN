# Scientific reasoning skills v1

Draft guidance for the autonomous lab, not a new research study or an active deployment.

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

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for integration and a small engineering pilot. The files are drafts and have not been tested in a live research run.

Design inspiration: Cursor's [pstack skills](https://github.com/cursor/plugins/tree/main/pstack/skills), particularly sharpen, in-your-own-words, principle-explain-the-number, principle-attack-the-premise, show-me-your-work, reflect and principle-encode-lessons-in-structure. The scientific guidance here is newly written; no upstream skill text or scripts are vendored.
