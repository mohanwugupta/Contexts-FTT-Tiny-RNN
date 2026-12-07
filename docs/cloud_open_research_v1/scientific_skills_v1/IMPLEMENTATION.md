# Coding-agent handoff: integrate scientific reasoning skills v1

## Objective and scope

Make these draft skills available to the future harness and check whether they help solve scientific problems. This is an engineering iteration, not a new formal scaffold study. Start from the current future-source branch, not the historical deployed study. Read SYSTEM_REVIEW.md, FOCUSED_PROMPTS.md, DECISION_LOOP.md and the six SKILL.md files. Reconcile with newer changes before implementation. No live run, restart, model call, training, migration, budget increase or historical record edit is authorized by this document itself.

## Minimal integration

- Use one versioned registry with the six names, descriptions and canonical file contents. Pin the skill-set identity and content hashes in future preparations and retain exact injected text/references with role inputs. Old runs remain legacy; don't migrate them.
- Use the existing focused-prompt and help/tool registry interfaces. Make relevant skill guidance discoverable and retrievable; include only short, relevant guidance at the appropriate stage. PI gets framing, direction and reflection; scientists get explanation/design; analyst and critic get framing/evidence as appropriate. Roles may consult other skills when useful. Do not duplicate the task contract or add a new role, orchestrator or compulsory all-skill checklist.
- Reflection is important enough not to rely solely on the model spontaneously discovering it. Surface the original objective and a brief reflection cue at meaningful PI decision points, including major branches, stagnation or repeated narrow follow-ups and major findings. Use existing PI calls and cumulative decision records; avoid an automatic separate reflection call. Include an occasional reorientation opportunity at ordinary PI planning boundaries so apparently successful local progress doesn't evade review. Keep triggers simple and inspectable, not an inferred scientific score or a hard stop. A reflection can affirm the current plan.
- Use existing question/plan/report/critic/disposition fields. If the existing schema cannot represent an outstanding follow-up or exact requested comparison, propose the smallest structural correction separately. Keep pending actions visible until execution, replacement or explicit deferral. Do not rely on prose to enforce hash identity, expected cells, arithmetic, resource accounting or isolation.
- Record which guidance was actually presented or retrieved, and its version, without treating invocation as success. Preserve adverse evidence, original question and revised question identities, and all resource limits. No hidden answer or test oracle in the agent prompts, skills or retrievable notes.
- Cross-study reflection may suggest updates for future skill versions based on evidence. Do not allow self-modification in active runs or automatic deployment. Separate generic lessons from task-specific knowledge and from code fixes.

## Engineering checks before a pilot

Use scripted/synthetic and saved non-private inputs to verify exact skill loading, role routing, version/legacy compatibility, help retrieval, and preservation of original objectives, evidence and historical records. Check that reflection is surfaced both for narrowing/stagnation and at ordinary planning boundaries, without extra model dispatch or a new resource gate. Check that the PI can continue, redirect or defer within existing authority. Retain failures and report what was actually tested; tests of wiring do not establish scientific benefit.

Replay a few known failure cases as practical smoke tests, not an experiment about the scaffold:
- Exact-question preservation: fixed-probe versus fixed-update comparison, including a sign reversal case.
- Evidence coverage: missing reciprocal branch or unequal starting predictions must not support a complete matched comparison.
- Direction: a series of plausible parameter refinements that improve a proxy without addressing the original explanatory objective; reflection should consider a relevant alternative without requiring an arbitrary pivot.
- A productive sequence of follow-ups should remain possible; a negative result should not be treated as failure to make progress.

Keep expected answers in evaluator-only fixtures when checking live model performance. Do not make the old study's solved examples available to agents assigned to rediscover them.

## Pilot after explicit authorization

Start with a short, bounded end-to-end run on a scientific problem with a known solution withheld from the models. Supply the phenomenon, permissible observations, tools and success criteria; keep the answer, mechanism-specific hints and evaluation cases isolated. Check leakage from task notes, prior histories and retrieved skills. Known to us does not prove unknown to the model: document why the problem is unlikely to be memorized and use fresh variants where useful.

Then try a tractable open problem if the first run is operationally sound. Evaluate whether the lab produces useful, justified explanations, predictions or next experiments, not how many skills fired or questions closed. Inspect a few actual handoffs for exact question preservation, repeated work, alternatives, and whether reflection changes or justifies the direction. Compare informally with the previous failure modes and use the existing usage/decision reporting; no randomized A/B, statistical power calculation or new benchmark project required. Don't demand a positive scientific discovery to call a pilot useful.

Report concrete remaining bottlenecks, what worked, what did not, and the next small engineering change. Do not increase budget or run duration without approval. The goal is to make the system solve real research problems.
