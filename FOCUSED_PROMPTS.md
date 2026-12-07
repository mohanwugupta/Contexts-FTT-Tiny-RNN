# Focused prompt organization v1

This version organizes the existing research harness; it adds no agents or orchestration services. Future human/scaffolding task preparations pin `prompt_organization=focused-v1` in TASK.json. Task files without that field load as `legacy-v1`. The active A/B source, TASK, records, budgets and clocks are not migrated by this implementation.

## Prompt structure

1. Existing behavioral patterns and stable scientific/resource/privacy contract.
2. Role/stage brief: design/implementation, independent critique, decision, or owned analysis.
3. Role-specific tools: concise analyst menu generated from the same registry as its response-schema enum and callable help.
4. Current question, decision it informs, working findings, uncertainties and missing evidence.
5. Exact relevant messages and current evidence.
6. Hash-addressed references to complete task/context/history and deferred message packets.

Authors, critic and PI retain the full execution/methods guidance. Analyst calls use a focused scientific contract, the explicit analysis mission and tool menu; full original execution/methods documents are callable through help(topic=task). Fixed human conditions,10x10 schedule,10second modeled breaks, absolute seq2-minus-prior-seq10 boundary and signed learning/transfer distinctions remain explicit. Catalogue lever list and shared scaffolding/literature treatment remain unchanged. No resource or experimental acceptance thresholds are added.

## Evidence routing and preservation

Before rendering, the full task, original context and frozen messages are sealed under the existing research_records/prompt_transport_v1 namespace. Nothing in scientific records is deleted or rewritten. The prompt contains actual source/hash and JSON paths for complete retrieval through the existing retained command.

Only automatic `evtbl-*` messages with structured results are eligible for analyst routing. Explicit job/parent/question IDs in structured query/routing/source metadata determine scope; free-text and observed result signs are not used. Exact role/question-targeted packets remain inline. For cross-job questions, PI may supply request_json.related_job_ids; explicit additional IDs are preserved in question state and routing. All matching same-job results remain inline even if adverse; this version deliberately uses coarse job/question scope rather than an unverified semantic relevance classifier. Automatic packets with different or unknown scope become deferred references, not discarded results. Human/owner instructions, dashboard guidance, current findings, uncertainties and missing evidence remain visible. Unknown scope is explicitly labeled and retrievable.

Full initial analysis context is retained once per frozen prompt rather than retransmitted as raw text each turn. The duplicate instructions field is removed from the inline analyst context. Current evidence, all accumulated findings and missing evidence are retained inline. Detailed evidence/report indexes are accessible by exact reference. PI/critic research memory retains every question's verdict, adverse/uncertain notes, latest report and findings; bulky evidence/report indexes are replaced with counts and full-question references. This is structural projection, not a model-generated summary or inferred scientific resolution.

PI message objects remain exact, including structured_evidence, message IDs and delivery-page IDs. Focused transport adaptation cannot rewrite them. This preserves the existing check requiring actual PI input plus explicit acknowledgement and reconciliation. Archived packets or a retained reference are never themselves proof of model reading. Owner-authored messages also stay inline during adaptation. Full context may remain above the preferred display target when preserving these objects requires it, subject to the existing service limit; there is no new token/turn cap.

## One tool registry and actual help

`tool_registry.py` defines each analyst kind's purpose, example, payload schema and detail. `command_schema()` supplies the enum; `brief()` renders the menu; `help_for()` powers:

- Analyst `{"kind":"help","payload_json":"{\"topic\":\"saved-compare\"}"}`; index is the default topic.
- PI's existing deferred-query interface: `action=defer`, `request_json={"help_query":{"topic":"index"}}`. The existing companion returns this without model/numerical jobs or ledger writes.
- CLI `scripts/lab tool-help saved-compare` and `scripts/lab tool-help task --run RUN`.

Help(topic=task) verifies and reads the run's pinned TASK manifest. There is no arbitrary path/read or live-web tool. Source-specific execution validation remains in the existing tool handlers; the registry does not replace containment or accounting.

## Verification and limits

Focused tests cover schema/menu/help consistency, actual direct/deferred help execution, retained retrieval of deferred results, preservation of negative findings and missing controls, unknown routing scope, immutability of original inputs, task-version roundtrip, removal of duplicated analyst instructions, and exact PI messages after size adaptation. Existing analysis, saved-tools, delivery, preparation and CLI regressions are also checked.

An archived-input replay is saved outside the study at /workspace/work/srn-focused-prompts-rehearsal-v1/exact-input-replay. The same underlying saved input values are used, including the exact pre-transport PI context. No model or numerical jobs are launched. Replays compare application-prompt character counts, not billed tokens, dollars, scientific accuracy or achieved decision efficiency. Full values remain retrievable, but their availability does not prove an agent will request or understand them. Actual efficiency/quality requires subsequent saved agent decisions and evidence-linked reviews.

## Scientific reasoning skills

Future task preparations pin `scientific-skills-v1`; legacy tasks have no implicit skills. Role-relevant exact excerpts and full pinned help use the existing focused archive and tool help. The PI sees its original objective and a brief reflection opportunity in its normal planning turn. See [integration details](docs/cloud_open_research_v1/scientific_skills_v1/README.md). No additional call, role or resource gate is required.
