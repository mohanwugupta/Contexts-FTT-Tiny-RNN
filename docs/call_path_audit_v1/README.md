# Call-path audit and limited cleanup

The clean catalogue pilot repeated the round2 critic timeout. Starting de novo removed inherited scientific context and allowed both a pilot and an evaluation to complete, but did not prevent the review-stage stall. This audit does not identify a proven upstream root cause and does not authorize another live replay.

## Observed failure boundary

Run: `/workspace/work/clean-catalogue-diagnostics-pilot-30m-v1/catalogue`.
Read-only evidence: `/workspace/work/call-path-simplification-audit-v1/EVIDENCE.json`.

- Four proposal calls, first critic and first PI completed with reconciled usage. One numerical pilot and one evaluation completed.
- Second critic:88780 input bytes, all written and stdin closed; same2232byte JSON schema as successful first critic. First critic input64858bytes, completed in21.26seconds.
- Second critic wrapper expired at594.64seconds inside its600second allowance. CPU7.48seconds, independent relay CPU2.94seconds, verified process receipt and cleanup. No terminal event, reply or token usage. The call correctly remains unknown; do not replay its identity or infer cost from its reservation.
- CLI stdout stopped after1.41seconds: thread.started, the previously qualified Code Mode notice, turn.started. No announced reconnect. There is no evidence that our parent parser discarded a terminal event.
- The long tunnel forwarded51546 encrypted upload bytes and812710 encrypted download bytes over593.16seconds, with downloads until592.95seconds. A wholly disconnected tunnel is inconsistent with that record. Contents remain unknown: generation, reasoning, protocol data, keepalives and invisible retries cannot be distinguished by ciphertext counts.

```mermaid
flowchart LR
 A[Controller reserves one call] --> B[Read-only prompt and schema]
 B --> C[Contained CLI receives full stdin]
 C --> D[Built-in account routing and provider transport]
 D --> E[CLI public turn events]
 E --> F[Reply and usage validation]
 F --> G[Ledger and next decision]
 D -. observed encrypted traffic but no terminal event .-> E
```

The unresolved boundary is D→E, including client and service behavior. Low local CPU is not evidence of low remote reasoning time. We cannot honestly guarantee that the failure is exclusively mechanical, nor explain it as seven minutes of model thinking. Neither assertion is supported by the available records.

## Findings and changes

| Area | Finding | Action / limit |
| --- | --- | --- |
| Role/tool contract | Critic was instructed to use `kind=retained` and help, despite its schema offering only assessment fields. Scientific-skill metadata implied every role could retrieve. | Fixed in future source: one role-access description in the tool registry. Analyst uses commands; PI uses existing plans; critic places missing evidence in `uncertainties` and requests in `next_test`. No extra tools, roles or calls. Full archived evidence remains exact. Not a proven timeout cause. |
| Native integration tests | Large-input/stream fixtures used a custom Responses provider with WebSockets disabled, bypassing built-in ChatGPT account/workspace discovery. | Tests now label their provider mode and explicitly deny production-routing/WebSocket coverage. Removed an unnecessary built-in-provider override from the fixture. Added an isolated built-in/empty-routing case: it reaches account discovery and aborts on reconnect before any inference POST. This covers fail-closed behavior, not successful production inference. |
| Worker import | Older public-source permissions prevented training. | This clean run completed pilot+evaluation; that old import defect is not this critic failure. |
| Prompt accumulation | Critic context grew after experiments. Source previews approximately22k serialized characters remained constant; research memory grew approximately2.8k→18.7k, logging≈5.1k. Same schema. | Correlation, not a context-size limit or causal proof. Preserve substantive adverse/unknown findings. Do not add a byte threshold, discard results, or silently shorten scientific evidence as a timeout workaround. |
| Runtime / source copies | Host launcher and packaged runtime have separately pinned code. Earlier restarts failed from mismatch. | Keep manifest validation. Future simplification: one immutable runtime-build manifest selected by one preparation path, not operator-edited paths across copied scripts. Do not replace containment with direct host execution. |
| Preparation scripts | Copying scripts produced a wrong table name (`programs` vs `open_programs`); attempting to lower an already-created ceiling correctly failed. Both happened before launch. | Initial failures retained. Existing clean-test source now sets bounded absolute CPU ceiling before store creation. Next cleanup should replace per-pilot copied scripts with one typed preparation command, using existing manifest/store invariants. |
| Health / progress | Two automations duplicate root/cap/clock metadata and must deduplicate reporting. | Future consolidation: one operational watcher plus on-demand progress from the same projection. Avoid another independent state store. Existing watchers not migrated by this audit. |
| Receipts / accounting | Transport bytes and active reservations are easy to mistake for usage or failure. | Retain existing separation. Unknown usage cannot be repaired by clearing a row or counting a reservation as spend. |

## Simplification order

1. Use the corrected role/tool contracts; no new agent loop.
2. Consolidate prepare→validate→launch into one existing-system entry point with a typed immutable run specification, rather than another family of successor scripts. Keep historical records readable; never bulk-rewrite earlier studies.
3. Keep one runtime identity and one status projection. Preserve independent usage, process/isolation and cleanup receipts: those serve different authorities and should not be collapsed.
4. Before any further live pilot, close the built-in provider test gap or obtain supported payload-free client/service diagnostics that distinguish routing, request acceptance, stream progress and completion. The current public `exec --json` stream cannot locate the failure more precisely. The network-none empty-routing fixture does not solve that gap.
5. Only after isolating a reproducible defect, change that layer and run a bounded authorized live check. Do not respond with another blind restart, a longer timeout, API fallback, a different model/provider, or new unknown-call exceptions.

This is a staged audit and targeted cleanup, not a claim that every historical experiment/harness module was refactored or that the recurring stall is fixed. Scientific objectives, evaluator, agent judgment, model/reasoning settings, authentication routing, resource ceilings, old ledgers and stopped study remain unchanged.

## Validation

See `VERIFICATION.json`. Existing saved critic and PI prompts were replayed only outside the scientific run. Original ledger hash stayed unchanged, owner messages stayed exact, and no model/numerical job was dispatched. Prompt replay is contract evidence, not demonstrated scientific benefit. Fixture CPU is recorded separately for future accounting, not silently added to a stopped study. Neither new source nor runtime was deployed into the pilot.
