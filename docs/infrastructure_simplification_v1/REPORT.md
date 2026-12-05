# Implemented lab infrastructure simplification

This version implements the 2026-12-04 audit's consolidation priorities. It changes infrastructure for future preparations, preserves legacy entry points and leaves the existing completed scientific cohorts unchanged. No new lab, training, numerical experiment or model call was started to perform the cleanup.

## Current ownership

| Responsibility | Maintained owner | Integration |
|---|---|---|
| Saved-data extraction, integrity, query dispatch and exports | `cloud_open_research_v1/evidence_service.py` | Both direct `analyze` table/diagnostic queries and deferred companion queries use it. The companion handles polling/inbox delivery, not another query implementation. Model interpretation reviews remain explicit. |
| Cumulative prompt memory | `cloud_open_research_v1/memory.py` | Newly prepared runs pass one `research_memory` packet with source-linked observations, interpretations, questions/answers and advisory progress. They do not also send review_memory, evidence_brief, evidence_board and empirical_flow. Complete original records and derived archives remain available. |
| Task configuration | `cloud_open_research_v1/tasks.py` and pinned `TASK.json` | Frozen task values replace global context-manager patching on current launch/run paths. The shared lifecycle receives the task explicitly. Historical context-manager entry points remain compatibility-only. |
| Run lifecycle | `cloud_open_research_v1/lifecycle.py` | One execution loop owns start/resume, role errors and completion. Baseline/human/scaffolding wrappers delegate. Role-call execution/accounting lives in `role_client.py`, not the old known-result benchmark class. |
| Run packaging | `cloud_open_research_v1/manifest.py` and `RUN_MANIFEST.json` | Task, policy, limits, protected data and source pins are validated together at entry. This is an index of authorities, not another scientific database. Continuation manifests are separately versioned. |
| Resource-policy arithmetic | `cloud_development_search_v1/resource_policy.py` | Frozen policy objects supply both current A/B preparation and store validation. Old50/48 and95/93 approvals remain explicitly supported. Enforcement remains independent at quota, ledger and execution boundaries. |
| Failure classification/time transitions | `cloud_open_research_v1/recovery_state.py` | The output-limit acknowledgment and explicit continuation share classification/remaining-window rules. Archived recovery authorization adapters retain their original restrictions. Unknown calls are not replayed or relabeled as metered. |
| Monitoring and usage projection | `cloud_open_research_v1/status.py` | Health and progress consumers have one read-only JSON projection; decision-support usage delegates to it. Actual process identity/freshness are separate from saved running state; missing/stale evidence is not proof of draining. |
| Transport costs | `cloud_open_research_v1/timing.py` | Role calls retain authentication duration plus setup/execution/cleanup receipts, CPU separately, and explicitly unattributed remainder. Optional profiling cannot change acceptance. No credential contents are logged. |

The new preparation defaults opt into `consolidated-lab-v1` and pin the task/manifest. Structured evidence delivery is the default for these runs. Old definitions retain their historical context shape. Failed experiments, old answers, saved model exposure, journals and remote backups are preserved. The original evaluator, role count, scientific search and acceptance criteria, quota/deadline approvals, sandbox and backup cadence are unchanged.

## Verification

- `GREEN.log`: focused suites covering shared lifecycle, A/B and human preparation, task/source integrity, known-result compatibility, evidence/query/delivery, memory, recovery, quota and restricted role transport.
- `PROMPT_PARITY.json`: byte-for-byte hashes of ten role/arm prompt cases captured from frozen production source253c4d0. Explicit task adapters produce identical prompts for the same input context. Future consolidated memory packaging is an intentional, versioned change, rather than a claim that all full prompts remain identical.
- `SAVED_QUERY_PARITY.json`: all175 saved query requests replayed through the frozen production dispatch and consolidated API with identical complete results/errors and source identities:91 catalogue,84 framing. Both scientific ledger hashes remained unchanged. The three existing query errors remain errors, not fabricated empty successes.
- `INITIAL_ARCHIVE_COMPARISON.json` retains the preliminary comparison against older archived catalogue answers. Those answers used saved-query-v3; the already-deployed parent uses saved-query-v4 with added filter/schema diagnostics and earlier documented corrections. The final parity comparison is against the frozen current production implementation, not a claim that superseded answers never changed.
- Existing tests for direct native-table analysis and compact-history table retention now pass; both use the canonical evidence route, with full exports and full-precision previews.
- Synthetic tests cover stale/dead process status, preserved unknown holds, changed failure evidence, new unknown CPU, changed quota/task/manifest inputs, explicit remaining-time continuation and one memory packet in the actual manager path.

These checks establish compatibility and protection of saved evidence. They do not demonstrate a scientific discovery improvement, fewer credits, or an end-to-end speedup. Profiling is present so future decisions can use measurements. A new matched live performance experiment still needs separate scientific resource authorization.

## Use and rollout

Prepare future A/B arms using the existing `experiments.srn_scaffolding_ab_v1.launch.prepare_arm` entry point from this checkout; it now supplies the consolidated interfaces and explicit task manifest. Its run path delegates to the shared lifecycle. No additional wrapper or migration command is needed.

For either monitor, use:

```sh
python -m experiments.cloud_open_research_v1.status --run /path/to/existing/arm
```

The projection returns facts, not notification cadence; health alerts and scientific reports remain separate purposes. Existing watchers may consume this shared projection without changing their notification rules.

Completed-run definitions, STARTs and scientific outputs must not be repinned to this source. Historical backups and launchers remain reconstructible. Rollback for a future prepared run requires its matching pinned source; do not silently substitute checkouts. The latest A/B continuation remains on its recorded253c4d0 checkout.
