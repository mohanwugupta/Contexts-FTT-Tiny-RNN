# Two-loop open-workflow pilot, v1

The owner-approved pilot completed exactly two PI cycles and stopped at the round cap. It used source **f55b2f9042235873cc0b2ec34e8e74d073b604ed**, GPT-6.1 with medium reasoning, the existing private device login, accepted runtime, pinned image and installed numerical dependencies. No image build, installation, historical ledger reset or extra live loop was performed. The recorded run is `/workspace/work/cloud48-open-pilot-two-loop-v1`.

| Cycle | What actually happened |
| --- | --- |
| 1 | Four independent programs, a critic and PI; one targeted code revision; two matched protection-off/on numerical pilots; independent host evaluations of both saved checkpoints. |
| 2 | Critic and PI reviewed the results. The PI chose saved-evidence analysis rather than extending an inconclusive test. One review ran, then the host stopped automatically. |

There were **10 metered role calls**, **30 account/quota/role transports**, and **4 numerical container executions** (two pilots plus two evaluations). All transports passed their recorded child-isolation checks and removed resources. All call/CPU reservations reconciled; there are no unknown new calls or outstanding CPU holds. Parent-agent isolation certification remains unverified rather than inferred from these child checks. Historical evidence and injected authentication hashes were unchanged. The inherited weekly policy remains 95% ceiling / 93% dispatch stop, with no aggregate token cap; the observed weekly reading stayed at 5% throughout the calls.

The pilot took **743.35 seconds (12 minutes 23 seconds)**, used **303,882 tokens**, and accounted **52.4904 CPU seconds** for roles, quota checks and numerical work. Later CLI snapshot compaction used another 24.8480 measured host CPU seconds and 25.2260 wall seconds, recorded separately without altering the closed pilot ledger. These are actual saved usage fields, not counts inferred from agent prose.

## Scientific result

The PI selected a wider linear-activation recurrent program with context-conditioned transitions and inactive-context protection. Each arm requested 180 updates, seed 173 and width 48, with protection strength 0 versus 0.2. Those logical update counts are source-reported, not independently certified.

| Arm | Host development CE | Host development accuracy |
| --- | --- | --- |
| Protection off | 1.3694738444 | 0.3392857143 |
| Protection on | 1.3695123930 | 0.3392857143 |

These short tests demonstrate **no protection benefit**. They do not establish equivalence, disprove the mechanism, or meet the owner's scientific target. They share one seed, with 112 development predictions per arm across A/B/C/NoContext. There was no independent replication or untouched confirmation.

The critic distinguished source integration failures from scientific outcomes and noted that preserving latent offsets alone need not create meaningful splitting. It also noted identical/ambiguous training inputs and labels as possible limits on discrimination. The predictor starts afresh for each call, so this interface did not measure a transient behavioral switching cost. Selective-learning tolerances, longitudinal transfer, behaviorally relevant representation differentiation and continuation parity remain unassessed.

## Findings and repairs

1. **Flat settings and empty checkpoints.** Two initial programs assumed nested `request_json` and loaded a truthy empty checkpoint directory. An operator message gave the actual interface. Later proposals and the executed revision used flat settings and checked for a checkpoint file. Future prompts now state both semantics explicitly.
2. **Revision source lookup.** The PI used a new target id and named the old program in `request.source_program`. The pinned runner supplied `prior_program=null`. The executed revision must therefore be treated as independently authored, not verified preservation of the old implementation. Future code now resolves the explicit source and reports an unavailable source as feedback. The two original RED failures and the GREEN test are retained.
3. **Evidence retrieval.** The loop-2 plan requested underlying reports using `job_ids`/`requested_evidence`, but the actual supported `history_round` route supplied only a bounded round summary. The review correctly reported unavailable diagnostics. Future prompts/documentation now explain the executable `parent=<completed job>` plus `request_json.artifact=report.json` route, using separate plans for paired arms. No extra review/model call was launched to fill this pilot's gaps. Complete saved program reports are attached here for human inspection and remain untrusted claims.
4. **Transport storage duplication.** Thirty identical 320,253,624-byte CLI snapshots dominated the directory. After completion, only verified binaries from cleaned-up transports were hardlinked to one run-local content-addressed copy. Every original path and byte hash remains present, with logs, code, receipts, checkpoints and ledgers retained. This reclaimed **9,287,355,096 duplicate file bytes**, reducing the directory to approximately **326 MiB**. The measured filesystem free-space increase and CPU cost are in the storage receipt. Future roles compact automatically after completion, reconcile that host CPU separately, reserve staging headroom, and count unique retained content instead of counting every hardlink again. Active or unresolved transports are excluded.

The running pilot was never hot-patched. These follow-up changes were developed in a separate checkout. The exact live source remains f55b2f9; no additional live model turn was used to validate the repairs. Regression validation of the repairs: **202 passed, 8 fixture-dependent skips, 14 warnings** in 18.02 seconds, including mocked native-dispatch integration of automatic sharing and CPU reconciliation. The same sharing implementation was also exercised against all thirty completed real pilot snapshots.

See [the sanitized report](PILOT_REPORT.json), [storage receipts](STORAGE_RECEIPT.json), [regression output](REGRESSION_GREEN.log), [decisions and code](evidence/), and [decision history](SCRATCHPAD.md). Large binary dependencies and raw authentication/CLI streams are excluded from publication. Numerical checkpoints remain in the recorded workspace and are included in the private downloadable evidence ZIP, not duplicated in Git.
