# Clean catalogue lifecycle and client/service completion boundary

Owner requested the applicable simplifications from the call-path audit, then investigation/reproduction of the recurring completion failure. This implementation builds on `0dd784c`; it does not resume the blocked study or reconcile its unknown call.

## One management entry point

Use `scripts/lab manage`:

```sh
scripts/lab manage prepare --spec /absolute/new-pilot-spec.json
scripts/lab manage validate --run /absolute/new-scientific-root
scripts/lab manage launch --run /absolute/new-scientific-root
scripts/lab manage health --current /workspace/CURRENT_CLOUD_OPEN_RUN.json --state /workspace/work/lab-monitor-v1
```

These are separate explicit actions. `prepare` makes no model/numerical call. `validate` does not launch. `launch` is the only action starting services, and requires a previously committed, validated, fresh root with no existing START or launch attempt. It creates the controller then companion using existing lifecycle modules, not a new supervisor. An optional current pointer advances only after verified controller+companion heartbeats and a successful backup; startup verification uses the existing window rather than resetting it. It never resumes, resets a clock, replays a call, changes a quota or reports a companion launch as verified liveness. An attempted launch is immutable even if interrupted; there is no blind retry.

The typed specification has exactly these fields (JSON object):

| Fields | Meaning |
| --- | --- |
| `root` | New absolute scientific root, distinct from resources/admission control |
| `runtime`, `runtime_sha256` | One existing immutable runtime manifest, not separate operator-edited source/binary paths |
| `resources_run` | Completed admission control; inherited actual CPU, exact holds and allowance are read from its SQL ledger |
| `authorization`, `authorization_sha256` | Sealed owner instruction: `instruction`, `weekly_ceiling=85`, `dispatch_stop=83`, `window_seconds`, exact `cpu_ceiling` |
| `preflight`, `preflight_sha256` | Completed zero-model admission record with isolation+cleanup, quota below83, allowance and CPU matching control ledger |
| `backup_repository`, `backup_branch` | Existing archive repository/branch |
| `cpu_ceiling`, `window_seconds`, `weekly_ceiling` | Explicit unchanged CPU ceiling, positive window at most1800seconds,85percent total ceiling |
| `expected_CPU_holds` | Exact inherited ID→reserved CPU mapping; unknown holds remain unknown |
| `current_pointer` (optional) | Absolute owner-maintained pointer outside science; advanced only after both fresh service heartbeats and successful startup backup, with previous value archived |

The entry point deliberately consumes an existing trusted admission result; it does not read credentials or silently run a quota request just because an operator wants to prepare files. Existing controller quota enforcement still applies before dispatch. A newer ceiling, longer study, continuation or unresolved new usage is outside this clean-pilot command's scope. It uses the existing `prepare_arm`, Task, source pins, manifest, store and numerical evaluator. Historical launchers remain available only for restoration.

`runtime.load_pinned` validates manifest hash/directory, source file set, per-file hashes, image/socket and CLI identity. The existing Docker launcher uses the same snapshot validator instead of a separate source loop. Live snapshots cannot contain unpinned extra source files; explicitly synthetic fixtures retain their existing zero-source timing-test compatibility.

`manage health` uses the existing read-only status projection. Its only writes are an atomic, locked, per-root journal outside science. It deduplicates issues/recoveries and completion claims. Active reservations are not unknown failures. Exact inherited CPU holds are distinguished from changed/new reservations. Completion requires the existing drained status, no unknown calls, no unresolved new CPU and no active jobs. A blocked/drained run remains blocked. Notification delivery failures must retain/review the claim journal, not delete it to regenerate alerts.

One saved health automation follows CURRENT; the separate progress automation is paused. No caps, process hints or study clocks are copied into that prompt. On-demand progress uses the same status authority. The command performs no repair, scientific adjudication or automatic restart.

## Completion-boundary reproduction

The pinned native CLI was exercised in network-none containers against a synthetic loopback service, with fake tmpfs authentication only. No host auth, private logs, credentials, real provider, training or scientific roots were mounted.

Four cases change only whether the synthetic service sends the completion sequence and whether the CLI interface is `exec --json` or its public app-server protocol:

| Case | Synthetic service | Public client observation |
| --- | --- | --- |
| `stream_incomplete` | Partial JSON output, about800kB SSE heartbeat comments, then waits without completion | `exec` delivers the full prompt but emits only thread/notice/turn-start, no partial agent message; bounded timeout |
| `stream_complete` | Same partial output and heartbeats, then remaining output and completion sequence | `exec` publishes agent message, usage and terminal event; succeeds |
| `appserver_stream_incomplete` | Same incomplete service stream | Public `item/agentMessage/delta` appears around0.2seconds; no `turn/completed`; bounded timeout |
| `appserver_stream_complete` | Same complete stream | Public deltas, token-usage notification and `turn/completed` appear; succeeds |

The incomplete `exec` case reproduces the historical **visible signature** despite an active service stream. This is stronger than the earlier silent-service fixture: hundreds of kilobytes can arrive while `exec` stdout remains silent. The completion sequence changes the outcome. It does not establish that the historical service omitted that sequence; historical TLS bytes cannot reveal which events they contained.

The public app-server observer (`completion_boundary.BoundarySession`) uses the installed CLI's exported public JSON schemas, generated offline. It retains only fixed notification categories, counts, timestamps and terminal status; payloads, reasoning text, token values, auth and protocol error bodies are not persisted in its summary. It rejects unexpected server tool/approval requests. This exposes partial-output/reasoning/completion stages without inspecting private CLI logs or decrypting provider traffic.

This observer is diagnostic-only. Production still uses its pinned `exec` transport. Switching production to app-server would require integration of public usage, reply/schema validation, cancellation, CPU/cleanup receipts and existing reservations; a fixture observer is not a replacement accounting authority. No extra diagnostic model turn is added to scientific loops.

## What this explains, and what it does not

The visible pause is not enough to call the service disconnected or the local Python parser blocked. We now have a reproducible case where a service sends partial output but the chosen CLI interface withholds useful progress until completion. The former `exec --json` trace therefore cannot discriminate remote reasoning, partial answer generation, keepalives and a lost/absent completion.

The historical clean run's critic received all88780 input bytes, same schema as its successful predecessor, and forwarded812710 encrypted downstream bytes until shutdown. It used7.48 local CPU seconds and expired at594.64wall seconds. Those observations remain consistent with multiple client/service outcomes. No historical root cause is asserted.

The mock uses a custom Responses fixture provider with WebSockets disabled. It **does not cover successful built-in ChatGPT workspace discovery, production WebSockets or upstream generation**. Built-in empty-routing rejection has a separate explicit fixture. Completing a synthetic stream tests client framing; it does not validate real model/schema generation.

The next justified live diagnostic, if separately authorized within quota, should use a new identity and supported public progress notifications, preserving all usage/containment/deadline rules. It must distinguish: no public progress after turn acceptance; reasoning/output progress without completion; terminal notification not propagated to the host. Do not replay the unknown critic, raise timeouts, enable unsafe tools, change model/provider/auth routing or declare the historical failure solved.

## Validation and accounting

`VERIFICATION.json` links unit/integration tests, native fixtures and the external evidence bundle at `/workspace/work/lab-lifecycle-boundary-v1`. The new management path was exercised with contained synthetic preparation and existing artifacts; no live `manage launch` was performed. Old scientific ledger hashes remained unchanged during health projection. Engineering CPU is separately measured where recorded for future accounting; stopped scientific ledgers are untouched.
