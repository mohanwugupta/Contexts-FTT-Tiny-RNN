# Optional same-exec completion observation

This future runtime adds an explicitly selected `completion_observer=otel-loopback-v1` to the existing contained `exec` call. It does not switch provider, authentication, model, reasoning, scientific prompt/schema, clock, usage validation or call identity. No study was restarted and no real provider call was made.

## What was verified

The installed pinned CLI supports its public OpenTelemetry JSON exporters. With prompt/final-response/Guardian payload logging disabled, it emits request status/attempt/duration and decoded SSE event kinds. These include `response.created`, reasoning/output deltas and `response.completed`. SSE observation is available even when `exec --json` emits no partial answer. Public WebSocket event counters are accepted through the local metrics exporter; the native cases in this change validate SSE, not production WebSockets or built-in account routing.

Matched-limit network-none cases (actual pinned binary, nonroot, read-only, process filter, pids32, one CPU,2GB memory+swap) verified:

| Synthetic service | Exec stdout | Independent service-boundary metadata |
| --- | --- | --- |
| Partial output, heartbeats, completion | Completed message and usage/terminal event | response.created, output deltas, response.completed |
| Partial output and heartbeats, no completion | Thread/notice/turn-start only, bounded timeout | output delta seen, completion absent |
| Partial reasoning and heartbeats, no completion | Same quiet signature and bounded timeout | reasoning_summary_text.delta seen, output/completion absent |

All cases made zero provider calls and one local synthetic inference POST. The diagnostic can therefore distinguish states hidden by the old exec output without adding a model call or reading a private log. This does not prove which state occurred historically; original ciphertext cannot be retrospectively classified. Absence of telemetry is never proof that a model/request did not start. Absence of reasoning-kind SSE events does not exclude hidden or unexposed reasoning. Missing exports mean unknown observation coverage, not a silent or inactive service.

## Selection and lifetime

Prepare a new immutable runtime with the existing CLI:

```sh
python -m experiments.cloud_role_runner_v1 prepare --out /fresh/runtime --image <existing-pinned-image> --codex <existing-pinned-CLI> --observe-completion
```

The recorded candidate is `/workspace/lab-restart-assets/role-runtime-v12-exec-observation/final/RUNTIME.json`. It contains this branch's runtime source based on e539403 and is not selected by CURRENT/NEXT. If additional runtime changes are integrated, build a fresh integrated snapshot rather than editing this one.

Only exec frames of a selected runtime carry the observer version. Default runtimes and quota/preflight calls retain their former configuration. The wrapper binds a loopback-only listener before spawning the restricted child, then starts the listener thread after Popen to avoid a multithreaded-preexec fork hazard. All setup remains inside the original deadline. The collector's process/thread CPU is included in the existing wrapper measurement. Startup failure reaps the child and retains the original error; it cannot orphan a waiting CLI or claim model nonexecution. Shutdown occurs before the process CPU receipt. No retry or time/CPU extension is introduced.

## Privacy and bounded diagnostics

`SERVICE_BOUNDARY.json` is atomically published during execution and harvested separately from usage/isolation/cleanup. It contains only fixed event/kind categories, aggregate counts, relative timing, HTTP status/attempt, endpoint category and error-presence booleans. Raw errors, endpoints/URLs, request/account/user IDs, resource attributes, bodies, prompts, outputs, reasoning text and credentials are discarded. No request correlation ID is retained because its exact installed-client provenance was not established sufficiently in this change.

Exporter endpoints are generated from the trusted listener and validated as `http://127.0.0.1:<port>/v1/logs` and `/v1/metrics`; trace export is disabled. An explicit loopback NO_PROXY prevents routing telemetry through the provider relay. The native fixture additionally uses an unreachable dummy HTTP proxy to verify this local bypass. No external telemetry exporter is enabled.

A2MiB envelope bound, socket timeout, fixed categorical aggregation and metadata revalidation bound diagnostic memory/I/O. Unknown event names are dropped; unknown kind strings become the fixed `other` category. Counts from metric points retain their reported aggregation temporality and last point value, not invented token totals or scientific evidence. Malformed/oversized envelopes are counted and discarded without modifying execution/accounting outcomes.

The collector cannot adjudicate scientific success, usage, auth, isolation or cleanup. A missing/failed exporter must be reported as unavailable observation; it must not become an automatic replay permission.

## Verification

See `VERIFICATION.json` and `/workspace/work/critic-deep-forensics-v1/public-client`. Unit/regression tests cover whitelist/reflection resistance, malformed/oversized envelopes, listener endpoint, default argument preservation, collector thread-start failure, child reaping, safe harvest and the existing role infrastructure. Native complete/incomplete/reasoning fixtures exercise the pinned optional observer. Old scientific ledgers and controls were not written.
