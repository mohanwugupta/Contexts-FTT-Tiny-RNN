# Repeated critic timeouts: deep transport audit

## Finding

The recurring failure is a role wall-time expiry, not a demonstrated Python stdin deadlock. The trusted wrapper ends CLI execution at approximately595seconds, reserving finalization inside the existing600second role allowance. The saved CLI output reaches thread.started and turn.started but never contains a terminal turn or token usage. Later relay receipts show a connection open for about593seconds, with bidirectional encrypted traffic until client shutdown. The earlier310second relay defect is therefore not the cause of those later failures.

The unresolved boundary is between provider response processing and the CLI's terminal turn event. Encrypted traffic cannot distinguish reasoning, keepalives, retries or other protocol data. We cannot establish whether the original provider stalled, the model was still generating, or a service/client response never completed. We must not assert that the LLM is innocent or that its reasoning failed. The historical traces cannot answer that question.

## Evidence and exclusions

- A critic with89958bytes of input completed in22.7seconds; its same-schema successor with112488bytes timed out. Another112950byte attempt timed out. A97718byte PI input completed in27.7seconds. Size alone is not a diagnosis.
- The Code Mode warning appears in failed calls, successful critic/PI calls and a successful native-CLI protocol fixture. The fixture's outgoing model request advertises no tools. That warning alone is not an execution blocker; enabling a tool host is not justified.
- CPU was measured and well below the role CPU ceiling. Isolation and cleanup passed. The wall expiry, not missing cleanup or an inferred quota boundary, terminates these calls.
- The separate numerical import failure was confirmed to be public-source0700/0600 permissions, repaired in76c1ab2. It occurs before generated training, not inside the critic. That fix was not exercised by new live numerical work before the next critic timeout.

## Confirmed defects addressed in this change

1. **Implicit CLI retries.** A network-disabled local service that ends a response before response.completed produces six model-request POST attempts with the pinned CLI's defaults. The controller's one-call/no-retry policy did not govern these internal attempts. Overriding the built-in openai provider's retry fields is rejected by this CLI version; that candidate was discarded. Production provider selection, ChatGPT routing, authentication and model settings remain unchanged. The trusted wrapper now stops on the CLI's public Reconnecting notice. The native regression fixture observes one POST and an explicit cli_retry failure, rather than the six-attempt loop. This controls announced retries; it cannot guarantee visibility into retries the CLI/service does not expose. It is not proof that retries caused historical timeouts, whose saved logs have no reconnect event.
2. **Silent partial-input acceptance.** monitor_child previously swallowed BrokenPipeError and cleared pending stdin. An early CLI stdin close could discard pinned input without a specific delivery error. It now fails explicitly at stdin_delivery, preserves measured receipts and does not claim the prompt was consumed.
3. **Missing execution diagnostics.** Payload-free I/O snapshots record expected/written stdin bytes, completion of delivery, stdout/stderr byte counts and last activity, fixed event/item categories, terminal-event presence and announced retry. Atomic snapshots are available during execution and retained independently of the final process receipt. They are diagnostics, never token usage, scientific evidence, isolation proof or justification to retry.
4. **Failure masking.** The owner-hold guard previously replaced the actual timeout with New or changed usage hold. New operational records retain the call ID, role and concrete timeout/input/reconnect category while preserving the hold. No acceptance/reconciliation rule is weakened.

## Native integration coverage

Earlier synthetic fixtures exercised our wrapper but not the native CLI's provider protocol. The new explicit fixture runner uses the pinned binary inside a nonroot, read-only, network-none container. A synthetic loopback Responses peer and fake authentication exist only in tmpfs; no host authentication, credentials or scientific roots are mounted. The production process filter is applied to the CLI child. The fixture provider is local and never a paid/API fallback.

Validated cases:

- A150020byte prompt reaches the service with its end marker; structured reply and terminal usage events complete normally. This exceeds the failed critic prompt sizes.
- A stream missing its completion event triggers cli_retry and is stopped before a second POST in the native fixture.
- A deliberately silent local service reproduces the historical three-event signature and a bounded timeout after complete input delivery. This demonstrates that the signature can arise downstream of local input delivery; it does not identify the historical upstream cause.
- A full contained wrapper fixture passes isolation, complete input delivery, trace harvesting and cleanup without a provider request.
- Unit tests cover fragmented event lines, early stdin close, fixed metadata categories, payload/credential exclusion, terminal classification and fail-fast reconnect handling.

Reproduce with an installed pinned runtime and existing immutable image; the runner never provisions/downloads anything:

```sh
PYTHONPATH=.:src /workspace/.contexts-ftt-tiny-rnn-venv/bin/python tests/cloud_role_runner_v1/run_native_protocol_fixture.py --runtime /workspace/lab-restart-assets/role-runtime-v11-call-diagnostics/RUNTIME.json --out /tmp/fresh-native-fixture --case complete_large
```

Other cases: missing_terminal and silent_upstream. Use a fresh output directory each time. Detailed evidence is at /workspace/work/role-transport-audit-v1/VERIFICATION.json.

## Scope and remaining uncertainty

This is a future-source/runtime repair. No live provider calls, neural training, rescore, study restart, clock extension, model/reasoning changes or scientific strategy changes occurred. Original failed calls and unknown usage remain unchanged. A live success claim is not supported by the offline fixtures. Another uninstrumented restart is not warranted by these tests alone: use the new diagnostic runtime for any separately authorized attempt and distinguish a local delivery failure, announced reconnect, or wait for terminal response. A persistent upstream-completion stall may require provider-side response diagnostics; do not infer it from encrypted byte counts or extend deadlines silently.

## Verification result

234 automated checks passed. All three native protocol cases and the full contained wrapper fixture passed. The binary, model/reasoning settings, authentication/routing, role/campaign clocks, CPU limits and scientific inputs were retained. The prepared runtime is /workspace/lab-restart-assets/role-runtime-v11-call-diagnostics/RUNTIME.json; it has not been deployed to a study. The incompatible provider-override candidate is retained only as failed engineering evidence and is not selected.
