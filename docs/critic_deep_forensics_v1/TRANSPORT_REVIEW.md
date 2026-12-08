# Independent transport review

This branch adds a contained TLS/CONNECT native fixture; it does not change production transport or a scientific run.

## Latest failure exclusions

The latest clean round2 critic had complete stdin delivery, a valid process receipt,7.48seconds role CPU and2.94seconds relay CPU. The relay's long connection ended `client_eof` after593seconds, with encrypted downloads through592.95seconds. These are inconsistent with a local CPU cap, a10second relay I/O timeout, failure to establish CONNECT or a completely disconnected tunnel. The one `request_rejected` connection is expected from the wrapper's deliberately rejected isolation probe.

Current managed proxy scheme is HTTP (safe scheme-only environment inspection). The relay's `select` loop could mishandle already-decrypted pending bytes when its upstream is an SSLSocket for an HTTPS managed proxy; that path is not used by the current environment. We did not change it or claim it explains the call.

The relay exits on any EOF rather than supporting TCP half-close. A peer that sends write-EOF before receiving its response could lose a response; normal TLS clients do not use that request pattern here. The historical relay did not see EOF until client shutdown. Again this is not evidence of the current cause.

## Native TLS/CONNECT discriminant

Earlier native fixtures connected directly to plaintext HTTP on loopback. The new fixture runs the pinned native CLI, certificate verification and child process filter through:

1. The exact production `proxy.Handler`/`pump_tunnel`.
2. The actual production `connect_upstream` HTTP CONNECT handshake code.
3. A synthetic managed-proxy hop (also loopback).
4. A synthetic TLS service with a separate generated CA and leaf certificate for the fixed allowed hostname.

The entire container is `--network=none`, nonroot, read-only, with no real authentication or scientific run mounted. The only credentials are fake tmpfs strings. The synthetic server key is generated outside Git and has no external trust. The fixture CLI uses the custom Responses provider with WebSockets disabled: production built-in account routing, WebSockets, managed-proxy implementation and upstream generation remain outside this test.

Results:

| Case | CLI outcome | Input / tunnel volume | Wall |
| --- | --- | --- | --- |
| Complete large | `turn.completed` |150020stdin bytes; POST end marker seen;211312encrypted upload bytes total |0.44s |
| Stream complete | `turn.completed` |823970encrypted download bytes across fixture connections |1.28s |
| Stream incomplete | bounded timeout; no terminal; final client EOF |822836encrypted download bytes |4.08s |

Complete/incomplete cases differ by the final output and completion sequence, not the TLS/relay setup. There is no generic failure to carry an input larger than the historical critic or a stream larger than its ciphertext total through this local transport. This does not prove what the historical ciphertext contained.

The first fixture attempts incorrectly used a self-signed CA certificate as a leaf. They failed quickly at TLS establishment before any service HTTP request. A proper CA+non-CA leaf corrected that fixture. These failing records are retained, not interpreted as a production defect.

Artifacts: `/workspace/work/critic-deep-forensics-v1/transport/tls-native/double-connect-{complete_large,stream_complete,stream_incomplete}-v1/RESULT.json`. They report host+container CPU independently for future accounting. No stopped ledger was written.

## Separate wrapper edge case

An offline subprocess emitted a valid agent message and terminal usage, then stayed alive. `monitor_child` waited until its wall deadline and returned `timed_out=true`, even though its trace said `terminal_event_seen`. Evidence: `/workspace/work/critic-deep-forensics-v1/transport/POST_TERMINAL_HANG.json`.

This is a real post-terminal cleanup edge case, but it cannot explain the latest historical failure, which has no terminal event in either trace or captured output. No accounting behavior was patched as part of this investigation. Any future repair must preserve complete reply/schema/usage validation and distinguish a terminal role response from process-cleanup failure; blindly treating a terminal diagnostic count as scientific success would be unsafe.

## Reproduction

Generate a fresh synthetic CA and a distinct server leaf (`CA:FALSE`, `extendedKeyUsage=serverAuth`, SAN `chatgpt.com`) in an external directory. The runner consumes only `ca.crt`, `server-leaf.crt` and `server.key`; it never mounts the CA private key.

```sh
PYTHONPATH=.:src /workspace/.contexts-ftt-tiny-rnn-venv/bin/python tests/cloud_role_runner_v1/run_native_tls_relay_fixture.py --runtime /workspace/lab-restart-assets/role-runtime-v11-call-diagnostics/RUNTIME.json --cert-directory /workspace/work/critic-deep-forensics-v1/transport/tls-native/public --out /tmp/fresh-native-tls-complete --case complete_large
```

Other cases: `stream_complete`, `stream_incomplete`. Always use a fresh output directory. The runtime image and CLI must already exist; no provisioning or downloads occur.
