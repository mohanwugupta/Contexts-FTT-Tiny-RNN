# Output-limit diagnosis and bounded code-revision recovery

The first full-run revision failed with the explicit provider error `Incomplete response returned, reason: max_output_tokens`. The old source was209lines/11086characters. The reply expanded to469partial source lines/32998decoded source characters, returned as35177JSON characters, and ended inside run(). It was not a valid completed program. The plan combined source repair, data audit, representation alignment, switching diagnostics, checkpoint instrumentation and a continuation test in one complete replacement-source response.

This was not the600-second execution timeout (the CLI exited after244.98seconds), the4MiB capture bound, the100000-character source schema, or an isolation failure. Cleanup and CPU receipts were complete. The disabled-code-mode notice is expected in this restricted configuration; earlier successful calls use that same setting.

The32000-token reservation is an accounting estimate for input plus output, not an output-cap parameter. The installed CLI0.172.0-alpha.2 rejects `model_max_output_tokens` under strict local configuration validation; nested response/provider variants were also rejected. Offline-generated TurnStartParams exposes no generation-cap field. The cached context-window/tool-truncation metadata does not establish a numeric generation limit. No unsupported flag or larger accounting reservation is presented as a real output-limit increase. See [diagnostic receipts](DIAGNOSIS.json).

## Revision repair

A new opt-in `anchored-patch-v1` workflow sends the exact existing source and SHA to a patch author. The response contains at most two small exact-anchor edits, a short audit and deferred work. The host verifies the base hash and unique anchors, applies edits to an agent-program string, checks the complete program schema and AST, and saves a new immutable version. It never executes generated code on the host or edits the frozen scientific repository through this interface.

The first recovery step addresses source correctness only. Switching assays, representation diagnostics and continuation harnesses stay in an explicit saved backlog for later incremental work. The response schema leaves substantial room compared with the observed truncation point; it is not a claim about the unknown provider's exact token ceiling. Scientific methods remain open across successive revisions. A no-edit audit can reuse the original program. Invalid edits remain saved feedback rather than being treated as successful code.

## Accounting and restart

The owner explicitly authorized fixing and restarting this run. The one failed call remains `unknown`, with actual token counts null and the full32000reservation retained. That estimate is not relabeled as actual or a guaranteed upper bound. The unchanged50% weekly ceiling and48% admission boundary remain authoritative through fresh restricted pre/post-call quota reads, including the account usage already consumed.

An explicit recovery record is permitted only for this diagnosed, closed max-output failure: unchanged failed-row hash, verified isolation/cleanup and CPU receipts, no other uncertain numerical or CPU work, and an unexpired original deadline. The recovery reopens the control gate without altering the failed call row, spent/reset counters or start time. Any new unknown call is not covered by that adjudication and blocks again. Failure evidence and the original definition are archived before updated source pins are installed.

The saved critic and PI replies are reused. The next model request has a new patch-role identity and changed, narrower scope; the failed full-source request is not replayed. No image rebuild, dependency installation, new login, paid fallback, quota reset or deadline extension is performed.

Validation:213passed,8fixture-dependent skips,14warnings in19.26seconds, including base-hash/anchor safety, complete-interface validation, bounded revision planning, exact preservation of the unknown row/reservation/clock, rejection of unclosed containment, rejection of expired recovery and refusal to auto-acknowledge a later unknown call. Tests made no live role requests. Runtime restart receipts are saved under the existing run's recovery_v1 directory.
