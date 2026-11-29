# Owner guidance and answered questions

The chat relay uses `queue_message(root, text, target='coordinator', request_report=True, client_id=None, *, kind=None, persistent=None)`. Existing positional callers retain the same meaning. A request for a report defaults to a question. Setting `request_report=False`, `kind='guidance'` or `persistent=True` creates persistent guidance. Persistent guidance remains eligible in future matching contexts. Legacy records infer the kind from their saved report flag without rewriting the original message.

Submission means the owner message was saved. Staged means it entered an immutable role packet. Included means a completed role call used that packet. None of those states establishes that the question was answered.

After a coordinator reply explicitly declares `addressed_message_ids`, the controller can call `acknowledge_messages(root, label, message_ids, call_id)`. Save the reply and role completion event, then mark the packet included before acknowledging. The acknowledgement verifies the coordinator role, exact call, packet SHA256, included IDs, declared IDs and actual saved completion event. Legacy coordinator roles and `delib_pi_` roles qualify. The pool revision role does not qualify.

Acknowledgements append durable resolution receipts. Repeating the same acknowledgement is idempotent. Future packets omit resolved questions while retaining persistent guidance. Existing packets never change. `list_messages` exposes `kind`, `persistent`, `resolved`, `deliveries` and `resolutions` so inclusion and answer state remain distinct. A persistent directive may have an acknowledgement receipt while its resolved flag remains false.

The CLI accepts `send --out RUN --text TEXT --target coordinator --kind guidance --persistent` for recurring guidance. The `--no-report` option preserves the ordinary report flag behavior. `resolve --out RUN --label LABEL --call-id CALL --message-id ID` uses the same evidence checks and cannot mark an undelivered or undeclared question answered.

The progress snapshot reports an active job only when exactly one job is running in the ledger. An old state-file job pointer cannot make a completed job appear active. Missing or unfinished token receipts leave actual total tokens unknown, with known reported tokens provided separately.

No polling operation calls a model. No live run was changed to test these APIs.
