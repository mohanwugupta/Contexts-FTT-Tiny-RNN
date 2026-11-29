# Audit identity and owner question lifecycle

2026-11-29

Read AGENTS.md, REPO_MAP.md, PUBLICATION.md, current audit and messaging code and their tests. Scope is saved-only audit correction and message lifecycle. No live run writes, model calls, controller edits, launch or training.

RED regressions will reproduce eleven admission event records for seven unique candidates, token receipt duplication, and cached versus new jobs. Unique ledger nodes govern admitted candidates when available. Event records retain their raw counts for recovery diagnosis, while round and candidate identities deduplicate scientific counts. Do not convert failure or missing outcomes into success. Cost totals use unique call IDs and statuses, never sum repeated role events.

Owner questions default from request_report true. Messages with request_report false are persistent guidance. Optional keyword kind and persistent flags preserve the old positional signature. Resolutions require a saved completed coordinator reply explicitly declaring addressed_message_ids, an included receipt with matching call identity and packet membership. Delivery is not an answer. Resolution receipts append and are idempotent by call and label. Immutable existing packets remain unchanged, while future packets omit resolved questions and retain persistent guidance. Snapshot active job must have running ledger status.

Behavioral RED reproduced all six missing features. GREEN passed twenty-six focused and backward compatibility tests, including the new deliberation PI role names. Retain raw event kind counts separately from identity-based totals. Classify imported or cached jobs independently of completed and failed statuses. Unknown usage remains null while a known subtotal remains available. A stale last-job state no longer appears as an active worker.

Before final verification, add a regression that repeated conflicting completion records cannot erase an observed failed attempt. Deduplicate the call identity for costs, but retain a failed flag if any record for the same call explicitly failed. This preserves the error evidence rather than picking a favorable last event.

Final focused GREEN passed 27 tests in 0.12 seconds and the owned code passed git diff whitespace validation. Failure preservation, deduplicated admissions and costs, cached job provenance, question resolution, persistent guidance, PI coordinator matching, immutable packets, stale job clearing, null usage and all existing storage and messaging regressions passed. No live audit artifact or run state was overwritten. Console drafts were not modified.
