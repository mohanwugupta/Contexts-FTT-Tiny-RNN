# Storage and retrospective audit decisions

2026-11-28

Read AGENTS.md, REPO_MAP.md, PUBLICATION.md, the original Store schema and native training trace writer before implementation.

Preserve scientific results, counts, failures, proposals, checkpoints, live progress, optimizer and RNG state. Only explicitly completed jobs in a newly versioned run may have prior_practice.jsonl replaced by a lossless gzip file. Unknown status is left alone. Historical evidence is outside this policy. Verify streamed decompression SHA256 and original file identity before unlinking. Serialize compactors and publish with atomic rename. A changed trace aborts replacement. Keep failed original bytes.

Measure physical regular-file bytes without following symlinks. Stop admitting work when allocated run storage reaches 10 GiB or available filesystem space reaches 5 GiB. Reporting records reasons and never deletes history.

The audit reads generic state and role or phase events and optional original SQLite tables through a read-only connection. Missing actual usage remains null. Reservations are never actual usage. Counts describe observed records and expose malformed or missing sources. No model calls, training or optimizer work belong to this module. Retrospective outcomes remain exploratory.

RED tests precede implementation and will cover exact byte recovery, active and escaped path refusal, gzip conflicts, budget checks and null usage semantics. Controller integration contract is being coordinated before finalizing marker and layout.

The final marker is definition.json with version cloud-development-search-v1, new_run true and output_root equal to the resolved outer root. Native jobs live in data/jobs. The standalone jobs layout remains supported for lightweight fixtures. Existing Store job statuses veto caller completion claims for running, failed or unknown jobs.

The default interpreter lacked pytest. The preexisting repository virtual environment supplies pytest without installing anything. The first module-level RED capture was repeated by temporarily withholding the newly authored modules, then exposing them for GREEN. Six focused tests passed. This import check establishes the missing API baseline, rather than a scientific behavioral failure.

Before the next implementation change, add behavioral RED tests for optional completed target states.pt compression and catalog publication, false caller completion claims, malformed event records and controller value wrappers. The optional state archive must be explicitly requested and verified against a completed target Store payload. Retain raw pretrained.pt and progress.pt always. Add 64 MiB admission headroom to avoid admitting work at the exact disk boundary. This reserve cannot guarantee an arbitrary future job will fit and the controller must bound expected job output separately.

Behavioral RED found the unsupported target archive keyword and unparsed controller value wrappers. A second RED found missing proposal admission interpretation and removal occurring before catalog publication. GREEN now covers ten cases. Publish the verified gzip catalog before unlinking the original, so a catalog error retains the source. Read-only Store calls override duplicate outer usage records while their call IDs recover the actual role phase from outer completion labels. Controller proposal admission and explicit revision flags govern counts. A proposed or replayed diagnostic is never counted as an executed new scientific test.

Before final verification, add tests for a checkpoint file census, unknown unfinished role attempts, decompression failure and concurrent compactors. These checks do not invoke native learning. Checkpoint discovery records file metadata only and never deserializes model state. Missing role outcomes keep the error rate unknown instead of reporting an optimistic zero.

Thirteen storage and audit tests and six controller contract tests passed. Native provider receipts may contain input_tokens and output_tokens without total_tokens. Add one final regression for their aggregate and ensure cached_input_tokens remains a subset rather than an added cost. One missing component must leave the actual total null.

Final GREEN and REFACTOR passed all 21 tests in tests/cloud_development_search_v1 in 10.80 seconds, including the original native archive import with zero new optimizer work. The storage and audit subset has fourteen tests. Captured failing regressions and final output are preserved alongside this scratchpad. No model evaluation, training, model calls or installs were performed by this work.
