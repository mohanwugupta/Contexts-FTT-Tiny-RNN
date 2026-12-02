# Controller reliability audit and fixes

Scope: the existing new cohort starting at administrative label287, not recovered historical trials. No scientific target, evaluator, role architecture, model, numerical-worker count, budget, deadline or isolation policy was changed.

## Findings and implemented corrections

- **A single remote backup push failure stopped the controller.** Backup now retries only the push of the already-created local snapshot/commit, at most3attempts with1/2second backoff. It never recollects, recommits or repeats a model/training call during these retries. Each attempt has a separate immutable sanitized receipt under research_records/backup_attempts. A persistent failure still blocks rather than running indefinitely without durable preservation. The previous successful DURABLE_BACKUP.json is not replaced by a failure.
- **Optional storage maintenance ran before publishing a completed role wrapper and could hide its result.** The wrapper and research-record link are now published before maintenance. Transient filesystem OSError during optional byte sharing is deferred with an immutable research_records/storage_maintenance receipt; measured maintenance CPU is reconciled. Free-space admission guards remain enforced. Integrity mismatches are converted to operational RuntimeError and still stop, so they cannot be swallowed by the plan validator as an invalid scientific proposal. A fault-injected manager test confirms the phase is retained and reused without repeating the role after maintenance failure.
- **Compaction assumed every cleaned setup attempt contained a staged CLI binary.** A missing binary is skipped and listed only for explicit pre-start setup failure with role_start_requested=false and execution0. Missing binaries after completed execution remain integrity failures. Existing active/unclean transports, hashes and archived file bytes stay protected.
- **Oversized JSON list entries exposed only an omitted-item pointer.** Their bounded index now includes small fields and exact nested paths to large fields. Coverage remains partial, and no missing measurements are invented. This avoids repeated outer-list reads or authoring extraction code merely to discover a document's keys. Existing cached incomplete reviews remain historical records; a genuinely new review still uses reanalysis_reason, or a newly targeted section.

## Existing controls retained

Strict pre-role setup proof and recoverable feedback, quota-only setup retries, READY reply reuse after quota interruption, private official authentication refresh, SQLite WAL/busy timeout, four-worker numerical containment, immutable program/job identity, storage headroom and content-deduplicated backups already exist. Completed/failed checkpoints and negative results are retained. No broad automatic model retry, watchdog restart loop, credential reset, daemon restart, evidence deletion or ignored integrity/usage hold was introduced.

Disk inspection showed approximately54GiB free on a63GiB filesystem; there was no current reason to delete scientific artifacts or expand the storage limits. Temporary storage maintenance and actual loss of recording capacity remain different situations: an unwritable evidence store or exhausted disk can still correctly stop the lab.

## Validation

RED.log retains five initially failing targeted tests. GREEN.log records338passed,10skipped,14warnings in35.95seconds across open/controller/records/role-runtime/target/four-worker/speed suites. Six new tests exercise push-only retry with one commit, persistent-push failure retaining prior success, useful partial JSON indexes, strict handling of missing staging snapshots, optional-I/O versus fatal-integrity classification, and saved-role reuse after injected maintenance failure. Offline tests dispatch no model/training calls.

## Remaining limits

Managed machine interruption, unavailable provider/auth/quota services, unknown post-start usage, failed containment cleanup, true disk exhaustion and corrupted scientific/runtime evidence can still stop safe admission. Permanent backup failure also remains actionable. The hourly health watch alerts; it does not automatically restart or reinterpret evidence. No reliability guarantee or measured throughput gain is claimed from passing tests. Existing original admission1796351144.680968 and completion grace1796352044.680968 and50percent weekly ceiling/48percent dispatch stop remain unchanged.

Deployment uses a drained numerical/model boundary, unchanged ledger hashes and same runtime/image/dependencies. A source snapshot, before/after receipt and fresh remote backup precede restart; LIVE_VERIFICATION.json records the subsequent observation.

Saved transport receipt inventory at audit time contained three unsuccessful transports: two quota-preflight setup timeouts and one role setup timeout, all with cleanup confirmed. Existing earlier repairs address those classes. This inventory does not cover every possible future failure, nor treat invalid experiment code or failed numerical jobs as infrastructure outages.
