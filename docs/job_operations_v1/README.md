# Live numerical-job operations and versioned checkpoint re-evaluation

Extends the existing lab toolkit and contained worker. No new scheduler, agent runtime, GPU provisioning or scientific ledger. The owner subsequently authorized a fresh24h-per-arm A/B pair under the75%total weekly ceiling, with diagnosis/fix/resume for infrastructure errors; the prior study remains closed and separate.

Commands use the existing environment Python and scripts/lab:

- `inspect --run ROOT JOB`: identity-bound running status, cancellation request, receipt and cleanup status.
- `logs --run ROOT JOB --live`: current experiment stdout/stderr byte pages, marked provisional.
- `logs --run ROOT JOB --follow --duration 30`: newline-delimited JSON pages with separate stdout/stderr offsets. Ending follow does not stop the job.
- `wait --run ROOT JOB --timeout 30`: wait for terminal status AND verified cleanup. Timeout does not cancel.
- `cancel --run ROOT JOB --reason TEXT`: idempotent host request to trusted supervisor. No docker-kill/unsafe fallback. Old workers lacking the protocol are refused.
- `rescore --run ROOT JOB --out NEW_DIRECTORY [--evaluation PUBLIC_CASES.json] [--version NAME]`: explicit standalone numerical assay, not saved-data-only inspection.
- `operations-rehearsal --runtime-from EXISTING_ROOT --out NEW_DIRECTORY`: bounded no-training/no-LLM operational fixture.

## Receipts and live output

Future transport publishes a host-owned identity containing exact container/image/program/control identities. The control directory is mounted read-only in the container. The trusted supervisor observes cancellation, terminates only the experiment child, waits for its kernel CPU usage, exports partial artifacts and signs the usual receipt. Engine reconciles actual CPU and records cancelled distinctly from failed/completed. Attempted cancelled IDs cannot be replayed. A request is not a completed cancellation until the receipt and resource removal are verified; unknown cleanup/CPU stays unknown.

The supervisor forwards explicitly labeled base64 experiment-log chunks. Transport demultiplexes these into host-only live/STDOUT.log and STDERR.log; binary artifacts and receipt streams remain private. The live-log reader never reads auth logs, supervisor streams or container environments, and never executes commands in a numerical container. Symlink/hardlink/nonregular log inputs are rejected. Final saved experiment logs remain artifact-hash verified. Live logs are untrusted/provisional and may lag or differ if experiment code alters its own output files.

Initial Docker archive-based log access failed because this backend cannot expose the worker's tmpfs log files. Two failing rehearsal directories are preserved, with metered CPU and verified cleanup; they did not create unknown usage. The repaired supervisor channel passed real containment/cancellation tests. Isolation evidence is now written before candidate code so it survives cancellation.

## Versioned rescore

Rescore verifies original artifacts and source identity, copies the exact saved checkpoint into an independent bounded assay and runs original predict in two fresh workers. It never imports candidate source or deserializes checkpoints on the host. Each new destination records original checkpoint/source hashes, evaluator source hashes, image identity, dataset identities, raw probabilities, repeatability, scores and kernel CPU receipts. Original results are unchanged. New evaluator/data versions do not turn development data into untouched confirmation or repeated readouts into independent training replicates.

One assay permits at most60metered CPU seconds/150wall seconds; it uses no LLM/auth calls and authorizes no training. Arbitrary predict-code purity is not formally proven; architecture-specific diagnostics remain separate. Private/auth/vault paths are refused. Standalone assay/setup CPU must be included in subsequent cumulative accounting; no old study clock or budget is reset by this command.

## Validation

REGRESSION.log:320 relevant checks passed,14dependency warnings. Real final cancellation fixture `/workspace/work/job-operations-v1-cancel-final/REHEARSAL.json`: live marker observed, duplicate cancellation idempotent, cancelled status, signed CPU receipt and cleanup verified, zero outstanding CPU reservation;2.890595372metered CPU seconds. Real rescore `/workspace/work/job-operations-v1-rescore-final/RESCORE.json`: matching predictions in two fresh workers, unchanged original checkpoint,6.319289842metered CPU seconds, zero LLM calls and no new training. Earlier failed/superseded fixture usage remains in its own ledgers and is retained in next-run setup lineage.
