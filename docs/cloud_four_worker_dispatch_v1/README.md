# Four-worker dispatch for future lab runs

New `experiments.cloud_development_search_v1 prepare` calls now default to **four numerical workers**, with the tested transactional accounting and the existing full-checkpoint zip format. This changes numerical training capacity, not the number of LLM hypothesis/critic/PI roles. No future campaign has been launched by this implementation task.

Existing prepared definitions without `numerical_dispatch_version` retain their original serial path. The active campaign, its checkout, image/runtime artifacts, ledgers, hypotheses, budgets and deadlines were not changed. A running definition cannot switch worker counts through a `run` argument; worker count is selected and recorded during fresh preparation.

For the next fresh run, use the existing prepare command and optionally make its new default explicit:

```bash
PYTHONPATH=.:src python -m experiments.cloud_development_search_v1 prepare \
  --out /path/to/fresh-run \
  --runtime /path/to/existing/RUNTIME.json \
  --numerical-image sha256:EXISTING_LOCAL_IMAGE_ID \
  --dependencies /path/to/existing/dependencies \
  --numerical-workers 4
```

The supported prospective counts are 1, 2 and 4. Preparation stages and hashes the lease/fencing module and `FastStore`; it installs/audits counters only in that fresh ledger. It does not build an image, install dependencies or request a model turn. Existing preparation checks and role/account/quota prerequisites still apply.

## Scheduling and ownership

```mermaid
flowchart LR
    P[PI selects comparison] --> R[Deduplicate priors and enqueue ready jobs]
    R --> C[Atomic claims and CPU reservations: at most four]
    C --> W[Up to four restricted numerical containers]
    W --> D[Drain entire batch and verify cleanup]
    D --> K[Close ownership and compact completed outputs]
    K --> R
    R -->|No remaining work| S[Summarize for critic and PI]
```

Each claim commits a unique durable token, job ownership and CPU reservation in one SQLite transaction. Global active ownership bounds simultaneous dispatch, including competing claimers. Each host worker thread opens its own SQLite connection. Each numerical process uses the indexed store, checks its token before attempted updates, and may charge only its own job. Original CPU/update/deadline/stop and before-attempt/no-replay checks remain in force. Reservations share remaining CPU capacity across a batch; the existing per-job maximum stays 18,000 CPU seconds. Four workers do not multiply the campaign's CPU budget.

The main dispatcher alone schedules newly dependency-ready jobs. Prior keys retain the existing model/prior/seed/library identity and omit target-only settings, so matched arms reuse one prior. Transactional enqueue rejects changed identities and reserves updates only once. Dependent jobs receive the completed prior's verified path and content hash. With only two ready priors, only two workers run; four slots help once additional independent jobs are ready.

Each container gets its own probe/scratch output directory. Permission adjustment touches only that job's artifacts and receipt directory. Completed-job compaction waits until every container in the batch is drained, so it cannot race another worker's checkpoint writes or permission changes. All existing nonroot/read-only/no-network/capability/seccomp settings remain; credentials are not mounted.

## Failures and restart

Ownership is non-expiring. A timestamp or a dead/reused PID never authorizes replay. Startup rejects unresolved ownership or unowned running jobs **before another role call**. Capacity is released only after container cleanup, reconciled CPU, terminal job status and no uncertain optimizer attempt. Token mismatch rejects stale workers.

A failed worker does not cancel cleanup of the others: the whole batch drains, completed evidence is retained and compacted, and no replacement work is admitted during that drain. A known contained failure with complete global usage accounting can enter the existing recoverable branch-quarantine path so the PI can adapt. Unknown transport/CPU usage, uncertain optimizer attempts or failed cleanup remain held and require explicit adjudication.

For read-only inspection, open the saved ledger with its exact saved budgets and call `parallel.unresolved(store)`; inspect the corresponding `numeric_attempts`, worker receipts, CPU rows and saved update/checkpoint hashes. Verify the named containers are stopped/removed before any resolution. `quarantine_stopped` is an explicit trusted-host adjudication helper: it marks ownership/job uncertain, preserves every usage hold and attempted-step row, and does not requeue or restore admission. `release` can close a reconciled terminal claim after verified cleanup; it cannot clear unknown usage or uncertain attempts. This change intentionally provides no automatic stale-lease expiry or retry command.

## Validation and evidence

* **157 tests passed, 8 archived/environment fixture cases skipped**. This includes concurrency races, four-slot/global CPU caps, atomic rollback, shared-prior deduplication, ownership fencing, startup guards, retained unknown usage, batch drain on error, future prepare defaults/source staging and legacy compatibility.
* Real restricted-container fixtures exercised four priors and four dependent targets at four workers, plus the corresponding one-worker run. The paired comparison performed 240 fixture optimizer updates. An earlier four-worker smoke performed another 120; all three fixtures made zero model/API calls and removed their containers.
* For all four initialization seeds, the complete prior and target checkpoint contents (including optimizer and RNG) and every saved prediction match between serial and four-worker execution. The fixtures use one background episode and ten target steps; they establish implementation parity, not research outcomes or a full-campaign speed guarantee.
* The two-worker/four-worker throughput measurement remains [the separate v2 benchmark](../cloud_training_speed_v2/RESULTS.md): 245 versus 152 seconds for the same four-seed workload. That measured resource contention; no additional speed multiplier is claimed from the short integration fixtures.

[Regression output](VALIDATION_FINAL.log) · [Serial/four parity hashes](receipts/PARITY.json) · [Four-worker receipts](receipts/four-RESULT.json) · [Serial receipts](receipts/serial-RESULT.json) · [Four-worker lifecycle and cleanup](receipts/four-LIFECYCLE.json) · [Active-run preservation](NON_DISRUPTION.json).

Raw fixtures are saved under `/workspace/work/cloud48-four-worker-integration-fixture-v1`, `/workspace/work/cloud48-four-worker-integration-fixture-v2` and `/workspace/work/cloud48-four-worker-serial-fixture-v1`. Only compact sanitized receipts are published: environment/credential fields from Docker inspection are excluded, as are all ledgers, checkpoints and dependency trees. After the paired native fixtures, additional startup and uncertain-release checks were tightened and verified by failing-then-passing tests; numerical mathematics, worker execution and successful completion paths are unchanged.
