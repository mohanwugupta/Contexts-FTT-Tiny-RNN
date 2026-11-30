# Isolated training speed benchmark v1

This namespace tests infrastructure changes for a future campaign. It does not change the active lab, scientific model, objective, optimizer, seeds, stopping rules or scorer. No model API requests are made.

## Candidates

* `FastStore` maintains attempted-update and outstanding-reservation counters using SQLite triggers inside the same transactions as the authoritative rows. Existing rows remain intact. Installation requires explicit opt-in; `audit_counters()` independently scans the ledger. FULL synchronous commits, before-attempt charging, uncertain-update holds and no-replay recovery are retained. Trigger definitions are checked on every open.
* `atomic_legacy` changes only PyTorch serialization format. It retains a full checkpoint after every update, file fsync and atomic replacement. This is a benchmark candidate, not a production default.
* Two process-isolated workers run different seeds against one shared fixture ledger. Their jobs are assigned in advance. The production queue deliberately permits only one running job; this benchmark does **not** enable production concurrency. That requires a separately reviewed dispatcher and recovery protocol.

## Reproduce

Use an already prepared managed environment with its existing image, Docker daemon, Python environment and dependency snapshot:

```bash
PYTHONPATH=.:src python -m experiments.cloud_training_speed_v1.benchmark \
  --out /absolute/fresh/benchmark-directory
PYTHONPATH=.:src python -m pytest tests/cloud_training_speed_v1 -q
```

The command reads the selected active-run pointer for its existing image and heartbeat, but never opens its ledger or mounts its directory. Output must be fresh and outside the active run. Source and sentinel fixtures are staged separately; no credentials are mounted. Docker is requested with no network, nonroot, dropped capabilities, read-only source/root, one CPU per worker, 2 GiB memory and a 420 CPU-second limit; an in-process seccomp probe verifies denied networking, execution and writes. At most two benchmark workers run concurrently, each with one Torch/BLAS thread and lower process priority. The managed nested daemon's aggregate `docker stats` is not treated as proof of per-container cgroup enforcement; worker process CPU and peak RSS are recorded independently.

Each case uses two distinct non-campaign initialization seeds (170010/170011), two fixed background episodes (40 updates) and a complete 330-update target fixture. A 1,228,800-row synthetic completed ledger simulates history without performing those historical optimizer updates. Eight workers perform 2,960 actual fixture updates in total. Unit-test optimizer updates are separate from these benchmark counts. These short priors establish implementation parity, not scientific outcomes or full-campaign speed.

All cases compare every update's model, policy, optimizer and RNG digest, final full checkpoint contents and predictions. Parallel workers have independent RNG states. Checkpoint file bytes can differ between serialization formats; loaded contents must match. Container creation, imports, execution and removal are included in case wall times; shared source/history creation and per-case ledger copying/index installation are excluded. Component profiling includes overlapping timers and should not be summed. Each worker records cleanup even on failure.

## Validation limits

The archived test `test_cached_v4_replays_without_rewriting_original_failure` cannot run in this checkout because `research_search/database/backend_validation_v4/receipt.json` is absent. The failure is retained in `VALIDATION.log`; `VALIDATION_AVAILABLE.log` records the available tests with that fixture-dependent case deselected. No historical receipt was reconstructed.

The first setup attempt ended before any worker launched and its terminal traceback was not retained. The second has a captured wrong-asset-path error. A third failed before training because this environment's umask made the sentinel directory private. Fresh output directories preserve these failures. The successful benchmark explicitly corrects only its own sentinel directory permissions. No active-run permissions changed.
