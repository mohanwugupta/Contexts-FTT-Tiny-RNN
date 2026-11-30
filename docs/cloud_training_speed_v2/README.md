# Two versus four numerical workers

The owner requested an isolated four-worker speed test after the v1 benchmark. Both cases run exactly the same four new initialization seeds (170020–170023), with 40 prior and 330 target updates each, for 1,480 updates per case and 2,960 total. They use the tested indexed accounting and the existing full-checkpoint zip format, deterministic one-thread Torch, and the same data/model/optimizer. No model API calls, production scheduling changes or live campaign writes occur.

The parent environment has a four-core CPU quota. The original numerical worker remains at its existing normal priority while benchmark workers run at lower priority. Thus this measures throughput with the lab still running, not an idle four-core machine. Four workers can be slower individually while completing the batch sooner. Peak memory is reported per process, not inferred from misleading nested-Docker aggregate stats.

The existing image, dependency snapshot, source-staging and restricted worker are reused, without installation, image build or model-request setup. Synthetic history is copied from the previous performance fixture; historical scientific training is not repeated. Every update's model/policy/optimizer/RNG digest, final full checkpoint contents and predictions must agree between worker counts. Both cases use separate ledgers and directories. Each worker retains original FULL-sync/before-attempt accounting, every-update checkpoint/fsync/replace and recovery guards. Isolation and cleanup receipts accompany results. No automatic retry occurs.

This is one fixed-order execution (two workers then four); timing noise, thermal state and shared-resource contention limit generalization. The test validates preassigned independent numerical jobs, not a production multiworker dispatcher or a fitted scaling law. Production still requires bounded atomic claims, crash recovery and shared-prior deduplication before parallel launch.

Reproduce in the existing prepared environment:

```bash
PYTHONPATH=.:src python -m experiments.cloud_training_speed_v2.benchmark \
  --out /absolute/fresh/output
PYTHONPATH=.:src python -m pytest tests/cloud_training_speed_v2 -q
```

`PLAN.json` pins the image, seeds and workload; source hashes pin the measured code. A subsequent process-inventory correction matches exact argv entries rather than substrings, to exclude helper shells. This affects only read-only inventory reporting, not scheduling, timing or numerical execution. Raw process snapshots are retained; the final non-disruption receipt identifies the actual native worker explicitly.
