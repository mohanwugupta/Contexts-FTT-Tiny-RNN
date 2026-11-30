# Four-worker throughput results — November 30, 2026

Four workers delivered **1.61× the throughput of two workers**, reducing batch wall time by **37.8%**, for exactly the same four-seed workload. These are batch throughput measurements; an individual network did not become faster.

| Workers | Four-seed batch wall time | Summed worker CPU | Largest worker peak RSS |
| --- | ---: | ---: | ---: |
| 2 | 244.6 s | 456.3 s | 526.2 MiB |
| 4 | 152.1 s | 447.7 s | 528.9 MiB |

Each case performs 1,480 native optimizer updates: four seeds × (40 prior + 330 target). Both cases together perform 2,960 updates and zero model/API calls. The previous v1 timing used only two seeds, so its raw wall times are not a direct comparison to this four-seed batch.

Every update's model, policy, optimizer and RNG digest matches across worker counts for every seed. Final full checkpoint contents and predictions match. All eight workers passed isolation, independent ledger audits and checkpoint recovery checks; all eight containers were removed. The same indexed accounting, original checkpoint format, full checkpoint/fsync every update, CPU-only deterministic single-thread mathematics, image and installed dependencies were used throughout. No builds, installs or setup-model requests occurred.

## Resource penalties and scope

The environment exposes roughly four CPU cores through its parent quota. Four benchmark workers ran at lower priority (nice10), alongside the unchanged normal-priority lab worker (nice0). They therefore competed for CPU. Sampled observation: 2 benchmark workers: lab averaged 0.91 CPU cores over 76 sampled seconds; 4 benchmark workers: lab averaged 0.80 CPU cores over 137 sampled seconds. Read-only process samples are included; they cover partial case windows and are not controlled measurements of the live lab's training throughput. The lab remained running and retained its original configuration, deadlines, budgets and training state; temporary resource contention is distinct from reconfiguring or restarting it.

The largest sampled sum of benchmark process RSS was 2.01 GiB, including shared pages counted more than once. Process peak RSS is reported above. The nested daemon's parent-cgroup aggregate stats do not prove individual-container CPU/memory limit enforcement. The commands retain the requested resource limits, no-network/nonroot/read-only/cap-drop settings and in-process seccomp checks in the receipts.

Use this result when choosing capacity for the next standalone campaign. Four workers can help when four independent jobs are ready; they do not remove prerequisite dependencies or increase the number of hypothesis-generating LLM agents. The production queue remains unchanged and single-worker: atomic bounded claims, crash recovery and shared-prior deduplication still require integration before a production parallel launch. Do not increase the active campaign's workers based solely on this fixture.

This is one fixed-order timing execution (two then four), four benchmark initialization seeds, a short prior and a full target schedule on a shared machine. It is not a full-campaign timing guarantee or fitted scaling law. Container startup/import/execution/removal is included; synthetic-history preparation and per-case ledger copying/index installation are excluded. Prior synthetic ledger rows are not new historical training.

## CPU expansion

Cloud environment status and the available configuration tools were inspected. No CPU/RAM resize control is exposed to this chat. This does not establish what larger machine sizes the account might offer elsewhere. A separately provisioned larger CPU machine is an option for a future campaign; no hardware purchase, resize or migration was performed. An 8–16-core CPU host is a reasonable benchmark target before adding GPU complexity for these small networks.

## Evidence

[Protocol](README.md) · [Timings](receipts/RESULTS.json) · [Isolation/parity/cleanup](receipts/RECEIPTS.json) · [Resource summary](RESOURCE_SUMMARY.json) · [Process continuity](NON_DISRUPTION.json) · [Source hashes](receipts/BENCHMARK_SOURCE_HASHES.json) · [Five schedule tests](VALIDATION.log).

The measured runner's initial substring-based process inventory also listed helper shells; exact-argv verification excludes those in the separate continuity receipt. The subsequent correction changes inventory reporting only. Numerical code and scheduling were unchanged during execution. Raw evidence: `/workspace/work/cloud48-training-speed-four-v1`. No ledgers, model checkpoints, dependencies or credentials are published.
