# Training speed benchmark results — November 30, 2026

**Faster transactional accounting reduced wall time by 29.8%. Two independent numerical workers with that accounting achieved 2.76× baseline throughput.** The alternative checkpoint serialization was 10.8% slower than indexed accounting with the existing format and is not recommended.

| Implementation | Pair wall time | Throughput vs baseline | Summed worker CPU | Largest worker peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Original accounting, one worker | 314.9 s | 1.00× | 301.0 s | 527.7 MiB |
| Indexed accounting, one worker | 220.9 s | 1.43× | 211.2 s | 527.5 MiB |
| Indexed accounting + legacy checkpoint format, one worker | 244.8 s | 1.29× | 232.6 s | 531.0 MiB |
| Indexed accounting, two workers | 114.3 s | 2.76× | 214.4 s | 520.2 MiB |

Each row runs the same two initialization seeds, each with 40 native background-learning updates and all 330 target updates: 740 updates per row, **2,960 benchmark updates total**, zero model/API calls. These are deliberately truncated-prior, linear-activation fixtures; no scientific result or split-representation claim follows from this test. Unit-test optimizer operations are separate from the benchmark count. The history ledger contains 1,228,800 synthetic completed rows, not repeated historical training.

## Correctness and durability

Every one of the 370 per-seed update digests matches the corresponding baseline across model, policy, optimizer and RNG state. Final full checkpoint contents and all exported predictions also match, including the parallel case. All eight workers loaded their final checkpoint through the existing recovery guard without replay. An additional test interrupts a native prior after update 10, resumes it and verifies its complete update-20 state equals uninterrupted training. Counters independently audit against authoritative ledger rows; concurrent-process, rollback, uncertain-attempt and duplicate-replay tests pass. Trigger definitions are validated when opening the final implementation.

The full checkpoint still saves after every optimizer update, with file fsync and atomic replacement. SQLite remains WAL/FULL synchronous. No update batching, skipped checkpoints, changed mathematics, changed objective, reduced durability or relaxed resource/accounting guard produced these gains.

## Interpretation

A separate 100-read warm microbenchmark measured totals queries at 27.662 ms originally versus 0.0620 ms indexed; installation took 0.0485 seconds. This component improvement is much larger than whole-training improvement because full-state copying and checkpoint serialization remain expensive. In the first seed, the 40-update prior fixture fell from 5.04 to 0.86 seconds, while the target fell from 148.09 to 104.93 seconds. A full 38,400-update prior was not rerun, so its absolute speedup is unmeasured.

Two-worker throughput is 1.93× the indexed one-worker fixture, rather than a guaranteed doubling. Shared CPU, memory and storage traffic affect scaling. These are one two-seed fixture execution per case on a shared AMD EPYC CPU environment, not repeated independent timing trials or a fitted scaling law. Container creation/import/execution/removal are included in wall time; shared fixture creation and per-case ledger copy/index installation are excluded. Timers overlap and should not be summed.

## Next-campaign recommendation

Use the opt-in `FastStore` for numerical workers in a newly prepared campaign, with explicit installation and an initial full-scan audit. Retain the existing checkpoint format. This commit supplies the tested implementation and benchmark; **it does not change the production controller or select these options automatically**. Stage and hash the new module when preparing that next runtime.

The two-worker numerical prototype is validated, but the production queue still deliberately allows one running job. Enabling production concurrency requires an atomic bounded claim/lease and crash-recovery integration, including shared-prior deduplication; the benchmark uses preassigned independent jobs and does not establish that dispatcher behavior. Keep one production worker until that integration is tested. No speedup was hot-applied to the current run.

## Isolation, provenance and cleanup

Workers reused the existing pinned image and dependency snapshot without builds or installations. Their containers had nonroot/read-only/no-network/no-capability settings and passed the existing seccomp, network, execution, source-write, credential-sentinel and output-boundary checks. No authentication file was mounted or read. Container CPU/memory settings were requested as recorded; the nested daemon reports parent-cgroup aggregate stats, so those stats are not claimed as proof of per-container cgroup enforcement. Independent process CPU and peak RSS are in the receipts. All eight benchmark containers were removed.

The active checkout stayed at `d8801f4af140648bfb2e45b5f315ec0a4a786549` with no tracked diff; its controller and numerical worker continued throughout. No active source, ledger, budget, deadline, runtime, training state or campaign definition was changed. The benchmark source hashes pin what was executed; subsequent source edits only strengthened trigger-definition validation, added export tooling and made the fixture-count expression derive from case count. Numerical/serialization/trigger-update code is unchanged from the measured version.

Validation: **47 passed; one fixture-dependent archived-receipt test deselected**. Its missing-file failure is retained separately; no historical evidence was reconstructed. Setup failures are retained and catalogued in `SETUP_FAILURES.json`.

[Protocol](README.md) · [Timings and digest summary](receipts/RESULTS.json) · [Isolation, process and cleanup receipts](receipts/RECEIPTS.json) · [Executed source hashes](receipts/BENCHMARK_SOURCE_HASHES.json) · [Hardware](HARDWARE.json) · [Validation](VALIDATION_FINAL.log)

Raw fixture evidence remains at `/workspace/work/cloud48-training-speed-benchmark-v4`. Only small source/tests/receipts are published; no synthetic databases, model checkpoints, dependencies or credentials enter Git.
