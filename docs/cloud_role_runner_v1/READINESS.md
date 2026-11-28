# Linux native-role rehearsal readiness — November 28, 2026

Latest quota-stage update: login and19 per-process restrictions passed, then quota CLI exited1 without timeout. No model call. Streamlined new runtimes use one account/quota preflight; actual Cloud exit cause remains unverified pending saved stderr. Follow [STREAMLINED_PREFLIGHT.md](STREAMLINED_PREFLIGHT.md) for one offline diagnostic, not another recovery launch. Neither failed ledger or the original deadline is changed.

Update after the first approved Cloud attempt: Docker setup exhausted the login allowance before role start. The duplicate-mode defect and setup/execution timing contract are repaired. See [SETUP_TIMING_REPAIR.md](SETUP_TIMING_REPAIR.md) for offline recovery preparation under the original clock. The existing failed rehearsal must not be restarted with the old approval or a reset clock. The acceptance results below describe earlier synthetic checks, not a successful live call.

The Linux adapter and fresh bounded rehearsal are implemented and published. Start with [CLOUD_HANDOFF.md](CLOUD_HANDOFF.md); complete commands and scope are in [NATIVE_REHEARSAL.md](NATIVE_REHEARSAL.md).

## Verified

- Source commit `93ee1eebbc848d3a8d58dc33e4eead2f0a48c775`: [Linux CI run 46160535902](https://github.com/mohanwugupta/Contexts-FTT-Tiny-RNN/actions/runs/46160535902) passed 26 tests and 20 actual container restriction checks. The fixture used the native boundary's 60-second CPU budget and removed its containers/network. Exact receipt: [NATIVE_LINUX_ACCEPTANCE_NOV28.json](NATIVE_LINUX_ACCEPTANCE_NOV28.json). Earlier acceptance receipts remain preserved.
- Tests cover the published native invoke caller, independent specialist inputs, per-call approvals, known usage retained after invalid replies, unknown-usage holds, protected historical ledgers, and a complete mocked five-role loop with terminal stop. Mocked calls are not provider receipts.
- The owner's two existing test directories passed all 18 tests: [EXISTING_18_TESTS.log](EXISTING_18_TESTS.log).
- Original scientific seal passes all 583 entries and 155 implementation artifacts: [SCIENTIFIC_SEAL_FINAL_NOV28.json](SCIENTIFIC_SEAL_FINAL_NOV28.json). Frozen evaluator, historical results, checkpoints and original 72-hour campaign remain unchanged.
- RED/GREEN logs, failed publication-dependency check and corrections are retained in this directory and [SCRATCHPAD.md](SCRATCHPAD.md).

## Next action

In the existing successful Cloud environment, fetch current main into a clean detached worktree and follow the handoff through runtime preparation, synthetic fixture, fresh rehearsal preparation and the first approval request only. Reuse the accepted image and installed CLI; do not rebuild dependencies or repeat the numerical trial. Show the first immutable approval packet to the owner before any live call.

This fresh rehearsal has a 100,000 reported-token planning ceiling, 900 CPU seconds, six-hour wall ceiling, two proposals, one cached branch and zero model forwards/optimizer steps. Its five calls each require explicit approval. Preparation leaves start/deadline null; the first approved call starts the shared clock. No old reservation is released or old deadline reset.

## Remaining acceptance limits

No live agent, login/quota provider call, model forward or training was launched during this implementation. Actual provider token counts remain unavailable; no rehearsal clock has started. Cloud CLI/authentication/network compatibility and real usage receipts require the first approved role call. Missing usage, failed restrictions, stale approvals or uncertain cleanup stop dispatch with holds retained. Full isolation of the enclosing parent agent is not certified by these role-container checks.

The deterministic worker only independently rechecks published archived evidence. It does not execute either specialist's proposed future experiment and provides no new scientific confirmation. A successful operational rehearsal is required before considering a larger campaign; the sealed 72-hour campaign has not been launched.
