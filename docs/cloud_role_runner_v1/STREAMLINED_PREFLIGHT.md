# Streamlined preflight and one complete offline diagnostic

The latest approved recovery passed login and all19 per-process isolation checks, then the quota CLI exited1 without timeout. Both operations cleaned up. This is an unresolved CLI/protocol startup failure; the saved stderr is needed to identify its exact cause. No specialist/model was dispatched. The existing failed ledgers,13.297 charged CPU seconds,120-second uncertain hold, null provider usage and original November28 17:05:02Eastern deadline remain unchanged.

## Checks reduced

Newly prepared runtimes opt into `combined-account-quota-v1`. One restricted app-server process performs initialize → account/read(refreshToken:false) → account/rateLimits/read(supportsLunaReserve:false). It replaces the separate login-status container and quota container. A successful role now needs **two** transport setups: one account/quota preflight and one model execution, instead of three. The native invoke caller and its usage/reservation handling are reused.

The preflight has35 execution seconds (the previous20+15 combined) and40CPU seconds (the previous20+20 combined), under the same campaign ceiling. Native auth and quota hooks share its in-memory result only within that approved role call. No cross-role conversation, auth or stale quota cache is introduced. Old pinned runtimes retain their legacy contract; existing approvals do not authorize changed code.

CLI metadata can be written inside the existing private tmpfs CODEX_HOME. The initial auth file is0400; the host credential is still hash-checked and never changed. Any legitimate temporary atomic auth refresh stays in memory, is discarded on teardown and is included in log redaction. There is no new host mount or persistent credential export. Making the entire application home read-only was an unnecessary integration restriction; this change is not proof it caused the reported quota exit.

## Checks retained and why

| Check | Treatment |
| --- | --- |
| Token/CPU/deadline ceilings; actual usage; individual call approval | Retained as owner requirements. Missing usage is never filled with zero. |
| Explicit included-usage permission | Retained. The locally generated installed CLI schema states that `ordinaryUsageAllowed:null` is unavailable and forbids inferring permission from percentages/reset times. No API-key, reserve-credit, paid fallback or credit consumption is enabled. |
| Per-process filesystem/process/network restrictions | Retained. They passed and are not the reported blocker; container creation dominates the observed overhead. |
| Full unit/regression/RPC synthetic tests | Automated in release CI. Do not ask the owner to repeat the entire suite during every Cloud handoff. |
| Parent-agent isolation certification | Still unverified and reported honestly; it is not silently upgraded by passed child-container tests. |
| Scientific scoring, thresholds, checkpoints,72h campaign | Unchanged. No training or new scientific experiment. |

The account/read and rateLimits/read methods are documented in the [official app-server guide](https://learn.chatgpt.com/docs/app-server#authentication). Local CLI0.171.0-alpha.13.2 help/schema were checked without a provider call; [CLI_SCHEMA_AUDIT.json](CLI_SCHEMA_AUDIT.json) retains field descriptions and source-schema hashes. This does not establish the Cloud CLI version or failure cause.

## Debug errors before another research approval

The incremental RPC bridge now records startup/EOF/JSON-RPC failures, stage and process CPU in PROCESS.json before exit. It rejects unsupported accounts, duplicate/out-of-order replies and unexpected requests. It never sends a model-turn, thread, purchase or credit-use method.

Release CI exercises both a successful account/quota exchange and an intentional JSON-RPC error **through the actual restricted Linux wrapper**, using synthetic peers, with no CLI credentials or real provider. Negative-fixture receipts must survive and resources must be removed. Unit tests also drive the original native invoke through exactly two mocked transports and reconcile its real-shaped usage receipt.

Source9100c0cff1127e47753ed7d91a96ff34cd917103 passed55 tests and all20 isolation checks in each of three actual container fixtures. The ordinary and RPC-success fixtures passed; the RPC-error fixture failed as intended with its error/CPU receipts retained and cleanup complete. Exact [acceptance receipt](STREAMLINED_LINUX_ACCEPTANCE.json) and [CI run46169140552](https://github.com/mohanwugupta/Contexts-FTT-Tiny-RNN/actions/runs/46169140552) preserve all outcomes. Existing18 regressions pass and original scientific seal583/155 is unchanged. No actual provider operation was performed for validation.

`diagnose` collects the saved failure plus four fixed local CLI version/help commands into one report. It reads no auth, opens no ledger, builds no image and contacts no provider. It does not create a rehearsal, reset a clock or authorize a retry. Help checks establish argument compatibility only; they cannot prove authenticated app-server startup or quota availability.

## One Cloud handoff now

Paste into the existing Cloud chat:

> Fetch current main into a clean code worktree. Run the offline diagnose command in docs/cloud_role_runner_v1/STREAMLINED_PREFLIGHT.md against the existing failed quota attempt and v2 runtime. Return the saved stderr category/excerpt, PROCESS error, installed CLI version and all help results together. Do not repeat installations, image builds, research tests or isolation fixtures. Do not open/change either failed ledger, launch another role, prepare another recovery or reset the original deadline. No auth/provider call is requested.

From that code checkout:

```bash
PYTHONPATH=.:src python3 -m experiments.cloud_role_runner_v1 diagnose \
  --runtime /tmp/srn-linux-role-runtime-v2/RUNTIME.json \
  --attempt /tmp/srn-live-rehearsal-recovery-v1/attempts/specialist_initialization/quota \
  --out /tmp/srn-quota-diagnosis-v1
```

Return `/tmp/srn-quota-diagnosis-v1/DIAGNOSIS.json` privately in the existing chat; raw role/credential logs must not be committed. An existing output path requires inspection, not automatic overwrite/retry. The next execution decision waits for the actual failure message. This version intentionally does not extend the one-recovery allowance or supply a third-attempt command.
