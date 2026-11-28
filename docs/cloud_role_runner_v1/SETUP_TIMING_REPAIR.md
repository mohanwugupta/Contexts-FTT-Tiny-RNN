# Docker setup timeout repair and approval-only recovery preparation

The supplied saved receipts now establish the failure stage: setup left insufficient time in the login transport's old 20-second total allowance before any agent-start operation. The reported 21.535-second total includes cleanup; the old one-second startup guard could stop work before all 20 seconds elapsed. Every recorded Docker command succeeded. PROCESS.json and ISOLATION.json are absent; this is missing execution evidence, not a failed isolation test. TRANSPORT.json was empty because of the separately repaired duplicate-mode error. Individual command durations were not saved, so the slowest Docker operation remains unknown. This does not establish a CLI/authentication/provider failure.

## Implemented correction

- Native transport gives infrastructure setup up to 60 seconds, then preserves the original CLI execution allowances: login 20 seconds, quota 15 seconds, model execution as passed by the native caller (at most 600 seconds). This changes an infrastructure allowance, not any scientific threshold.
- Both phases are clipped to the original saved campaign deadline. Each setup command and relay readiness wait is clipped to the remaining setup/outer allowance. Exhaustion or cancellation prevents role start. Execution cannot restart its clock.
- Legacy/direct launch callers retain their original total timeout unless they explicitly supply an outer campaign allowance. There is no implicit increase to the six-hour, 900-CPU-second or 100,000-token campaign ceilings.
- Docker command records now include phase, elapsed duration, offset and requested timeout. Relay and agent start requests are recorded. Receipts distinguish setup, execution and cleanup durations and whether role start was requested. Cleanup remains bounded and may finish after a deadline solely to remove resources.
- Mount, seccomp, image, TLS, network, provider-use and scientific evaluator rules are unchanged. The duplicate-mode fix remains in place.

RED30/GREEN31 demonstrate that 21 seconds of successful setup leaves the full 20-second login execution allowance, while setup/outer/execution exhaustion and cancellation still stop work. GREEN38 passes all 43 tests, including a newly approved mocked native call from inherited-clock recovery. The existing 18 regressions and scientific seal are recorded separately. Synthetic success does not certify live authentication, usage or enclosing-parent isolation.

Independent Linux acceptance for source085f958e3137c5dee433713c49f32ce467c625c3 passed all43 tests and20 actual container checks in [run46165810601](https://github.com/mohanwugupta/Contexts-FTT-Tiny-RNN/actions/runs/46165810601). Exact versioned proof is [SETUP_RECOVERY_LINUX_ACCEPTANCE.json](SETUP_RECOVERY_LINUX_ACCEPTANCE.json). No Codex credentials, real model or training were used in that fixture.

## Existing failed rehearsal remains untouched

`recover-prepare` supports only this specific first-login setup failure. It copies the stopped predecessor privately, reads SQLite/WAL only on the copy, verifies zero agent calls/optimizer steps/jobs/candidates and confirmed cleanup, and creates a separate pending recovery ledger. It preserves the original absolute start/deadline, limits, historical charges, holds and failed evidence. A conservative missing-preflight CPU hold of up to 120 seconds is retained; recovery preparation CPU is charged separately. Old zero ledger tokens are not reported as verified provider usage.

The new request binds repaired code/runtime and must receive **new individual approval**. Preparation performs no auth read, login, quota or model call. The stopped original ledger cannot be reopened by this path. Predecessor hashes are checked again before opening the recovery ledger. Different image/binary/CA/managed policy, uncertain work/cleanup, changed evidence or an expired original deadline block preparation. There is no recovery-of-a-recovery loop and no reset of the six-hour clock.

## Paste into the existing Cloud chat

> Fetch current main into a new detached worktree and follow SETUP_TIMING_REPAIR.md through runtime preparation, the synthetic fixture and recover-prepare only. Preserve /tmp/srn-live-rehearsal-v1 byte-for-byte. Reuse the accepted image and installed CLI. Return the new approval packet, inherited absolute start/deadline, CPU charges/holds and synthetic receipt. Do not call a live role, login/quota probe, rebuild/install, retrain, start the72h campaign or reset a deadline. If the original deadline has elapsed, report that and stop.

From the existing checkout:

```bash
git fetch origin main
git worktree add --detach /tmp/srn-role-setup-repair-v1 origin/main
cd /tmp/srn-role-setup-repair-v1
export PYTHONPATH=.:src

python3 -m experiments.cloud_role_runner_v1 prepare \
  --out /tmp/srn-linux-role-runtime-v2 \
  --image "$(cat /tmp/srn-cached-adapter-tls-v1/image-id)"

python3 -m experiments.cloud_role_runner_v1 fixture \
  --runtime /tmp/srn-linux-role-runtime-v2/RUNTIME.json \
  --out /tmp/srn-linux-role-fixture-v2 --cpu-seconds 60

python3 -m experiments.cloud_role_runner_v1.rehearsal_cli recover-prepare \
  --from-out /tmp/srn-live-rehearsal-v1 \
  --previous-runtime /tmp/srn-linux-role-runtime-v1/RUNTIME.json \
  --out /tmp/srn-live-rehearsal-recovery-v1 \
  --runtime /tmp/srn-linux-role-runtime-v2/RUNTIME.json
```

If the accepted old runtime uses `/run/codex-docker/docker.sock`, pass that exact `--socket` to runtime preparation. Existing output paths require inspection; do not overwrite or invent another run to evade checks. A partial preparation is retained for review, not retried automatically. The historical failed tree and all runtime/role directories stay private.

**Stop at the new approval packet.** The original approval SHA cannot authorize repaired code. After the owner approves the exact new packet, the existing `call` action can use the recovery output and v2 runtime; no such call is launched or authorized by this document. No full-campaign start command is supplied.
