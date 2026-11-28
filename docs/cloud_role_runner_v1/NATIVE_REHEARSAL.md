# Fresh native-caller Linux rehearsal

If the first approved attempt already stopped during Docker login setup, use [SETUP_TIMING_REPAIR.md](SETUP_TIMING_REPAIR.md) instead of preparing another fresh campaign. Its offline recovery inherits the original deadline and requires a new exact approval before any live call.

The owner clarified, as recorded on resumption November28: **no rehearsal started, no new driver or18-test suite was created, and no deadline/state exists**. The18 tests were existing cloud/integration tests. Earlier references to an unpublished driver and saved deadline were mistaken and are retained only in the append-only correction history.

The implementation now provides the published `isolation.run(command, workspace, protected=None, timeout=60, cpu_seconds=30, network=False, executable=None, env=None, stdin=None, cancel_check=None)` interface in `experiments.cloud_role_runner_v1.native`. It requires an explicit approved binding; unbound calls cannot dispatch. The native `research_search.orchestration.agent_backend.invoke` still constructs role inputs, reserves/reconciles usage, records raw events and stops at manual checkpoints. A scoped binding changes only its run/login/quota function references and registered rehearsal call reservations, restoring them afterwards. No sealed source file is edited. Native caller integration is covered by a mocked end-to-end test, in addition to actual Linux isolation fixtures.

## What this rehearsal does

Five separately approved turns: initialization specialist, learning specialist, coordinator selection, scientific critic, final coordinator. It reuses published native-trial evidence at94e68caa7a792a020d4990e79a86f2feecbeb43f. Specialists propose **future** diagnostics; coordinator selects one for discussion. One queued deterministic worker independently rechecks known archived phenotype flags and competence gates. Neither proposed future test is executed. Critic and coordinator must preserve that distinction. This is an operational evidence-review rehearsal, not a new scientific experiment or confirmation.

Fixed before live calls:

-100000 shared reported-token planning ceiling; five reservations19000/19000/21000/21000/20000, matching the earlier bounded integration specification. Native invocation uses the registered rehearsal pool rather than the72h campaign's percentage allocations. No automatic budget increase; over-reservation usage stops the rehearsal.
-21600-second wall ceiling;900 CPU seconds; zero optimizer updates, forwards, training or confirmation evaluations.
-Two proposals, one cached branch, one active dispatcher. Per-call approvals bind role/prompt/context/schema, runtime, definition, limits and clock policy.
-Preparation leaves `started` and deadline **null**. Only the first individually approved call starts the new six-hour clock. Subsequent calls share that start/deadline. No existing run is reset; no old117000-token hold is released.
-The native caller reserves60 CPU seconds for each model transport. Kernel CPU limits are divided among wrapper, CLI and relay when using this boundary. Rehearsal owner/login/quota work is separately reserved and reconciled; uncertain CPU remains held.

The original72h program, budgets, evaluator and completed results stay unchanged. Live authentication, provider receipts and enclosing-parent isolation remain unverified until the approved calls supply evidence. There is no hard provider-enforced in-turn token cap. The first role can stop on excess/missing usage; do not resize allowances after an unfavorable result.

## Commands for the existing successful Cloud environment

No installs, image builds or numerical reruns. From a fresh detached code worktree:

```bash
git fetch origin main
git worktree add --detach /tmp/srn-linux-role-code-v1 origin/main
cd /tmp/srn-linux-role-code-v1
export PYTHONPATH=.:src
python3 -m experiments.cloud_role_runner_v1 prepare \
  --out /tmp/srn-linux-role-runtime-v1 \
  --image "$(cat /tmp/srn-cached-adapter-tls-v1/image-id)"
python3 -m experiments.cloud_role_runner_v1 fixture \
  --runtime /tmp/srn-linux-role-runtime-v1/RUNTIME.json \
  --out /tmp/srn-linux-role-fixture-v1 --cpu-seconds 60
python3 -m experiments.cloud_role_runner_v1.rehearsal_cli prepare \
  --out /tmp/srn-live-rehearsal-v1 \
  --runtime /tmp/srn-linux-role-runtime-v1/RUNTIME.json \
  --evidence artifacts/cloud-native-trial-v1
python3 -m experiments.cloud_role_runner_v1.rehearsal_cli request \
  --out /tmp/srn-live-rehearsal-v1 \
  --runtime /tmp/srn-linux-role-runtime-v1/RUNTIME.json
```

`prepare` and `fixture` make no provider or model call and read no login credentials. If only the previously accepted /run/codex-docker/docker.sock exists, pass --socket /run/codex-docker/docker.sock to runtime prepare. Missing accepted image, binary, trust or runtime prerequisites fail without installing/falling back. Existing output paths are not overwritten. Inspect an existing path before choosing any different version; do not create another run to evade limits.

**Stop and show the generated first-role request, approval SHA,19000-token reservation and null start/deadline for owner approval.** The intended six-hour ceiling is now registered; its clock has not begun.

After explicit approval of that exact packet:

```bash
python3 -m experiments.cloud_role_runner_v1.rehearsal_cli call \
  --out /tmp/srn-live-rehearsal-v1 \
  --runtime /tmp/srn-linux-role-runtime-v1/RUNTIME.json \
  --approval APPROVED_SHA
```

This starts the clock and runs **one role only**, through native invoke and the Linux run adapter. Return its actual usage/process/isolation receipts and stop before the next role. Get the next packet by repeating `request`; every later `call` needs a separate approval. When phase is `compute_ready`, the predeclared table-only replay needs no additional agent call:

```bash
python3 -m experiments.cloud_role_runner_v1.rehearsal_cli compute --out /tmp/srn-live-rehearsal-v1
```

Status/terminal stop:

```bash
python3 -m experiments.cloud_role_runner_v1.rehearsal_cli status --out /tmp/srn-live-rehearsal-v1
python3 -m experiments.cloud_role_runner_v1.rehearsal_cli stop --out /tmp/srn-live-rehearsal-v1
```

A failed/unknown call is not retried. Keep request, raw private event logs, token/CPU holds and failure receipts. Final coordinator stops the run. Do not run the legacy full-campaign launch command, start training, change success criteria or claim that replayed results are newly discovered evidence.

## Outputs

Private rehearsal directory contains immutable definition/inputs hashes, approval requests, per-role replies/receipts, native workspaces/call ledger, restricted transport proofs and one cached evaluation result. `native.py` supplies the published boundary; `rehearsal.py` supplies only the explicit bounded workflow. Synthetic tests exercise all five phases via the actual native invoke caller with mocked transport; they are not live provider tests.
