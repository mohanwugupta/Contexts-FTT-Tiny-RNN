# First approved login attempt: receipt repair and remaining diagnosis

Update: the requested saved receipts now locate the timeout in Docker setup before role start. See [SETUP_TIMING_REPAIR.md](SETUP_TIMING_REPAIR.md) for the timer correction and offline, inherited-clock recovery preparation. The earlier uncertainty below is retained as diagnosis history; no further receipt collection is needed for this stage classification.

The owner reports the approved initialization-specialist attempt at `b268ca0` exited 3 before model dispatch. Login setup took 21.54 seconds; the ledger charged 2.84 CPU seconds. No reply or call ID exists, provider usage is null, and login resources were removed. The existing rehearsal is terminally stopped in phase `failed`. Its reported start/deadline are 11:05/17:05 Eastern; use the actual saved absolute timestamps, not an inferred calendar date.

## Confirmed defect and repair

`docker.launch` returns receipts that already contain `mode`. The native adapter constructed `dict(mode=mode, **receipt)`, which raises `TypeError` for every real receipt carrying that field. This masked the earlier login failure and prevented the transport receipt from being appended for CPU reconciliation. Earlier mocked native-caller tests omitted `mode`, although the direct Docker tests emitted it. This was an implementation/test-fixture defect.

The adapter now retains the sanitized original receipt once, checks its mode against the requested operation, and reports the original failure reason and receipt path. Both stdout/stderr remain excluded from the transport summary. Missing CPU data retain the owner's CPU reservation; unknown provider usage remains null. Full-loop mocks now include the actual mode field.

`RED28_LOGIN_RECEIPTS.log` reproduces the duplicate-mode failure. `GREEN29_LOGIN_RECEIPTS.log` passes all 30 tests, including realistic successful login, all three failed operation modes, mode mismatch, and a pre-dispatch failure that preserves the stopped ledger, original clock and uncertain CPU hold. No live calls or timeout increases were used to validate the change.

## Timeout is not yet diagnosed

The 20-second login transport allowance includes Docker lifecycle setup and the restricted CLI process. The 21.54-second observation alone cannot distinguish slow Docker setup, relay startup, restriction checks or CLI login behavior. The adapter's receipt error does not itself explain the timeout. Do not call the timeout fixed, raise its limit speculatively, reset the six-hour clock, release uncertain holds or claim verified zero provider usage.

In the **same existing Cloud session**, inspect these already saved files only:

```bash
python3 - <<'PY'
from pathlib import Path
root = Path('/tmp/srn-live-rehearsal-v1/attempts/specialist_initialization')
for name in ['login/RECEIPT.json', 'login/DOCKER_COMMANDS.json',
             'login/stage/output/PROCESS.json', 'login/stage/output/ISOLATION.json',
             'TRANSPORT.json']:
    p = root / name
    print(name)
    print(p.read_text() if p.is_file() else 'MISSING — preserve as missing')
PY
```

These are structural receipts, not auth files. Do not read or publish authentication, private prompts or unreviewed raw streams. Return the receipt text for diagnosis. No provider call, Docker launch or installation is needed for this inspection.

The new source changes the immutable code/runtime pins. It does **not** authorize running the old approval SHA against repaired code, editing the original definition or stopped ledger, or preparing another rehearsal to bypass the old deadline. A future recovery needs an explicit versioned migration/review and a new individually approved request after the timeout is understood. This document supplies no retry command.

The scientific evaluator, historical research evidence and sealed 72-hour campaign remain unchanged. A local ledger charge of 2.84 CPU seconds is not proof of complete transport CPU accounting; preserve the old charge and use the saved receipts to identify any uncertainty rather than overwriting it.
