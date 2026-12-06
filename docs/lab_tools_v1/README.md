# Experimental toolkit v1

This is a small, scriptable experimental interface beneath Codex. It adds no LLM controller, provider loop, supervisor, database, or scheduler. Existing prepared-run execution, isolation, quota checks and accounting remain authoritative. Current studies are not migrated or restarted.

Use the existing environment interpreter from this checkout:

```bash
/workspace/.contexts-ftt-tiny-rnn-venv/bin/python scripts/lab --help
```

Every command returns a `lab-command-v1` JSON envelope, with explicit success or error. Saved-data commands open campaign.sqlite with mode=ro; complete derived exports must go outside scientific run roots.

| Command | Contract |
| --- | --- |
| `status --run ROOT [--job ID]` | Existing status projection or saved job identity/state |
| `logs --run ROOT ID [--offset N --length N]` | Hash-verified published experiment stdout/stderr, exact paths and continuation offsets |
| `results --run ROOT ID [--out OUT]` | Saved provenance and optional complete observation/verification JSON exports |
| `verify --run ROOT ID` | Independently recompute CE and boundaries from saved probabilities; separate validity, behavior and interpretation |
| `compare --run ROOT LEFT RIGHT --keys seed,condition,initial_parameter_sha256,reset_policy [--right-run ROOT] [--out OUT]` | Explicit matched descriptive differences; retain ambiguous, missing and unmatched rows |
| `report --run ROOT [--job ID] --out OUT` | Deterministic report, complete JSON exports, learning and absolute-boundary figure |
| `run --run ROOT experiment.json [--dry-run]` | Validate stable job identity; execute only in an explicitly authorized, running prepared study |
| `rehearse --out NEWDIR [--runtime-from ROOT]` | Synthetic analytical fixture; optional existing contained worker, no LLM or neural training |

Logs are published saved artifacts, not live log streaming. Report curves are individual saved trials; their number is not independent lab replication. All signed learning and boundary measurements remain in exports. The primary transition metric takes absolute values before averaging. CE is not measured reaction time. Missing/failed results are never filled with zero. `verify` checks arithmetic and protocol coverage, not full behavioral success, source-code causality, or separate representations.

## Execution contract

`experiment.schema.json` describes the command. A program is a saved ID or a versioned object with id, hypothesis, alternative and source. Existing run/predict interfaces and source validation apply. The optional prospective record holds question, alternatives, predictions, intended comparison/decision and missing evidence before dispatch. No new success threshold is imposed.

`run --dry-run` validates without dispatch or ledger writes. Real dispatch requires the existing run's `TOOLKIT_AUTHORIZATION.json`, explicit owner instruction and definition hash, running state, unchanged source/runtime manifests, dispatcher lock, original deadline, live quota admission and existing usage-hold policy. It never prepares a study, starts a controller, restores time or purchases capacity. A completed identical ID is reused; attempted failed/running IDs cannot be replayed. New replicates require explicit request identity. The current stopped cohort has no toolkit execution authorization.

This version reuses the current CPU numerical backend. It does not implement GPU provisioning or claim to have tested GPU execution. A later GPU adapter should retain the same job/artifact/accounting contracts.

## Validation and evidence

- RED missing-package failure and GREEN relevant regression suite: 295 passed (14 dependency warnings), in RED.log/GREEN.log.
- Additional source-validation RED and final toolkit suite: 6 passed, in RED-source-validation.log/GREEN-final.log. Invalid program interfaces fail before quota preflight.
- Offline analytical workflow rehearsal passed at `/workspace/work/lab-toolkit-v1-offline-rehearsal-v2/REHEARSAL.json`. Initial failing fixture accounting is preserved in the preceding rehearsal directory.
- Actual contained-worker rehearsal passed at `/workspace/work/lab-toolkit-v1-contained-rehearsal/REHEARSAL.json`: two synthetic probability fixtures, 5 matched condition rows, stable completed-job reuse, known absolute .002 and signed -.002 boundaries. Metered contained CPU 5.133639126 seconds, host analysis CPU 2.005486290 seconds; zero LLM calls, neural training or optimizer updates. This verifies infrastructure, not agent reasoning quality or scientific replication.
- Saved catalogue data generated `/workspace/work/srn-scaffolding-ab-24h-v1-toolkit-report-v1/REPORT.md` and behavior.png. Explicit paired comparison of jobs open-84dded585ef4b719760427c6e46b9e6c and open-c9a6f724fed5163276ecbdb6348ae50d retained 10 matched rows, no unmatched/ambiguous rows. Matching labels do not independently prove effective configurations.

## Owner stop

Pair `/workspace/work/srn-scaffolding-ab-24h-v1` was cooperatively drained at administrative round9, admission_closed. Ten numerical jobs completed (3 pilot, 2 full, 5 evaluate). Framing never launched. Controller, companion and retired supervisor exited; monitoring automations paused. Final successful backup `bad8246f733f22c2d374a1f2814564e89acb1788` on srn-scaffolding-ab-24h-archive-v1. See pair owner-stop-v1/VERIFICATION.json and OWNER_STOPPED.json. Original failed receipts, unknown usage, START/deadlines and scientific records remain preserved. No restart was performed.

## Follow-up verification

See [scripted reference and checkpoint diagnostics](../lab_verification_v1/README.md) for `lab reference` and the saved independent checks now included by `lab verify`. Unlike the analytical rehearsal, the bounded reference performs real neural training in a separate infrastructure fixture.
