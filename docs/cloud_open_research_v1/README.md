# Open experiment development and bounded pilots, v1

This prospective workflow replaces the single-field parameter menu with **agent-authored Python experiment programs**. Agents can implement pretraining objectives, curricula, schedules, widths, learning rules, combinations, mathematical checks and representation diagnostics. Pilot, larger-run and checkpoint-extension actions are executable. The owner target is retained; neither the 1,920-episode P2 schedule nor the 330-step schedule is imposed on this mode.

The existing registered/narrow workflows and their scientific source remain available and unchanged. Existing prepared definitions run their recorded workflow. The active campaign was not migrated or edited. No full campaign, role/model request, login or live quota request was launched for this implementation; tests used mocked role calls and small standalone numerical programs.

## What agents can do

An initial four-specialist pool supplies programs with a hypothesis, alternative and Python source. The PI then directs development:

* **pilot:** run a small test with explicit CPU/wall budgets and arbitrary experiment settings;
* **full:** run a larger development experiment, without falsely treating it as confirmation;
* **extend:** provide an exact completed parent's read-only artifacts to a new stage, with a new reservation and job identity;
* **analyze:** review saved program code, bounded artifacts or an earlier round without new neural execution;
* **develop:** ask a code-author for a new program/revision in response to evidence;
* **defer:** preserve an uninformative branch and move elsewhere.

The initial pool is not regenerated every cycle. For a revision with a new target program id, `request_json.source_program` identifies the existing program whose actual source must be supplied. An unavailable explicit source becomes plan feedback rather than an invented original. New code is requested only when useful, avoiding four coding calls for every unchanged checkpoint extension. Up to four independent execution/evaluation jobs can be active globally. Every program revision, experiment request and source hash is saved. Completed identical work is reused; distinct replications need explicit seeds/trial identifiers in the request; failed or unknown attempts are not automatically replayed. Source revision, changed experimental settings or an explicitly different stage is a new recorded experiment, not a silent rewrite of old evidence.

Critics and the PI receive measured outcomes, bounded previews of untrusted program claims/logs, artifact identities, and a compact history. Large older outputs stay saved and can be requested by round or artifact name. For saved artifact analysis, set the plan's parent to a completed job and `request_json.artifact` to a bounded text report such as `report.json`; use separate plans for paired arms. `history_round` returns only a round summary. An arbitrary `job_ids` or `requested_evidence` field does not fetch files. Fixed input packets and saved per-role responses support continuation without repeating completed model phases. Known program failures become feedback after all workers drain; uncertain usage/containment blocks new model calls and execution until explicit adjudication.

## Program interface

```python
def run(request, output_dir):
    # Implement your own pretraining, curriculum, learning rule or cheap test.
    # request['provided_training_data']: pinned A/B examples (optional to use)
    # request['mode']: pilot / full / extend
    # request['budget']: original and remaining CPU/wall estimates
    # request['parent_checkpoint']: read-only /checkpoint directory; empty for new jobs
    # Check your checkpoint FILE exists before attempting to load it.
    # Save checkpoint/optimizer/RNG/data-cursor files when continuation matters.
    return {"checkpoint": "model.pt", "observations": "..."}

def predict(request, checkpoint_dir):
    # Load your artifacts inside the sandbox. No evaluation labels are supplied.
    # Each input has prefix, position, context and a three-element cue vector.
    return {"probabilities": [[0.25, 0.25, 0.25, 0.25]
                              for item in request["inputs"]]}
```

Installed CPU PyTorch/numpy and standard Python are available. Baseline modules are importable from `/baseline` and `/baseline/src`. There is no configuration-field count or fixed training-length validator. The two functions are the execution interface, not a restriction on the mechanism inside them. Code is supplied as one bounded source file (100,000 UTF-8 bytes); libraries can be reused. `run` can return auxiliary metrics and save plots/data for analysis. Those self-reports are marked untrusted claims rather than substituted for host scores.

A pilot should return normally with its checkpoint before its budget expires. A killed job is failed and cannot serve as an automatically resumable parent. The program owns semantic checkpoint correctness: save optimizer state, RNG and data cursor as appropriate. The host verifies artifact identity, not mathematical equivalence of arbitrary checkpoint code. Published host artifacts are fsynced; per-update durability inside arbitrary code is not certified. A host/capture failure can leave incomplete temporary output, which remains unknown and is never silently resumed. Independent parity checks remain necessary before claiming exact continuation.

The PI supplies arbitrary settings as a JSON object encoded in `request_json`. The host parses/validates that string before execution and passes its keys directly in `run`'s request (there is no nested `request_json`); this keeps model structured-output schemas strict while allowing open experimental parameters. Possible outcomes and what they would change are required in each plan. Current per-stage envelopes allow 1–600 CPU seconds and 2–900 wall seconds, with wall ≥ CPU; extensions can accumulate work within the global budget. Very short CPU caps can expire during library import, so account for measured startup cost.

## Evaluation and scientific interpretation

The host creates and pins a common **development** evaluation from the existing task paths. Inputs are matched symbol prefixes with A/B/C/NoContext cues; labels remain outside the experiment container. A/B training examples are supplied to the planners. Host code checks probability shape, finiteness and normalization and computes CE/accuracy by context. A program's claimed accuracy—even an invented 999—is not used as a score. Evaluation uses another independently budgeted container with read-only checkpoint artifacts.

This is a new generic program-evaluation interface, not a claim that arbitrary generated models have passed the historical native scorer or are scientifically equivalent to it. The old native evaluator and its archived results are untouched. The common data are development probes: some inputs/labels are shared through A/B training while C/NoContext are new cue conditions. They are not an untouched confirmation cohort.

The [accepted narrative target](../cloud_success_contract_v3/TARGET.md) remains in prompts. Linear activations are required by scientific instructions; arbitrary Python is not a formal proof that a model is linear, that it avoided hidden fitting during prediction, or that returned latent arrays are genuine internal representations. These require source/mechanism review and appropriate independent assays. Full target status is explicitly **unassessed** pending prospective switching, preservation, transfer and representation definitions. No automatic promotion or confirmation gate is supplied by this change. Agents can propose new diagnostics freely but cannot rewrite the host evaluation labels/scorer or retroactively declare success from a custom statistic.

## Accounting and containment

Generated programs do not run in the host interpreter and cannot access the campaign ledger or account credentials. Each job has:

* a pinned existing image, read-only bootstrap/program/input/baseline/dependency mounts, and a read-only parent checkpoint;
* no network, no capabilities, nonroot execution, separate process/container boundaries, and an additional child seccomp filter denying fork/clone, signals to other processes, exec, sockets, ptrace and cross-process memory operations;
* an enforced child CPU limit and parent-supervised wall limit, 3 GiB child address-space limit, and bounded file descriptors/files;
* 64 MiB temporary output with an inode cap, another bounded temporary directory, and strictly validated regular-file artifact transfer;
* global CPU reservations, four-slot admission, a 10 GiB retained-storage ceiling and a 5 GiB free-space floor with per-active-job transfer headroom.

The trusted PID1 supervisor never executes generated code. It executes a separate child interpreter with sanitized environment, protects its own process environment/memory, uses `wait4` for CPU usage even on abrupt exit, and signs its receipt using a per-job key unavailable to the child. Child logs are separate from the receipt channel. Output is framed and transferred before container exit so temporary checkpoints survive. Host validation rejects traversal, symlinks, hard links, special files and oversized artifacts. Keys/raw Docker environments are not published. Cleanup occurs on every transport exit; unresolved cleanup or unknown usage prevents further dispatch.

**Exact optimizer-update counts are unverified in open code.** A program can implement multiple updates inside any Python call, so the old exact-update meter cannot honestly certify these methods. CPU/wall/storage budgets are independently enforced; reported logical step counts are auxiliary. The existing 3-million-step legacy limit is not claimed as enforced for arbitrary programs. The legacy numerical path retains its original before-attempt update ledger. This accounting distinction is recorded in definitions and receipts rather than silently treating a function call as one optimizer update.

Completed role transports share verified identical CLI binaries through a run-local content-addressed hardlink cache; every original path and byte hash is retained. Live or unresolved transports are excluded. Compaction CPU has its own reconciled reservation. Storage admission counts unique retained file inodes and reserves temporary headroom for three CLI copies before the next live role; this prevents repeated account/quota snapshots from consuming the study's storage cap.

Host kernel CPU, not generated self-report, is reconciled. Interrupted or unknown host capture remains held rather than guessed as zero. No optimizer-step replay is inferred from a child's return value. Containers are removed and completed artifacts are retained with content hashes.

## Future preparation and launch

The Cloud CLI defaults **fresh preparations** to this open mode. The underlying registered `controller.prepare` API remains available for existing callers; use `cloud_open_research_v1.manager.prepare` for the open Python API. Existing definitions are routed by their recorded protocol on `run`.

```bash
PYTHONPATH=.:src python -m experiments.cloud_development_search_v1 prepare \
  --workflow open --out /path/to/fresh-study \
  --runtime /path/to/accepted/RUNTIME.json \
  --numerical-image sha256:EXISTING_LOCAL_IMAGE_ID \
  --dependencies /path/to/existing/dependencies \
  --budget-from /path/to/approved-prior-study
```

`--budget-from` is required: it copies the approved percentage policy and saved cumulative quota checkpoint through a read-only inspection, retains references to historical unknown holds, and **does not reset the allowance or rewrite the original ledger**. Compact completed scientific summaries and persistent owner guidance are carried forward with source identities; these historical development scores are not evidence of the new target. Numerical jobs from that study are not fabricated/imported into the new program ledger. Legacy neural checkpoint import is not automatic; checkpoint extension/reuse in this interface uses completed open-program artifacts. Historical unknown call holds remain in the original evidence; new-study costs have separate provenance. The existing percentage policy validator still rejects unapproved settings. Preparation uses the accepted runtime/image/dependencies without installation/build/login. A future explicit `run --out ... --auth-file ...` starts the real study; no such invocation was made here.

Every normal role call uses the existing restricted account/quota checks and actual usage/cleanup assessment. Global deadline and owner-stop checks remain authoritative. Open status includes `OPEN_PROGRESS.json`, `HEARTBEAT.json` and phase state. Open execution uses `open_jobs` and signed CPU receipts; the historical native job/optimizer audit tables are not open-program progress counters. Owner messages reach the open PI and specialized roles; explicit PI answer receipts remain distinct from inclusion. An interrupted/unknown job is not automatically reclaimed or restarted. Saved completed role phases and completed jobs can be reused; unknown usage/cleanup needs explicit operator inspection and adjudication.

## Validation

Unit/regression tests cover schema/plan bounds, source identity, four-slot/CPU limits, unknown and failed-job guards, preserved quota checkpoints, strict model JSON schema, versioned checkpoint hashes, artifact traversal/link rejection, receipt signature/nonce checks, cleanup failure, storage admission, working-memory size, owner-message routing, prompt replacement, four-pilot planning and saved role reuse. Existing narrow workflows are included.

Real container fixtures exercise custom PyTorch pretraining, a cheap pilot, exact artifact reuse, checkpoint extension, a larger run, host-scored evaluation, four concurrent pilots, prohibited operations, abrupt exit with signed CPU receipt, unsafe artifact rejection and wall timeout. No role/model API calls or full research campaign were launched. The initial fixture exposed loss of temporary outputs after exit; the preserved failed result drove the framed pre-exit artifact-transfer repair. Fixture sources and private logs remain in the workspace; sanitized results/lifecycles are attached. The fixtures validate execution mechanics, not the owner's scientific hypothesis or 48-hour unattended reliability.

See [regression results](VALIDATION_FINAL.log), [fixture results](receipts/FIXTURE_RESULT.json), [sanitized lifecycles](receipts/LIFECYCLES.json), and [implementation decisions](SCRATCHPAD.md).


The [first two-loop live pilot](pilot_v1/README.md) completed with actual usage, cleanup and retained artifacts. Its findings include source handoff, evidence retrieval and CLI snapshot-storage corrections; the full scientific target remains unassessed.


A fresh [72-hour run with the owner-approved 50% weekly ceiling](full72_v1/README.md) is supported by explicit preparation flags; existing preparations keep their recorded window and policy.


The [efficiency and Mixed-condition update](efficiency_mixed_v1/README.md) adds content-identified review reuse, prediction-artifact readiness and versioned five-context evaluation, plus the owner-approved 1,000-round ceiling. Older evaluation reports remain four-context records.

The [research logging and preservation audit](../cloud_research_records_v1/README.md) adds sealed pre-execution notes, separate host observations and agent assessments, experiment-ID retrieval/export, and lossless sharing of identical completed artifacts. Search methods, evaluator, roles and behavioral targets remain unchanged.

The [empirical-flow update](../cloud_empirical_flow_v1/README.md) adds coherent source/helper bundles with real artifact provenance, retained next-step context, soft analysis-loop advisories, and complete small assay implementations through the existing patch interface. It does not force training or change the scientific evaluator or resource limits.

## Cumulative evidence cycle

Fresh preparations include a [source-linked evidence board and staged experiment guidance](evidence_cycle_v1/README.md), using existing sealed logs and artifacts. This includes automatic saved-result arithmetic, explicit competing predictions and local repair tracking without new scientific acceptance gates. The [known-result recovery benchmark design](evidence_cycle_v1/KNOWN_RESULT_RECOVERY.md) is separate from the current linear-activation target. A separately authorized [calibration pilot](known_result_pilot_v1/REPORT.md) has now completed; no linear-search campaign was started.
