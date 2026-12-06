# Scripted reference and checkpoint diagnostics v1

Owner requested the follow-up reference experiment and stronger evaluation checks. Implementation is a versioned addition to the existing lab toolkit; no second agent runtime, new controller or scientific study restart.

## Commands

```bash
/workspace/.contexts-ftt-tiny-rnn-venv/bin/python scripts/lab reference \
  --runtime-from /workspace/work/srn-scaffolding-ab-24h-v1/catalogue \
  --out /workspace/work/NEW-REFERENCE-DIRECTORY

/workspace/.contexts-ftt-tiny-rnn-venv/bin/python scripts/lab verify \
  --run /workspace/work/lab-verification-v1-reference/reference-run \
  open-3bdb87406e545743234e28d3b7d1b01b
```

`reference` is an explicit execution command: it performs real small neural training, not a saved-data-only operation. It requires a new output directory outside the input study, uses no LLM/auth/quota-preflight calls and never resumes a study. The reference owns a separate ledger with a180CPU-second/300wall-second maximum. It uses the existing pinned numerical image/dependencies and contained worker; it does not provision anything. Scientific study accounting and original unknown holds are unchanged. The reference CPU record must be included as setup lineage in any later cumulative-resource preparation; its optimizer count is program-reported, not independently metered.

The script reads the exact registered `srn_context_gradient_v1` program using SQLite mode=ro, verifies and copies pinned task/training/evaluation inputs, and preserves program source and hashes. It invokes that exact original `run` implementation with its default configuration, seed0 and all five fixed100-presentation conditions. This is not a mechanism sweep or independent lab replicate. It then calls the existing host evaluator and runs the separate trusted audit driver twice in fresh contained workers, reading the designated persisted checkpoint through the original `predict` interface. Candidate source and checkpoint deserialization never run on the host.

## Checks

- Full human schedule coverage in five conditions and unchanged pinned protocol.
- Exact complete parent artifact hashes before loading, after readout and host revalidation.
- Four-class finite normalized probabilities; repeat calls, reversed batches and singleton batches agree.
- Adding unused label/target fields does not alter predictions; candidate inputs are unchanged.
- Two fresh audit workers agree, and agree with the existing common evaluator.
- Explicit saved-SRN adapter: reconstructed checkpoint forward agrees with predict; model parameters/buffers remain unchanged during probes; changing only future tokens leaves earlier logits unchanged; repeated forward calls agree.

Floating-point equality uses a fixed1e-7 absolute tolerance; normalization uses the existing1e-5 probability convention. These tolerances test consistency, not behavioral success. A different architecture is explicitly unsupported until an adapter is supplied; it never gets an automatic causality pass. These finite probes do not prove arbitrary source code purity or rule out an intentionally deceptive program. The architecture audit covers the designated checkpoint, not every per-trial checkpoint or every training-time trace.

`lab verify` now includes `prediction_diagnostics`. It recognizes exact audit-driver source bound to the candidate source, pinned evaluation inputs and current parent artifact manifest before accepting saved evidence. Unrecognized provenance, failed workers, unsupported adapters and absent audits remain explicit. Missing diagnostics do not stop a study or turn missing results into scientific failures. No automatic audit dispatch was added to old studies.

## Verification performed

`REFERENCE_EVIDENCE.json` records machine-readable provenance and exact output hash. Actual contained reference at `/workspace/work/lab-verification-v1-reference/REFERENCE.json` passed all checks, with **12.953492235 metered CPU seconds**, zero LLM calls and no unresolved CPU reservations. The reference did perform neural training; the ledger's optimizer counter does not independently measure those updates. All five protocol conditions completed. Two fresh prediction-audit workers and the original evaluator agreed. Reopening the saved results with `lab verify` also passed the diagnostic projection.

Negative fixtures detect label dependence, call-state dependence, batching dependence, request/file mutation, invalid probabilities, future-token leakage, state mutation, changed checkpoint identity and forged audit provenance. RED.log preserves the initial failing test; GREEN logs record focused validation. REGRESSION.log records302 passing tests and14 dependency deprecation warnings in26.83seconds. These tests validate workflow/diagnostics, not the scientific hypothesis or agent decision-making quality.

The A/B pair remains owner-stopped; catalogue closed at administrative round9, framing never launched. Historical scientific source, checkpoints, budgets/deadlines and records were not overwritten. Before any restart, separately prepare the authorized study and include reference setup CPU in cumulative accounting.
