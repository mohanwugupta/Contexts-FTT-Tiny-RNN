# Saved diagnostic round-range repair v4

The300-round controller rollout left two diagnostic validators restricted to1–24. They rejected PI requests in25/26 before reading records; saved failure files correctly recorded `Invalid round number`. Both `execute_requests` and `compact_responses` now accept integer rounds1–300 and continue rejecting booleans, strings, nonintegers and out-of-range values. The saved-only candidate/request allowlist, filesystem protections, query/CPU/row limits, source hashes and exact immutable result artifacts remain enforced.

Regression tests retrieve paired evidence and save/verify exact content-addressed artifacts at25,26and300. Path/code injection and unfinished-job exclusions remain tested. Repeated same-round migrations now follow verified preserved reference chains, retaining the original model input paths rather than rebasing them to an intermediate copy. A cycle/depth guard and captured real phase-context comparison cover this correction.

Old failed request files remain historical evidence. A separately named repaired-query receipt records successful current retrieval; it does not retroactively replace the PI's unavailable evidence. The corrected version continues existing round26 work from completed receipts, without repeating model calls or numerical updates. Frozen numerical source identities remain unchanged.

All204development-search, role-runner and native-trial tests pass. RED/GREEN logs are adjacent. Usage policy remains percentage-only:95%weekly ceiling,93%dispatch, original cumulative allowance and original November30,3:30:07p.m. Eastern deadline. No aggregate model-token cap is reintroduced. Numerical scorer, linear activations and other existing resource/isolation constraints remain unchanged.
