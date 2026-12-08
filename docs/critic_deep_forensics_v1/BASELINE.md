# Last successful round2 vs repeated critic failure

The last pre-failure study that genuinely completed round2 was analysis-closure-catalogue-pilot-1h-v1/catalogue, admitted1796671346.702426. Its ten critics all reconciled; round2 completed in23.5459seconds and round10 in23.8451seconds. This is materially stronger than comparing a successful round1 against a failed round2.

The round2 prompt was98143characters, larger than the later clean failed round2 prompt88780. The successful round2 reported32299input+681output tokens, including50reasoning output tokens. Do not compare these known values with nonexistent failed-call usage.

The CLI ELF, image, launcher, proxy environment, model/reasoning/provider arguments, native adapter and timing/preflight code match across successful v9 and later v11. The runtime bootstrap and relay changed, but those cannot be necessary causes of onset: the first failed critic (restart85-round0001) still used runtimev9.

The deterministic-analysis source changed the critic schema from free question/report/comparison identities to a report_handle enum. With no pending reports the new schema has maxItems:0 and a dummy enum __no_pending_reports__. This exact new schema succeeded in later round1 calls, so blanket schema rejection is ruled out. It nevertheless remains a distinctive source/schema difference at failure onset.

Successful round2 versus clean failed round2 prompt contexts have nearly equal memory and pending-assessment sizes (memory18651 vs18677serializedcharacters). Failed input has SMALLER source previews22097 vs31595. The task prefix differs only in1hour versus0.5hour window. The first failed round1 had no pending reports or pending experiment assessments, so a post-experiment pending-assessment contradiction is not necessary for failure either.

The record therefore supports testing deterministic schema/prompt changes against the old contract, not attributing this to inherited state, raw size, changed CLI binary, changed model settings, v10relay repair or v11diagnostic code alone. It does not prove whether a changed constraint triggers model behavior, service decoding behavior or a separate intermittent client/service condition.

Artifacts: EXACT_COMPARISON.json has paths+hashes and measured receipts; schema files and header/runtime diffs retain the exact comparison. All scientific reads were mode=ro. No model call, mutation, restart, private log/auth read or scientific interpretation was performed.
