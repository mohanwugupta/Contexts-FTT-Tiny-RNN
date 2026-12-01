# Small-spillover amendment and saved-pilot inspection

The owner permits small beneficial spillover between A and B, while learning should remain meaningfully context-specific. [Target v2](TARGET.md) records this language, retains the switching/representation objectives, and preserves desired accumulated transfer to C/NoContext. There is no numerical spillover threshold yet. Fresh preparations record v2; explicit v1 policies retain their original text. The completed pilot, its source, budgets, deadlines, ledgers and results were not modified or restarted.

## Current storage snapshot

The shared workspace/tmp filesystem has **15.68 GiB available**, on a 62.95 GiB filesystem. Filesystem inode usage is only about 10%; file count is not the current bottleneck. Historical work occupies roughly 41 GiB. The completed pilot occupies approximately 326 MiB on disk; unique file content is 321.7 MiB, including the single shared 305.4 MiB CLI binary. Saved numerical attempt content is only 2.68 MiB. The previous duplication repair preserved all original binary paths and byte hashes.

Future open studies have a 10 GiB retained-content admission limit, a 5 GiB free-space floor, and a 64 MiB output limit per numerical job. CLI staging headroom (three temporary binary copies, plus ordinary transfer headroom) is reserved before a live role. Thus all reported free disk is not available to consume safely. `/tmp` and `/workspace` share this capacity. No historical files were deleted for this inspection.

## What the two loops did sensibly

- The PI chose a controlled protection-off/on comparison with the same seed, architecture and schedule. Inspection of saved arrays confirms exactly equal initial parameters, identical final RNG states, and matching permutation/cursor state.
- The tests were inexpensive. The PI chose saved evidence review after nearly identical outcomes, rather than declaring success or automatically escalating compute.
- Critics distinguished source/integration errors from scientific outcomes and explicitly marked missing evidence and unmeasured target components.
- Saved artifacts are internally consistent. All numerical artifact hashes match; independent float64 NumPy replay of fourteen saved states agrees with reported training CE within 2.2e-7 and final host CE within 5e-10. No generated code was imported; there were no new training updates or model/API calls.

## Scientific weaknesses that remain

1. **Context specificity needs direct assessment.** Across all six blocks in both arms, the inactive context improved about 64–70% as much as the active context. Some spillover is now acceptable, but its acceptable magnitude has not been defined. These results should be reported as broad shared learning rather than automatically classified as success or failure under the amended target. The A/B examples and labels are identical apart from context cues, which does not by itself create a demand for selective learning.
2. **The pilot learned only modestly.** Final aggregate CE was 1.36947/1.36951; the empirical label-frequency-only CE is 1.37008. This is a posthoc development reference, not untouched confirmation. Two input groups have conflicting labels, but unrestricted empirical accuracy could still reach 92.86%; those ambiguities alone do not explain the observed 33.93% accuracy.
3. **Centroid separation predates learning.** It starts around 2.2463 and ends around 2.2445. Source review shows random context-specific input/transition parameters and identity hidden activations. Most raw representation distance disappears after length-specific centering. These are useful auxiliary observations, not proof of differentiated learned representations or the shared-representation alternative. Same-sample alignment remains vulnerable to interpolation.
4. **The key behavioral assay is absent.** The predictor resets per example and no explicit A→B switching protocol was evaluated. The saved final scores therefore do not establish a transient switching cost. Checkpoint continuation parity and statistical replication are also unverified.
5. **The second-loop reviewer lacked full diagnostics.** It received a truncated summary through history_round; requesting job_ids did not fetch underlying reports. The published future prompt clarification explains the actual parent/artifact route, but the pilot was not rerun to claim that gap was filled automatically. Human inspection now checked all six blocks.

Independent posthoc replay also shows modest initial-to-final improvement in C and NoContext: control CE gains approximately 0.01930 and 0.01981 respectively, with similar protected-arm gains. This supports the narrow observation that both untrained cue conditions improved in this small development run. It is not an untouched transfer test or a complete target assessment.

The workflow choices were reasonable for a short pilot. The next scientific run should expose complete saved diagnostics to the reviewer and prospectively define switching and context-specificity assessments. Source-derived centroid differences or aggregate accuracy should not substitute for those questions.

See [numeric inspection evidence](TWO_LOOP_INSPECTION.json). Read-only analysis code remains at `/workspace/work/cloud48-open-pilot-audit-v1/inspect_saved.py`. Both ledgers and injected authentication hashes were unchanged. Validation of the target amendment and compatibility:204 tests passed,8 fixture-dependent skips,14 warnings in 17.76 seconds; [GREEN log](GREEN.log). No new campaign, role call, installation, numerical training, budget or deadline change was made.
