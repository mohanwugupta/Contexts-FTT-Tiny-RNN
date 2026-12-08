# Critic regression: reconstruction, candidate correction and decisive diagnostic

This investigation starts from a genuine successful round2, rather than a successful initial critic. The stopped scientific run is unchanged. No new model turn, numerical experiment, unknown-call waiver or study restart is authorized by this report.

## What changed at the regression boundary

The latest fully successful pre-regression run is `/workspace/work/analysis-closure-catalogue-pilot-1h-v1/catalogue`. Its round2 critic completed in23.55seconds; ten critic turns in that run reconciled normally. That round2 input was98143characters, versus88780in the failed fresh run. The memory/logging sections are nearly the same size; the failed source preview is smaller. Their common prompt header differs only in the authorized study duration.

The pinned CLI binary, container image, model/provider/reasoning arguments, proxy environment and native/timing/preflight modules match. The first failed critic still used runtimev9, before the relay/diagnostic changes. The old310second relay defect was real and repaired, but cannot account for the later instrumented long-tunnel failures.

The distinctive interface change is the deterministic analysis response schema: free question/report identities became bound report handles, including a sentinel handle inside a required `analysis_checks` array with `maxItems:0` when no analyst reports were pending.

| Retained exact schema | Unique call identities | Reconciled | UNKNOWN | Later-round reconciled/attempted |
| --- | ---: | ---: | ---: | ---: |
| Old free-identity schema |22|22|0|20/20|
| New handle/zero-array schema |7|2|5|0/4|

Copies are deduplicated by call ID + exact prompt hash + exact schema hash. These are sequential, correlated operational observations, not randomized independent trials or causal probabilities. Both new-schema successes were initial-round calls. A valid old round2 reply also validates against the failed schema; no logically impossible JSON language or missing pending analyst report was established. The schema is the strongest regression candidate, not a proven provider/compiler or reasoning defect.

Exact evidence: `BASELINE.md`, `CHRONOLOGY.md` and external `/workspace/work/critic-deep-forensics-v1/baseline/` JSON records. Provider-reported reasoning tokens in completed calls are retained; failed-call reasoning/token quantities remain unknown.

## Candidate correction implemented

A known empty review list no longer belongs in model output. When the offered analyst report list is explicitly empty, the wire schema omits `analysis_checks` / `analysis_dispositions`. After the normal wire validation and usage reconciliation, the host restores the known `[]` for canonical manager records. Raw model replies remain exact. Nonempty offered reports and legacy saved schemas retain their existing identities and validation.

Thirteen historical critic/PI responses project to the reduced wire schema and normalize back to identical canonical objects. This is a semantics-preserving deterministic simplification, not a manufactured scientific judgment. The critic/PI shared Python-output imperative is also rendered as candidate implementation review criteria; the original Task remains exact in retained context. That imperative existed in successful calls too, so it is not claimed as onset cause.

See `docs/critic_contract_simplification_v1/README.md` and its tests. These changes are future source only.

## Transport tests close a previous coverage gap

The pinned native CLI was run through verified TLS, the exact production CONNECT pump and a real synthetic upstream HTTP CONNECT handshake, under network-none containment. A150020byte prompt completed; an approximately824kB stream completed when final output/completion events were sent; the same stream without completion reproduced the silent wait. This does not expose historical encrypted content, but does not support a generic local pipe/TLS/CONNECT/backpressure failure for requests and streams of these sizes.

See `TRANSPORT_REVIEW.md`. The separate post-terminal CLI-process hang is real but noncausal for the historical trace: the failed critic has no terminal event. This investigation does not weaken success/accounting policy to hide that edge case.

## Same-client service boundary instrumentation

The installed CLI supports public OpenTelemetry events from its SAME `exec` path. The optional observer uses a bounded loopback-only collector to retain whitelisted API/event kinds, status/error-presence and timing/count metadata. It discards prompts, response/reasoning text, user/account/resource attributes, credentials, endpoint URLs and arbitrary error strings. No private authentication logs, heldout state or decrypted provider payloads are read. No external telemetry exporter is enabled.

This avoids changing the scientific role to another client protocol just to see progress. It adds no model/agent turn, leaves model/provider/reasoning/auth routing intact, and does not turn telemetry into usage, isolation or cleanup proof. Missing exports are unknown instrumentation coverage, not evidence that a model never started. Presence of reasoning/output events is useful positive evidence; their absence cannot exclude unexposed internal reasoning or service queueing.

The immutable observed runtime is prepared separately and is not deployed into a stopped study. The final path is `/workspace/lab-restart-assets/role-runtime-v12-exec-observation/final/RUNTIME.json`, SHA256 `119f397c6f9a84ae7861effaeec90feda637dd6b1a2b640f576cce047fb1d0c6`. Every embedded runtime Python source hash matches the integrated checkout. Three native observer cases and three integrated observer+TLS+relay cases passed. `VERIFICATION.json` records the exact artifacts.

## Exact remaining test and actual resource gate

The concrete diagnostic plan is `/workspace/work/critic-deep-forensics-v1/DIAGNOSTIC_PLAN.json`. It stages an isolated same-input/schema comparison with public service-event observation, unchanged client/provider/model, fresh identities, normal accounting and no numerical worker. It must never feed retrospective diagnostic replies into scientific strategy or pool them as scientific replications. A comparison pair is still small and temporally confounded; it does not justify a broad harness-benefit claim.

A fresh trusted account/quota-only request observed84percent,spent136,canonical reset1796888287. Its model-call count is zero, isolation/cleanup passed and CPU is measured in its separate control. The existing owner policy stops dispatch at83percent beneath the85percent total ceiling. The controller correctly rejected model dispatch eligibility. The latest failed critic remains UNKNOWN, not spend inferred from its32000token reservation. Original unknowns and CPU320hold remain unchanged.

Thus a real service/model comparison cannot proceed under the current stop rules merely because source/tests are ready. It needs quota headroom and the required explicit treatment of the latest unknown call, or an explicit owner revision; there is no silent cap/dispatch-stop increase, paid/API fallback, purchase, provisioning or unknown-call replay. The canonical reset is December10,2026 at02:38:07Eastern; refresh quota rather than assuming a reset creates admission.

The point of the next observed request is to distinguish:

1. API failure/routing/connection before usable response events.
2. Response accepted with no *observed* stream progress (internal cause still unknown).
3. Reasoning or output progress with no completion event.
4. Service completion event observed but no CLI terminal event: client propagation/finalization.
5. Valid CLI terminal response followed by process cleanup failure.

We have a stronger regression candidate, a safe candidate correction, full local transport tests and actual same-client boundary instrumentation. We have not yet reproduced the historical upstream root cause, and do not claim that a hypothetical missing-completion fixture proves it.

## Integrated validation

244 regression/unit checks passed, along with13 exact historical reply roundtrips. Six observed native cases distinguish output/completion, output without completion and reasoning-summary without output/completion; three of those also traverse verified TLS and the production double-CONNECT path, including150020byte input and an approximately824kB stream. Three additional transport-only cases passed. All use synthetic fixture providers in network-none containers; production built-in routing/generation remains untested by these fixtures. A pre-existing test monkeypatch incorrectly assumed all hash paths were Path objects; it failed unchanged on e539403 and was corrected without changing product integrity checks. The initial integrated fixture incorrectly counted an ancillary analytics POST as a second model request; model-POST-only counting matches the previously verified observer runner. Failing fixture evidence remains external and versioned. No real provider/model/numerical call or scientific ledger mutation occurred.
