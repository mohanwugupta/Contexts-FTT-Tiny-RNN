# Fresh 72-hour open run with a 50% weekly ceiling

The owner authorizes a new72-hour window and subsequently sets the ceiling to50% of total weekly used allowance, including usage already consumed. New work is conservatively admitted below48%; a model turn has no guaranteed provider-enforced percentage cap. The inherited cumulative checkpoint remains intact. Its new cumulative ceiling is inherited spent plus the remaining distance from the saved weekly reading to50%; the dispatch boundary keeps the same2-point margin. Actual quota readings account for intervening/external usage and weekly resets. This is an explicitly versioned policy, not a reset of usage or historical uncertainty.

Fresh preparation accepts `--duration-hours 72 --weekly-limit 50` in open mode. Old preparations and default48-hour behavior retain their saved limits. The run retains GPT-6.1 medium, four numerical workers, the300-round cap, existing CPU/storage guards, immutable source/checkpoint identities, restricted account/quota checks, and no aggregate token cap. No API-key/paid fallback is introduced. Already-admitted numerical work can finish within a bounded15-minute grace after admission closes. Roles and new evaluations are not admitted after the deadline; completed results are saved before reporting a batch budget boundary.

```bash
PYTHONPATH=.:src python -m experiments.cloud_development_search_v1 prepare \
  --workflow open --out /workspace/work/cloud72-open-run-v1 \
  --runtime /tmp/srn-cloud48-startup-runtime-v5-final/RUNTIME.json \
  --numerical-image sha256:d497f3e5689c500c07dd6c13dee73cd21ed4da604e09ecd99059843c09ab8cd6 \
  --dependencies /workspace/work/cloud48-python-deps \
  --budget-from /workspace/work/cloud48-open-pilot-two-loop-v1 \
  --duration-hours 72 --weekly-limit 50
```

Launch preparation archives the full inherited evidence and supplies a compact, source-identified handoff, including the posthoc pilot inspection. Three existing program sources are reused; prior job ledgers are not reconstructed. Their old checkpoints are not automatically registered as new-run parents. Pilot-only directives are archived in the new directory and superseded by full-run guidance; original owner messages remain intact in the historical run. The v2 narrative target permits small A/B spillover and retains switching/representation questions and desired C/NoContext transfer.

Existing image, dependencies, accepted runtime and private login are reused. No setup fixtures, image build or installation is needed. A detached controller writes its private log and5-second heartbeat; process liveness and actual first receipts must be checked before reporting successful startup. Cloud machine uptime is a dependency; this is not an external scheduler or a guarantee of surviving machine suspension. Interrupted/unknown calls are not automatically replayed.

Validation before launch:207passed,8fixture-dependent skips,14warnings in18.03seconds. Covers72-hour persistence, exact50/48 policy and preserved allowance, tampered policy rejection, completion grace and no post-deadline admission, plus existing workflow compatibility. No live model call is used for these tests.
