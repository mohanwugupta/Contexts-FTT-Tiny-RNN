# Chronology appendix: schema shape and retained calls

Scanned all81 saved definition.json paths under /workspace/work. Nine scientific/preparation roots pin deterministic-analysis; all their critic rows were inspected mode=ro. Copied call identities are deduplicated by exact (call ID,prompt SHA256,schema SHA256); all appearances remain recorded. Independent fresh runs sharing an ID remain separate because prompt hashes differ. No scientific call was made or replayed.

| Exact schema shape | Unique calls | Reconciled | UNKNOWN | Round>=2 reconciled | Round>=2 UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: |
| old_identity_schema | 22 | 22 | 0 | 20 | 0 |
| new_handle_zero_schema | 7 | 2 | 5 | 0 | 4 |

There are **no true round>=2 successes under the new8c218 schema** in the retained corpus. The two new-schema successes are round1. Old6bed schema successes are twelve calls in catalogue-80 plus ten in analysis-closure; twenty are round>=2. These are descriptive process outcomes in sequential labs, not randomized independent replicates or causal success probabilities. New schema is confounded with deterministic-analysis instructions/source; copied histories do not increase the sample size.

## Known usage and measured wrapper latency

| Call | Prompt characters | Input tokens | Output tokens | Reported reasoning output tokens | PROCESS wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| round-0002-open_critic (old_identity_schema) | 98143 | 32299 | 681 | 50 | 23.545867 |
| relayfix85-round-0001-open_critic (new_handle_zero_schema) | 89958 | 30278 | 857 | 95 | 22.171423 |
| round-0001-open_critic (new_handle_zero_schema) | 64858 | 24171 | 530 | 139 | 21.274004 |

Latency here is saved PROCESS.json wrapper wall_seconds, not outer host setup or global campaign elapsed time. Reasoning_output_tokens are provider-reported subsets, not additional quantities to add again to output tokens. Failed calls have no reported usage and remain UNKNOWN. No comparison assumes their local CPU/bytes measure remote reasoning.

Exact per-call paths, hashes, process receipts and appearances are in UNIQUE_SCHEMA_CHRONOLOGY.json.
