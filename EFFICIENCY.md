# Research efficiency, version 1

Decision before implementation: measure decision-relevant progress separately from resource consumption. Do not turn a descriptive measure into a reward, stopping rule, or preference for positive results. RED tests retained in /tmp/srn-efficiency-red.txt during development. Existing scientific records and running controllers remain pinned and unchanged.

## Exact definition

The primary reported measure is **reviewed distinct decision-relevant progress units per million reported run tokens**:

`1,000,000 × reviewed progress units / sum(input_tokens + output_tokens for every saved role reply)`

A progress unit is one distinct decision, identified by a stable `decision_key`, for which a named reviewer records one of:

- `decision_resolved`: evidence was used to select, reject or stop a scientific option;
- `uncertainty_narrowed`: evidence eliminated a stated alternative or narrowed a stated question enough to change the next decision;
- `experiment_justified`: evidence motivated a discriminating next experiment with an explicit alternative and interpretation criteria, as acknowledged by the PI.

Each entry must cite an actual saved PI reply and evidence using relative paths plus SHA256 hashes, and explain why the outcome qualifies. A single decision gets one unit even if it is narrowed and then resolved, or discussed in multiple rounds. Splitting a question into pages or new IDs does not create a new decision. Negative or inconclusive findings can qualify. Self-reported `supported`, successful execution, reading a table, or completing a protocol do not qualify automatically. Reviewer judgment remains fallible: artifact hashes establish identity, not validity. Reviews should be separate from the author of the analysis; before comparing arms use the same review rubric and reviewers unaware of arm where feasible.

`administrative` and `no_demonstrated_progress` are review outcomes with no progress unit. Missing review is **unknown**, not zero productivity. Review coverage is distinct questions reviewed / total owned questions; multiple decisions may arise from a question. Partial reviews measure reviewed yield only. A review file with no entries gives zero reviewed units with zero coverage, never proof of no scientific value.

Tokens are the reported input+output counts, cached input included and separately reported. They are an exposure/work denominator, **not monetary cost**. No cache discount, weekly-percent-to-dollar conversion, or CPU attribution is invented. All role costs are included in the primary rate so moving work between roles cannot improve it mechanically. The inverse, tokens per reviewed unit, is null when there are no units. The rate is null without reviews, without a positive token denominator, if a reply lacks usage, if ledger calls are not all reconciled, or if ledger and reply counts differ. At a live snapshot active work can therefore make the rate temporarily unavailable.

## Operational measures, kept separate

Reply/analysis-turn counts; reported tokens and cached inputs; question states; exact repeated retrieval counts. Concluded questions include unresolved conclusions. Repeated reads may be legitimate. Neither conclusion counts nor absence of automatic contradictions is scientific yield. CPU seconds, elapsed decision latency, and provider cost are not estimated by this version. Unknown values remain null rather than fabricated zeros.

Rates compare only like scopes, resource reporting, study phases and review coverage. This is not a statistically validated estimate of lab productivity; each A/B arm is still one exploratory lab. Reports include source hashes and question identities for review.

## Command

From this source checkout:

```sh
scripts/lab efficiency --run /path/to/existing/arm --out /path/to/external/report
scripts/lab efficiency --run /path/to/existing/arm --adjudications /path/to/review.json --out /path/to/new/external/report
```

Only reads saved replies, hash-verified question records and scientific SQLite using mode=ro. Exports use the existing output-directory and immutable export checks. No models, numerical jobs, controller modifications or ledger writes. Run separately per arm; do not sum inherited resources across arm ledgers.

Review file shape (replace placeholders with actual scientific references):

```json
{
  "version": "analysis-efficiency-v1",
  "run": "/absolute/existing/run",
  "entries": [{
    "question_id": "existing-analysis-id",
    "decision_key": "stable-scientific-decision-id",
    "outcome": "decision_resolved",
    "reviewer": "reviewer identity",
    "rationale": "Explain the evidence-to-decision link, including adverse results.",
    "evidence": [{"path": "research_records/...", "sha256": "actual hash"}],
    "decision_reply": {"path": "replies/round-0001-open_pi.json", "sha256": "actual hash"}
  }]
}
```

Do not automatically adjudicate legacy prose: causal decision attribution and semantic duplicate detection require review. The tool validates exact duplicate keys, references and hashes, but cannot prove two differently named decisions are distinct.

## Decision loop workflow fields

`decision_loop_workflow` reports whether decision-loop-v1 is actually deployed. Undeployed historical runs have null handoff counts; no retrospective compliance failure is invented. Deployed runs report pending report handoffs, recorded hash-matched critic/PI dispositions, distinct and repeated PI decision keys, and pending stagnation handoffs. These self-reported/process counts never populate reviewed progress units. Use the existing external adjudication file and actual saved PI reply/evidence hashes for the primary rate. See DECISION_LOOP.md for the schema and reporting limits.

## Exact identity requirement (question-fidelity-v1 source)

A valid denominator now requires each reconciled call ID to map to exactly one saved usage-bearing reply, with matching reported input/output/cached usage and ledger aggregate. New replies store call_id; legacy replies require an unambiguous retained request label and exact receipt link. Equal counts with a duplicate plus an omission are incomplete. Missing identity columns in legacy databases produce an unavailable rate rather than a count-only fallback. `call_identity_coverage` records missing/duplicate/extra IDs and mapping/usage problems; the primary scientific-yield numerator remains externally reviewed, never a self-reported disposition count.
