# Cumulative scientific decisions and behavioral pattern reports

This version extends the existing evidence board and question/evidence memory. It adds no agent, scheduler, authoritative ledger, automatic winner or dispatch gate. The A/B study remains stopped. Source: branch srn-scientific-decisions-v1, based on5b2017c.

## What changed

- A hypothesis-by-experiment matrix retains predictions, all earlier numerical disagreements, execution failures, missing comparisons and sealed agent assessments. Distinct program revisions remain distinct unless the scientist explicitly supplies hypothesis IDs and revision links. A changed description under the same ID produces a warning. No hypothesis is retired automatically.
- Optional numerical forecasts can be checked against hash-bound host protocol audits. Expected intervals, selectors, current-minus-reference contrasts and explicit aggregation keep predictions precise. Ambiguous matches stay ambiguous. Legacy prose remains prose; missing fields do not block dispatch.
- Design advice compares the declared ranges of different explanations on the same metric and selection. Overlapping ranges warn of poor discrimination. No model simulation is implied, no power claim is made and no significance threshold is imposed.
- Candidate revision reports preserve paired metric improvements/regressions and earlier contradictions, rather than automatically promoting one score's winner.
- Existing live memory includes a compact hypothesis/contradiction preview; the complete table remains in the existing immutable evidence-board snapshot. Omitted previews are labeled. No second independently maintained ledger was added.
- Future arm preparation pins the toolkit helper source and the host audit code in the existing run manifest. Existing frozen studies and source pins are unchanged.

The existing critic and PI still make scientific judgments. An outcome inside a declared interval is numerical agreement, not proof of the mechanism. A failed numerical job does not falsify a hypothesis. Retrospective or cross-experiment backfilled forecasts are explicitly labeled and never counted as prospective success.

## Commands

Use the existing environment Python and `scripts/lab` from this checkout:

```bash
python scripts/lab design proposed-forecasts.json
python scripts/lab decisions --run EXISTING_ARM --out NEW_EXPORT
python scripts/lab revision --run EXISTING_ARM BEFORE_JOB AFTER_JOB \
  --keys seed,condition,initial_parameter_sha256,reset_policy --out NEW_REVISION
python scripts/lab pattern-report --run EXISTING_ARM --job JOB --out NEW_REPORT
python scripts/lab benchmark-replay --run EXISTING_BENCHMARK/target-only --out NEW_REPLAY
```

All five commands use saved data or declared designs only: no LLM calls, numerical dispatch, training or ledger writes. Exports must be outside the scientific run root. `human-report` is an alias of `pattern-report`; human numerical data are optional.

### Prospective declarations

For the existing role loop, put `hypotheses` and `forecasts` in `request_json.research_design`, with the existing stage/question/alternatives/decision fields. For direct toolkit experiments, put these optional fields in `prospective`. Both use existing sealed records before dispatch. The command schema and role guidance describe this; no new required planning turn is introduced.

```json
{
  "hypotheses": [{"id":"account-v1","description":"A proposed computational explanation","revises":[]}],
  "forecasts": [{"hypothesis_id":"account-v1","metric":"mean_inactive_gain","unit":"CE","selector":{"condition":"alternating_A","seed":0},"expected":[0.0,0.1]}]
}
```

The numbers above illustrate syntax, not a scientific prediction, recommended setting or success threshold. Checked metrics currently cover mean/early/late absolute boundaries, signed boundaries, and active/inactive gains. Other predictions remain free-form scientific records. Selectors support explicit trial/condition/seed/initialization/reset/configuration identities. Old cached audits without configuration metadata leave that identity unknown; new audits preserve program-reported configuration metadata. `aggregate:"mean"` is required when intentionally combining multiple selected trial values; row count never establishes independent replication. An optional `reference_job` requests a signed current-minus-reference contrast. A forecast referring to another already-run job is backfilled evidence, not prospective validation.

## Mirroring human behavior

The goal is to mirror the human behavioral relationships and time courses, not to fit model CE numerically to human RT. `pattern-report` displays model learning and absolute-boundary trajectories, and exports per-trial learning improvement, active-minus-inactive learning, signed inactive transfer and signed/absolute boundaries. Both orders and matched single-context controls remain visible for scientist interpretation. It does not generate an overall human-fit score or assert that all required human patterns were recovered.

Without human numeric data, it draws model panels only. Optional human observations may be supplied with `--human FILE.json`; their units stay separate. The schema is `human-comparison-v1`, with data_kind participant/published_aggregate/digitized_aggregate, source_url, measurement_description and rows containing metric, unit, condition, block, value and optional n/uncertainty. Participant rows require participant_id. Source URL, file hash and data kind are exported. Digitized points are not represented as raw participant data. CE is not transformed into milliseconds.

Independent-unit bootstrap intervals use2000 fixed-seed draws over declared participants or distinct initialization hashes within each job/configuration/condition, not transitions or duplicate rows. Model intervals depend on the declared seed/initialization design and do not create independent labs. Published aggregate uncertainty is retained, not reconstructed as participant-level confidence intervals. Multiple unidentified-unit rows are marked ambiguous rather than silently pooled. These are descriptive reports, not causal representation tests.

## Benchmark validation

`benchmark-replay` adapts the older answer-withheld configuration-recovery pilot without launching it again. Only jobs nominated by sealed development proposals are read, using mode=ro; withheld job requests, evaluator manifests, vaults and results are excluded. All development reports used have verified artifact hashes. The public proposal records and measurements feed the same new decision-table functions.

Actual replay found **8 proposal entries referring to4unique development jobs**, not8independent experiments. Historical prose predictions stay text-only. This checks saved-data integration and provenance; it does not newly measure autonomous discovery performance. A fresh agent discovery benchmark remains a separate budgeted execution, and none was launched here.

## Evidence and limits

- RED.log retains the initial missing-implementation failure; GREEN logs record focused checks. REGRESSION-complete.log records311 passing relevant regression checks (14 dependency warnings); GREEN-complete.log records53 passing focused checks after the final malformed-input/ambiguous-unit fixes.
- `/workspace/work/scientific-decisions-v1-catalogue-final/REPORT.md`:3registered program explanations ×10saved jobs =30matrix cells. Old forecasts are prose, so zero automatically detected numerical disagreements means **no checkable numerical forecast**, not that all explanations were supported.
- `/workspace/work/scientific-decisions-v1-patterns-final/REPORT.md`: model behavioral patterns from two saved jobs, with signed values retained in JSON. No human numeric data were supplied or invented.
- `/workspace/work/scientific-decisions-v1-revision/REVISION.json`:10explicit matched rows, no automatic promotion.
- `/workspace/work/scientific-decisions-v1-benchmark-sealed/DEVELOPMENT_REPLAY.json`: development-only replay. No fresh models, optimizer updates, LLM calls or heldout evaluation.

The stopped catalogue/framing scientific records, clocks, budgets and historical unknown holds remain unchanged. Future source selection is updated separately; no restart is implied.
