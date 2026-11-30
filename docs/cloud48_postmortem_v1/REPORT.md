# Lab postmortem: scientific search, agent workflow and infrastructure

**Snapshot: November 30, 2026, 3:39 p.m. Eastern. Round 45 was still training. This is an interim postmortem, not a final result or a recommendation to stop that work.** The original admission cutoff was 3:30:07 p.m.; the approved completion window ends at 7:30:07 p.m. No live state, budget, deadline or experiment was changed for this audit. No model call, network quota read, training or new model forward was performed.

## Overall judgment

The pilot demonstrated a functioning, auditable loop from model proposals through contained neural-network experiments to criticism and revised hypotheses. It produced useful behavioral comparisons and recovered substantial otherwise rejected work. It did **not** establish the owner's intended scientific success: preserving differentiated, context-specific representations while learning and generalizing. The experiment/measurement contract lagged behind that objective. Infrastructure faults also consumed attention and model usage, and a single slow numerical worker limited how much science fit into the window.

This was an exploratory instrument-development pilot with some informative results. It is not evidence that a swarm outperforms one competent agent, nor a confirmed solution to the representation problem. The most important improvement is to measure and specify the desired phenomenon directly; faster workers and better prompts alone will not resolve that gap.

## What actually happened

| Evidence at capture | Count / interpretation |
| --- | --- |
| Admitted distinct candidate configurations | 27, including round 45 |
| Completed numerical comparisons | 26; last completed scientific round 44 |
| Completed job records | 361, including 32 imported jobs; not 361 new experiments |
| Current work | One prior-training job running; seven jobs already queued; additional dependent work can become ready |
| Attempted optimizer updates in ledger | 1,267,128, including 159,120 imported historical attempts; includes unfinished current work |
| Recorded model-call rows | 341: 340 reconciled, one usage-unknown |
| Known reported model tokens | 8,139,759; the actual complete total remains unknown |
| Unknown-call reservation still held | 32,000 tokens; not actual usage and not proof the call used that amount |
| Known recorded CPU | 110,723 seconds, about 30.8 CPU-hours; imported/whole-ledger scope, excludes unreported current CPU |
| Registered predictions assessed | 42 across 19 completed deliberation rounds: 13 supported, 29 unsupported |
| Rounds with all assessed predictions supported | 3 of those 19 |
| Completed candidates passing all six competence checks | 0 of 26 |
| Final direct representation-splitting assessment | Not available |

These are different units. A round identifier is not an experiment count; a candidate comparison comprises multiple seed/task jobs; a cached job is not new training. The old controller reached operational attempt 300 through failure-only iterations, not 300 scientific experiments. The saved recovery resumed scientific round 45 after round 44 while preserving that operational history.

The last saved quota record reports 2% weekly use and nine cumulative percentage points across reset accounting. It is an older saved observation, not a fresh account check. The weekly allowance reset during the campaign, so token totals cannot be translated directly into one weekly percentage. Time and orchestration—not an established exhaustion of the quota—were important limits here.

## Scientific findings: what deserves follow-up

All experiments retained linear activations; recurrence was still present. The search covered seven readout-initialization multipliers, seven completed recurrent-normalization settings, four nominal scales, four update-rule variants, and individual changes to width, centering, gating and cue timing. Round 45 adds another recurrence value. Every candidate was restricted to one field changed from DEFAULT.

Selected descriptive results are below. C accuracy averages four reused development tasks within each of two initialization seeds. The six competence checks are two seeds × three competence-task jobs; those six checks are not six independent trained seeds. Joint outcomes are eight seed/task cells, not eight independent replications.

| Setting | Competence / 6 | Mean C accuracy | Joint behavioral outcomes / 8 | Reported signed B→A transfer |
| --- | ---: | ---: | ---: | ---: |
| DEFAULT reference | 0 | 42.9% | 0 | See saved paired comparisons |
| Width 32 | 5 | 87.5% | 2 | −3.277 |
| Nominal scale 1.0 | 5 | 91.1% | 5 | +0.088 |
| Nominal scale 0.75 | 5 | 89.3% | 5 | +0.058 |
| Nominal scale 0.5 | 3 | 98.2% | 3 | +0.029 |
| Centered initialization | 0 | 66.1% | 1 | +0.147 |
| Recurrent norm 1.5, round 44 | 0 | 46.4% | 0 | +0.714 |

**Width is a promising capacity lead, but it is not the overall behavioral winner.** Lower-scale settings have stronger aggregate behavioral results on some measures. Those results must remain in the record even though the owner rejected small-scale behavior as the desired route to split representations. Conversely, good low-scale scores cannot be presented as success at the owner's objective. Width also has a substantial negative signed transfer statistic, so a “bigger fixes everything” account is not supported.

Readout and optimizer changes mostly failed to solve background competence. They still help distinguish confidence/readout effects from changes to learning or representation, provided the interpretation stays narrow. Stronger recurrence did not consistently improve the measured outcomes: recurrence 1.2 and 1.5 failed their registered benefit predictions. Round 45 explicitly revises the story toward possible amplification harm rather than relabeling the same intervention as beneficial regardless of its outcome. Its result is pending.

All 26 completed comparisons are classified `background_inconclusive`. DEFAULT passed zero of six competence checks, and no candidate passed all six. This limits broad mechanistic conclusions; it does not erase observed behavioral differences or make a failed directional prediction successful. The inherited competence criterion requires each competence job's practiced contexts to reach CE ≤ 0.5 and at least six correct transitions out of seven after the registered 20 ordinary updates. Whether that is the right operational prerequisite for the owner's scientific question needs prospective justification, not post-hoc threshold relaxation.

In applicable additive linear conditions, Mixed-cue midpoint behavior can follow from the architecture's cue geometry; the runner already includes linear controls. Passing Mixed is therefore not an independent demonstration that useful split representations were learned.

The direct representation question remains untested. High C accuracy, low CE, small cross-task interference and passing a behavioral conjunction are not interchangeable with a preserved internal split. Familiar and Mixed tests were often nondiscriminating here: candidates passed all eight familiar cells in 22/26 comparisons and all eight Mixed cells in 23/26. That makes them useful safeguards, but insufficient evidence of the desired mechanism.

Two trained seeds and repeated use of the same development tasks make these findings descriptive. The PI adaptively sees those outcomes and selects subsequent conditions. No untouched confirmation cohort or decisive causal representation test is established by this record. Reported intervals must not be interpreted as robust population uncertainty or adjusted evidence after dozens of adaptive comparisons.

![Completed behavioral comparisons](scientific_results.svg)

## Was the system learning sensibly or trying to beat the grader?

There is positive evidence of sensible epistemic behavior: the agents retained negative effects, distinguished competence failure from hypothesis refutation, revised failed recurrence-benefit claims, and explicitly said that behavior did not establish splitting. Of 42 assessed prospective predictions, 29 were unsupported; only three rounds supported every assessed prediction. Preserving those failures is a useful feature. The 13/42 proportion is **not** a calibrated prediction-accuracy score: predictions have correlated endpoints, strict two-seed directional rules and unequal difficulty, and no matched baseline forecaster was evaluated.

I found no basis in these saved records to claim that the numerical scorer was rewritten to manufacture success. Execution remained a registered grammar with frozen native evaluator/source identities and A/B-only target training. However, a system can optimize an imperfect proxy without tampering with code. Repeated readout/scale choices can improve confidence-sensitive CE or reused task-bank scores while leaving the intended representation question unresolved. That is a specification and adaptive-selection risk, not evidence of deceptive intent.

The strongest warning is structural: the agents were asked for a one-field DEFAULT intervention, from an allowlist, under frozen scoring. They could not freely invent a representation assay or test combinations such as width × another mechanism. Their apparent scientific conservatism partly reflects the harness's search space. We should not expect prompt wording alone to overcome a missing executable measurement or an excluded intervention.

Owner guidance did change subsequent choices: rounds 44/45 moved from small nominal-scale sweeps to recurrent propagation and acknowledged the message about splitting. That is evidence of responding to the owner, but the new choices still changed a recurrence scalar and did not supply a direct representation assay. “Message acknowledged,” “method changed,” and “objective measured” are three separate achievements.

## How the multi-agent lab actually works

The roles are logical model calls with different prompts and saved context, not persistent independent researchers with unconstrained access to training code. The current definition pins future role calls to GPT-6.1 with medium thinking; earlier campaign phases used earlier runtime configurations. The four proposers receive the same evidence, so role labels alone do not guarantee independent beliefs. Their learning is primarily revised hypotheses and saved context; the experiment networks receive gradient updates, while this workflow does not fine-tune the LLM agents' weights. Most role orchestration is sequential. Four numerical workers for the *next* campaign are a separate throughput feature, not four more LLM researchers.

```mermaid
flowchart TD
  H[Owner guidance and questions] --> PI[PI plans saved-data diagnostics]
  E[Ledger, checkpoints and evidence packet] --> PI
  PI --> Q[Trusted allowlisted saved-data queries]
  Q --> P[Four proposer calls: initialization / learning / capacity / alternative]
  P --> C[Comparison critic]
  C --> R[One combined pool-revision call]
  R --> S[PI selection, optional one extra query and final selection]
  S --> V[Host validation and prospective prediction registration]
  V --> N[Native training and competence / target jobs]
  N --> A[Deterministic prediction assessment]
  A --> RC[Result critic]
  RC --> D[PI retain / revise / abandon / stop]
  D --> E
  D --> H
```

The earlier workflow had two pitches and a more linear review cycle. The later deliberation protocol adds four specialties, public comparison, one revision and optional diagnostic follow-up. That is a bounded design choice, not an empirically established optimum from another paper. It limits cost and avoids endless debate, but may still produce correlated proposals and repeated explanations.

Useful properties: independent initial pitches from a frozen packet; explicit alternatives and predictions; host validation before execution; criticism after measured results; durable PI open questions and proposal backlog; saved-data tools instead of unbounded code execution; separate owner-message submission, inclusion and answer receipts.

Weak properties: the combined revision step can homogenize the pool; the same model family can share blind spots; the PI has no reliable measured information-gain or compute-cost model; complex role choreography repeats much evidence; a finite one-field grammar encourages nearby scalar sweeps; diagnostic answers can be saved successfully yet fail to reach the next prompt. No controlled one-agent/two-proposer/four-proposer comparison was run. Thus there is no measured marginal scientific benefit, agent-count scaling law, or evidence that another communicating lab would improve results.

## Operational history and root causes

| Failure family | What the record establishes | Lesson |
| --- | --- | --- |
| Pre-run managed authentication and local filesystem startup | Earlier diagnostics documented locally recognized ChatGPT credentials with endpoint 401s; writable home/SQLite changes and official device login were needed during setup | Separate actual app-server/auth/network preflight from synthetic fixtures; do not infer native endpoint readiness from a local login label. These pre-run incidents are outside the campaign-call denominator. |
| Initial numerical transport/permissions | Seven saved `stopped_on_error` records include repeated numerical failures, a permission error, proposal validation and role failures | Count incident identities, not log lines; a source test passing is not end-to-end production validation. |
| Prompt/context growth | 88 proposal-unavailable event records explicitly cite evidence exceeding the prompt allowance before dispatch | Raising one limit without bounding history moved the bottleneck; no model tokens were dispatched for these specific records, but the failed cycles still consumed time and other phase calls. |
| Inconsistent bounds | Documentation records 300-round rollout with diagnostic validators still at 24 and a 66,819-byte prompt exceeding a frozen 65,536-byte bootstrap read | Bounds must be checked across all layers before scheduling, with capacity near the actual intended payload size. |
| Reservation treated as acceptance ceiling | 33 metered valid replies were rejected; they cost 1,078,252 known tokens, about 13.2% of the known campaign subtotal | Reservation estimates, actual usage and the owner-approved percentage policy must have separate semantics. This was an avoidable harness defect. |
| Failure-only continuation | Operational attempts advanced to 300 without corresponding science; repeated failures also enlarged context | “Keep going” needs a progress definition and an error mode that changes behavior, not an empty loop that spends round numbers or repeats blocked planning. |
| Diagnostic routing and compact views | Saved round-range/reference-chain repairs and PI narratives distinguish saved artifacts from actually supplied numbers | Retrieval success must mean the relevant numeric evidence reached the consuming role. Source hashes alone do not establish comprehension or adequate context. |
| Slow numerical execution | Growing-ledger totals scans, full-state copies and checkpoint saves were measured bottlenecks | Profile before buying compute. The small network was not the only significant cost. |

The recovery was substantive and largely successful: all 33 rejected complete replies were retained, yielding seven unique configurations, six untested at recovery. Recovery itself required zero new model calls or optimizer updates and did not recharge their usage. The original rejection records, unknown usage hold and scientific results were preserved. Recovered proposals are not recovered scientific results—unexecuted proposals have no measured outcome.

The campaign did not operate unattended without engineering interventions. A reliable overnight system must be evaluated on human intervention burden and failure recovery, not merely on whether its controller process is currently alive. This audit cannot reconstruct exact hands-on minutes or downtime: there is no complete intervention/session-time ledger. It also cannot attribute the rejected-token cost to irrecoverable scientific waste, since the replies were later salvaged; it was nevertheless delayed usable work and avoidable validation churn.

## The post-hoc metrics: what is useful and what is misleading

The metrics added during the run are valuable, but some counters lack the semantics needed for a headline score.

* **Use ledger identity for admissions and costs.** There are 27 node records and 26 results, versus 33 raw admission event records. Recovery/reuse events can repeat. Sum unique call rows, not repeated completion/reuse receipts.
* **“Zero useful new results” means labels are missing.** The cached audit reports zero explicitly useful new results; it also records missing usefulness/novelty fields. It is not evidence that all 26 comparisons were worthless. Novelty and usefulness need a predeclared rubric and reviewer judgment.
* **“Zero failed role attempts” is not end-to-end reliability.** The cached audit reports zero failed roles while 33 `role_output_rejected` records and seven controller stops exist. Its role-failure category omits these rejection events and the cached report predates five more call rows. Reconciled usage is not a successful, usable scientific response.
* **“Zero executed tests” is a coverage mismatch.** The generic audit looks for event types such as `test_executed`; the run records diagnostics under `diagnostic_cpu` and predictions under separate assessment files. Zero in that counter does not mean no tests/diagnostics ran.
* **Unknown remains unknown.** One call is usage-unknown, with its full 32,000-token/120-CPU-second hold retained. The known token subtotal is 8.14 million; the total is not known. The additional current numerical CPU reservation is not actual CPU consumption.
* **Checkpoints are evidence assets, not discoveries.** The cached audit lists 720 checkpoint records, with pin coverage unspecified. Counts and file size do not measure scientific progress. Serializing every saved state repeatedly explains storage and I/O costs; it is not a sign the neural nets themselves are large.
* **Costs need comparable scope.** The gross known-token subtotal divided by 26 completed comparisons is about 313,000 tokens per comparison, including planning, review, failures and current unfinished work. It is not marginal training cost, cost per discovery or a model-only experiment price.

The largest single role-phase subtotal was PI diagnostics: approximately 1.24 million tokens over 51 call rows. Across all named proposer phases, roughly 43% of known tokens went to proposal calls; the remainder went to diagnostics, criticism, revision and coordination. That is not automatically waste—review can improve decisions—but its incremental value was not measured. The absence of a single-agent control prevents a fair “swarm efficiency” claim.

![Known costs by role phase](role_costs.svg)

## What worked well

1. Frozen scientific execution and protected training/scoring contracts made comparisons more trustworthy and repairable than free-form agent code execution.
2. Paired seed/task comparisons, explicit signed effects and prospective predictions made failures visible and constrained post-hoc storytelling.
3. Exact caching/prior reuse and immutable role provenance prevented repaired orchestration from automatically retraining or charging saved calls twice.
4. PI and critic narratives did update in response to failed predictions. Round 44's recurrence-benefit story was rejected; round 45 registers a different harm prediction before measurement.
5. Communication evolved from message delivery to explicit answer receipts, with persistent owner guidance kept distinct from resolved questions.
6. Profiling led to measured future improvements: faster accounting reduced a two-seed fixture from 315 to 221 seconds; four workers completed a fixed four-seed fixture in 152 seconds versus 245 with two. The alternative checkpoint serializer was slower and was rejected as a speed recommendation. Four-worker production dispatch is now implemented for fresh future runs, with atomic ownership, CPU reservations, deduplication and failure-drain checks; it was not applied to the live campaign.

These are engineering and scientific-process successes. They do not by themselves establish the scientific target or the superiority of multi-agent organization.

## Next-campaign changes, in priority order

**1. Write a shared success contract in words and executable measurements.** The owner should be able to recognize the target from examples: contexts retain functionally distinct internal structure during adaptation; changes are selective rather than simply reducing confidence or globally suppressing learning; C generalization is useful without direct C training. Pair that description with predeclared measurements of representation stability/selectivity and behavioral transfer. Do not define splitting solely as orthogonality or a visually separated plot: coordinate changes can change that appearance without changing function. Use matched checkpoints, held-out probes and, where valid, causal/context-swap interventions to distinguish representation preservation from readout/bias effects. These assays are proposals, not analyses performed here.

**2. Validate prerequisites cheaply and keep the lab moving between branches.** Use a staged competence screen, followed by small targeted diagnostic work when it fails, before paying for every full target cell. Preserve the failed-competence evidence. A branch can be inconclusive without the entire campaign stopping. If baseline competence is essential, establish a reference that meets the intended capability requirement before drawing mechanism conclusions. Keep thresholds prospective; do not loosen them to promote a favorite result.

**3. Allow carefully staged combinations once a mechanism is credible.** One-field DEFAULT changes gave interpretable first comparisons, but cannot test width × another intervention. A small preregistered factorial with matched controls can address interactions. Do not simply select the highest repeated development score; reserve untouched seeds/tasks for confirmation and analyze seed-level effects before task aggregation.

**4. Make system-health metrics reflect usable progress.** Track model requests, metered-but-rejected outputs, valid proposals, unique configurations, admitted comparisons, completed comparisons, answered scientific questions and independently judged useful findings separately. Track input/output/cached tokens by phase, wall and CPU cost by comparison, peak RSS, bytes retained and time waiting versus training. Add incident fingerprints, time-to-recovery, consecutive no-progress cycles and human interventions. A warning should cause a cheaper revised action or branch deferral; unsafe accounting, isolation failures and genuine budget boundaries must remain protective stops.

**5. Evaluate the agent architecture rather than assume it scales.** Compare a strong single PI, a two-proposer workflow and the four-proposer deliberation workflow under matched budgets, task access and scoring. Record which selection changed after criticism, whether a changed selection was later useful, proposal diversity, repeated-configuration rate and blinded error detection. Freeze the controller within a cohort; treat major repairs as new operational epochs. Otherwise time trends confound learning, model changes, tool repairs and evolving context.

**6. Use four numerical workers with the tested accounting for the next fresh run.** Preserve deadlines, usage policy and checkpoint durability. Run only ready independent jobs; prerequisite chains can leave slots idle. Keep a compact dashboard plus immutable raw receipts, compress completed traces, and use retention tiers rather than deleting negative evidence. More CPU hardware can increase throughput later, but it cannot fix an undefined objective or a broken evidence route.

## Limits and reproducibility

This is a saved-evidence audit of the current recovered lineage, not a new scientific experiment. SQLite tables and grouped step counts were captured in one read transaction. State/event/PI/prediction files were copied sequentially; round 45 remains live, so later files can differ from this snapshot. The cached `POSTHOC_AUDIT` is deliberately retained as a stale artifact rather than overwritten. Historical pre-run login incidents and some failure-only operational history are represented by preserved repair documents/receipts rather than a complete original trace collection; exact full-lifetime downtime, human labor, API monetary cost, scientific novelty and causal benefit of agents remain unknown.

[Derived metrics](evidence/METRICS.json) · [All 26 comparisons](evidence/COMPARISONS.csv) · [Snapshot scope](evidence/SNAPSHOT.json). Compressed evidence and a checksum manifest accompany the report. No authentication files, raw process environments, credentials, neural checkpoints or dependency trees are included. The report's source scripts reproduce arithmetic and figures from the saved snapshot; they do not run training, model calls or diagnostics against new neural states.
