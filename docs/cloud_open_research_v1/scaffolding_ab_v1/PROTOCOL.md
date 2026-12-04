# SRN scaffolding A/B pilot — prepared, not launched

## Question and intervention

Does an explicit catalogue of model/training/pretraining interventions help an autonomous lab obtain stronger behavioral and mechanistic evidence than a general computational framing alone?

A: shared computational-mechanisms framing + broad, unranked intervention catalogue.
B: the identical computational framing, without the catalogue.
Both: identical advisory stagnation review, task, interface, evaluator, role architecture, model/reasoning settings, tool access, logging and resource limits. B has the same permitted scientific actions as A. There is no parameter allowlist, compulsory sweep or requirement to use catalogue entries. The catalogue is a curated, non-exhaustive synthesis, not an exhaustive literature review.

This is a comparison of added catalogue scaffolding against shared background scaffolding. Existing operational prompts and author role names already provide some hints. It is not a completely unscaffolded-versus-scaffolded intelligence test.

## Repair a bias in the old instructions

The old human-matched PATTERNS explicitly said:
“Investigate contextual encoding/presentation mechanisms within a minimal shared SRN”.
That is a plausible source of the earlier encoding focus, not proof of its cause.

The opt-in prompt hook replaces just that preference with:
“Investigate competing computational explanations within a minimal shared SRN”.
This identical change applies to both arms. The previous run remains unchanged. Human task methods, behavioral objective, protocol ID, CE scorer, primary absolute boundary definition and signed auxiliary measures remain unchanged.

The catalogue includes initialization among many unranked possibilities. Therefore A is explicitly informed that this lever exists; any rediscovery is catalogue-assisted. It supplies no winning settings, original model recipe or prior lab outcomes. Initialization is not singled out in the shared framing. Pretrained-model knowledge of the target paper cannot be excluded.

## Fresh cohorts and isolation

Use fresh scientific cohorts, not continuations of the completed lab. Do not copy its programs, dialogue, question memory, checkpoints or inferred outcomes. Preserve cumulative resource accounting separately; resource inheritance must not import science. Keep each arm's discussions and discoveries isolated until analysis. General literature is equally available; prevent deliberate retrieval of the target paper's model recipe or local archives. Record accidental exposure and analyze contaminated runs separately rather than erasing them.

Catalogue entries that change the model class are clearly separated. The primary task remains a minimal shared SRN. Neither arm can claim primary replication from separate experts, an LSTM, altered targets or an imposed switching penalty. Broader auxiliary ideas can be recorded without silently changing the comparison.

## Replication and allocation

Recommended initial pilot: three independent lab runs per arm, organized as three matched resource blocks. This is exploratory; three pairs do not support a precise general estimate of how much scaffolding all scientific agents require. One pair can be an operational shakedown, not evidence of a reproducible treatment effect.

Randomize catalogue/framing execution order within each block before launching. Use separate process/root state for each run. Match model/reasoning version, initial shared human methods, maximum role-token allowance, wall time, numerical CPU and tools. Model-training seeds are nested observations, not independent lab replicates. Record task scheduling and weekly availability; if concurrent runs share a ledger, the launcher must reserve equal allowances before dispatch, not let the faster arm consume the other's allowance. Use the existing cumulative 50% weekly ceiling and 48% dispatch stop across the whole study, never 50% per arm.

No new allocation or deadline is chosen in this package. The old window has expired; an existing run or its deadline must never be reset. There is no launcher here. Concrete new resource allocation, cumulative holds and active-work clearance must be reconciled before a separate launch.

## Evidence and analysis plan

Use the existing human-matched measurements, not a new reward:
- complete loss trajectories under both alternating orders and A-only/B-only/no-context controls;
- active and inactive before/after probe gains, including late practice and remaining loss headroom;
- absolute seq2-versus-previous-seq10 discontinuities and signed changes, with matched controls;
- complete seeds/configurations, learning failures, invalid programs, unsuccessful evaluations and omissions.

Before launching, pin the common evaluator/source hashes and a neutral, arm-blinded interpretation rubric. Do not invent a new behavioral success threshold after seeing outcomes. Have each lab nominate and freeze its final candidate/account before cross-arm comparison; do not choose a different “best” setting retrospectively in each metric. If multiple candidates are nominated, keep the same selection policy in both arms and retain every result. Any heldout evaluation needs a separate preregistered protocol and authorization; this package does not enable it.

Report final evidence per independent lab run and paired arm differences. Also report evidence-versus-cumulative role tokens, numerical CPU and elapsed time; catalogue reading and literature review costs count. Extra prompt length is part of the treatment and must be visible. Distinguish new evidence from job counts, repeated schedules, infrastructure repairs and scientific decisions. Report all runs, including quota/deadline stops and failures; do not replace unfavorable runs silently. No inferential confidence claim from treating blocks or model seeds as independent labs.

Secondary descriptive outcomes: which computational properties were considered, whether proposed interventions distinguish accounts, whether intermediate diagnostics support the explanation, and whether the original mechanism was rediscovered without target-recipe exposure. Mechanism-family counts are coded after the run, not shown as a reward. A different valid mechanism can meet the behavioral objective.

The two-arm test isolates catalogue addition conditional on shared review. It cannot identify the causal benefit of the stagnation review itself, or distinguish the separate effects of the catalogue's examples, citations and added length. A later factorial/ablation study could address those questions; do not add arms silently now.

## Shared stagnation review

The opt-in controller includes the same frame in existing proposer/critic/PI context. The detector considers distinct saved decision rounds, not polling ticks. It advises review for an exactly repeated question over three rounds, four rounds without a new artifact/review, or an explicit agent request. Four rounds is a starting trigger policy, fixed prospectively for both arms, not a stopping criterion or scientific threshold. The agent can justify continued work. New artifacts do not prove information gain; the existing role must judge whether substantive uncertainty changed. Exact wording detection misses paraphrases; ongoing successful but uninformative experiments may also need an explicit review request.

Recorded execution/access errors route first to an access/execution diagnosis, not a verdict that a hypothesis failed. Repeated requests without recorded errors still require checking actual coverage before a scientific interpretation. Fresh negative evidence and useful saved-data reviews count as evidence. The system never forces training, changes candidate ranking, refuses a plan or alters budgets.

The review asks for: supported/contradicted/unresolved accounts; the missing observation; an assumption worth reconsidering; relevant primary literature and its task/model limitations; and the cheapest test with predictions and supported/contradicted/inconclusive decisions. Use existing research_log, experiment_assessments and request_json.decision_question, so pre-experiment notes and post-experiment interpretations retain existing sealing/timestamps. Mark review_requested/review_completed in decision_question to request/cool down advisory review. Completion flags are agent reports, not independently verified literature use.

Literature access remains governed by the shared tools. The existing numerical sandbox has no network; this change does not bypass it, create a search agent, or add an external retrieval service. The review can reason over actually supplied/read sources and record literature retrieval needs; it must not claim a fresh search occurred when it did not. Before a live study, verify an equal usable host literature-retrieval path in both arms and that results reach the coordinator. Without that path, label this a hypothesis-review test with literature requests, not a test of autonomous literature discovery.

## Prepared implementation and checks

Isolated branch srn-scaffolding-ab-v1, based on srn-analysis-access-v2. Only opt-in new definitions with research_scaffolding={version:"srn-scaffolding-ab-v1",arm:"catalogue"|"framing"} receive the payload. It is saved in the existing immutable round INPUT. Default behavior is unchanged. Existing frozen checkouts and run files are not modified.

Run:
    PYTHONPATH=.:src python3 -m experiments.srn_scaffolding_ab_v1.protocol --prepare NEW_DIRECTORY

This writes two agent packets and a host STUDY.json exclusively to a new directory. It does not create a lab, ledger, process or model call. No training preflight is run. The definition overrides are not resource authorization.

Before launch, verify packet propagation in author/revision/review roles as well as coordinator roles, isolated roots, common human protocol/evaluator and artifact source hashes, live literature access, equal resource reservation, existing unresolved holds, and owner authorization. These are launch readiness checks, not additional scientific acceptance criteria.

Tests cover arm parity, disabled defaults, preferred-mechanism removal, review triggering/deduplication/cooldown, errors versus scientific verdicts, useful saved reviews, and exclusive preparation. Existing human protocol/runner and manager tests are also run using fixtures/mocks, with no scientific training.
