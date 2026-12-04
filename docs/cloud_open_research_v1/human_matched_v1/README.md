# Human-task-matched SRN cohort

Owner authorized terminating the exploratory behavior-only cohort and starting a separate scientific cohort with a fixed human-task protocol. The old run closed cleanly at administrative round170 after round169, with14completed numerical jobs and reconciled calls. Its final backup is a637372ac2dfbff0635894e2a537cb86d16bbc0e. It is not pooled with this new study.

Primary task: same visible eight-item sequence and targets under Maze-like A, Melody-like B, or no contextual cue.10blocks x10sequence presentations; modeled10secondbreaks with no optimizer update and explicitly declared state/reset policy. Five matched design cells: alternating A-first/B-first, A-only, B-only and no-context. Match architecture and initial parameters within seed; seek replication across independent seeds. Context encoding/mechanism is agent-chosen; no paper model source, winning settings or previous experimental outcomes are supplied.

Human familiarity involved2consecutive sequences at90%accuracy within4seconds; a predictive SRN lacks motor RT, so an analogue or omission must be reported. No claim of exact sensorimotor equivalence, participant-level fit, fatigue mechanism or milliseconds is made. Displayed-sequence execution versus next-symbol prediction remains an explicit abstraction.

The primary curves omit sequence1 of each block. Primary boundary discontinuity is abs(loss of seq2 in new block minus loss of seq10 in preceding block). Retain signs, direction, single-context/no-context baselines and matched block before/after A/B probes. Small cross-context improvements are allowed; large transfer and deterioration remain explicit. Boundary discontinuities are not automatically causal switch costs. Representation splitting remains a hypothesis, not an architectural requirement or automatic behavioral inference.

Implementation:
- `experiments/srn_human_matched_v1/protocol.py`: fixed task, prompt and host CE/boundary arithmetic.
- `audit.py`: bounded source-verified trace audits, saved under human_protocol_audits. Missing/incomplete traces are advisory feedback, not controller halts or discarded experiments.
- `runner.py`: separate new cohort, inherited original start/window/deadline, cumulative weekly allowance, previous metered CPU and retained80secondpreflight hold. No historical ledger/trial reconstruction.
- Existing engine supplies the pinned protocol to every training job and independently recomputes audit CE from saved probabilities; numerical containment remains unchanged.
- Companion serves `human_sequences`, `human_boundaries`, `human_learning` via existing bounded table_query; decision memory, cheap-test guidance and resource reporting remain available.

Raw probabilities and optimizer/probe timing are still program reports. The host verifies trace identity, schedule coverage, probabilities and arithmetic, not a formally instrumented optimizer trace. Missing/mismatched records are unassessed; no synthetic success score or numerical acceptance thresholds were introduced. Heldout API remains opt-in and unrun.

Original admission deadline1796421636.3069503 and completion grace1796422536.3069503 remain fixed. Fresh study birth time is recorded separately from inherited resource-window start.50%weekly ceiling,48%dispatch stop, four-worker maximum,1000round administrative cap, GPT6.1-sol medium and existing runtime/image/dependencies are retained. New backup branch srn-human-matched-archive-v1. No image build, install, standalone preflight or repeated setup test is performed.

Validation:136controller, baseline, companion, decision support and new protocol tests passed, including negative signed changes versus absolute boundary measures, warm-up exclusion, incomplete schedule feedback, unchanged task labels, fresh-cohort isolation and inherited accounting/deadline. No new neural training is performed by implementation tests.

Launch note: initial companion process attempted to read START before the controller published it. Original COMPANION.log and SERVICE_LAUNCH are retained. Controller/model execution was unaffected. `launch.start_companion` now requires START, a fresh live controller heartbeat, original grace window and an available service lock before launching. An additional regression test rejects premature service launch. The dependency-checked SERVICE_LAUNCH-v2 and current heartbeat identify the live companion.
