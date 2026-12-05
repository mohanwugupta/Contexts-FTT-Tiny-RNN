"""Human task methods, without published network recipe or winning settings."""
from experiments.srn_behavior_discovery_v2.protocol import SEQUENCE,PATTERNS,INTERFACE
from experiments.cloud_open_research_v1.contract import digest,score_predictions

BASE_PATTERNS=PATTERNS
def patterns(neutral=False):
 return BASE_PATTERNS+'\nThe primary objective is to reproduce human context-dependent skill learning under the fixed human task below. Context changes presentation/meaning, not movements, next-symbol targets, reward labels or the correct sequence. '+('Investigate competing computational explanations' if neutral else 'Investigate contextual encoding/presentation mechanisms')+' within a minimal shared SRN; do not insert separate context experts, a lookup table, an explicit switching penalty or context-dependent scoring. Internal representational splitting is a hypothesis, not an imposed architecture or required geometry. Match learning trajectories and human boundary discontinuities relative to controls; reliable low endpoint loss alone is insufficient.'
PATTERNS=patterns()
CONTRACT='''HUMAN-MATCHED PRIMARY TASK: use request['provided_human_protocol'], whose immutable id defines10blocks of10sequence presentations each. The sequence is visible; explain how a predictive SRN abstracts this visible motor-execution task. Contexts A/B stand for Maze visual-game and Melody audiovisual/music presentations of the same physical sequence; choose a defensible contextual encoding, not different target sequences. Compare alternating_A and alternating_B starting orders with A_only,B_only,NoContext controls using the same candidate architecture and matched initial parameters within seed; counterbalance independent seeds. NoContext means absence of the contextual cue, not a third learned task. Cheap pilots can cover a subset but cannot claim full human replication. Primary human-matched runs have100sequence presentations, not arbitrary stopping schedules; any longer training, pretraining or extra exposure is a separate auxiliary experiment. The human familiarization criterion was2consecutive sequences at>=90%accuracy in<4s; an SRN has no literal motor RT, so report a principled familiarization analogue or its omission separately, without unreported primary exposure. Breaks are10seconds in the modeled schedule, not time.sleep; do not optimize weights during the break. Declare hidden-state/reset and break policies; compare them consistently across conditions. Do not claim a biological time constant from optimizer steps. Loss is the prespecified performance analogue, not milliseconds; no arbitrary RT transform or simulated fatigue penalty should manufacture the target effect.
ARTIFACT CONTRACT: retain existing report.json/segments/checkpoints and save human_sequence_trace.json={"protocol_id":request['provided_human_protocol']['id'],"trials":[{"trial_id":"unique","seed":0,"condition":"alternating_A","initial_parameter_sha256":"...","reset_policy":"...","sequences":[{"block":1,"sequence":1,"context":"A","probabilities":[four-class probabilities for each of the7provided next-symbol targets]}],"block_probes":[{"block":1,"when":"before","A":[7four-class rows],"B":[7four-class rows]},{"block":1,"when":"after","A":[7four-class rows],"B":[7four-class rows]}]}]}. Record all100sequence predictions during execution, without fitting during readout; record no-update before/after A/B probes each block to distinguish active improvement, inactive transfer/deterioration and loss floors. Save raw traces for all conditions/seeds, including failures; no synthetic loss adjustments. The host recomputes CE from probabilities. Exclude sequence1 in each block from primary analyzed curves. Primary boundary discontinuity is ABS(loss at sequence2 of new block minus loss at sequence10 of preceding block), paired with the same boundary measures in single-context controls. Also retain signed changes in both directions. These are published boundary measures, not causal switched-versus-repeat costs; auxiliary same-weight/history interventions remain distinct. Compare full trajectories and exposure-matched controls; allow small cross-context improvements, retain deterioration explicitly, and do not infer independent representations from these behavioral measures alone. Use defer request_json.table_query with table=human_sequences,human_boundaries,human_learning to retrieve host-recomputed measurements through the saved-data companion. Protocol incompleteness is returned as feedback, never a global stop rule. The mandatory schedule/measurements are experimental conditions, not a prescribed network mechanism.'''


TRANSITION_GUIDANCE='''PRIMARY TRANSITION COST: report |CE(new block sequence2) - CE(previous block sequence10)|. For averages, use mean(abs(each boundary change)), not abs(mean(signed changes)); opposite directions must not cancel. Signed change is diagnostic only and must be shown separately when helpful. A negative signed change still contributes its magnitude to the primary absolute metric; do not require a positive signed disruption to reproduce this target. Compare absolute magnitudes, their evolution across practice and matched single-context controls. The sign can explain direction, but is not the primary behavioral acceptance criterion. Keep active/inactive learning gains signed: this absolute convention applies to transition changes, not transfer or learning gains.'''
CONTRACT+='\n'+TRANSITION_GUIDANCE


def protocol():
 p=dict(version='human-matched-srn-v1',sequence=SEQUENCE,blocks=10,sequences_per_block=10,break_seconds=10,sequence_visible=True,conditions=dict(alternating_A=['A','B']*5,alternating_B=['B','A']*5,A_only=['A']*10,B_only=['B']*10,NoContext=['NoContext']*10),primary_boundary=dict(new_sequence=2,previous_sequence=10,absolute=True),warmup_excluded_sequence=1,performance='teacher-forced predictive CE over7next-symbol targets; analogue, not human RT',break_policy='modeled interval without optimizer updates; declare state/reset policy',human_familiarization='2consecutive sequences at>=90percent accuracy and under4seconds; model analogue/omission must be documented',mechanism='agent-chosen context representation within shared minimal SRN; no model recipe supplied')
 return dict(p,id=digest(p))


def cases():
 return [dict(input=dict(prefix=SEQUENCE[:i+1],position=i,context=c),label=SEQUENCE[i+1]) for c in ['A','B','NoContext'] for i in range(7)]


def score_trace(trace,p):
 output=[];errors=[];seen=set()
 if not isinstance(trace,dict) or trace.get('protocol_id')!=p['id']:return dict(status='incomplete_protocol',errors=['Protocol id missing/mismatched'],trials=[],full_behavioral_target_verified=False)
 trials=trace.get('trials',[])
 if not isinstance(trials,list):return dict(status='incomplete_protocol',errors=['Trials must be a list'],trials=[],full_behavioral_target_verified=False)
 for trial in trials:
  if not isinstance(trial,dict):errors.append('Malformed trial');continue
  tid=trial.get('trial_id');condition=trial.get('condition');issues=[];coordinates={};measurements=[]
  if not isinstance(tid,str) or tid in seen:issues.append('Missing/duplicate explicit trial id')
  else:seen.add(tid)
  schedule=p['conditions'].get(condition)
  if schedule is None:issues.append('Unknown primary condition')
  rows=trial.get('sequences',[])
  if not isinstance(rows,list):rows=[];issues.append('Sequences must be a list')
  for row in rows:
   try:
    b,s=row['block'],row['sequence']
    if type(b) is not int or type(s) is not int or not 1<=b<=10 or not 1<=s<=10:raise ValueError('Out-of-schedule coordinate')
    if (b,s) in coordinates:raise ValueError('Duplicate sequence coordinate')
    if schedule is None or row.get('context')!=schedule[b-1]:raise ValueError('Context schedule mismatch')
    loss=score_predictions(row.get('probabilities',[]),SEQUENCE[1:])['ce'];coordinates[b,s]=loss
    measurements.append(dict(block=b,sequence=s,context=row['context'],loss=loss,primary=s!=1))
   except (ValueError,KeyError,TypeError,IndexError,OverflowError):issues.append('Invalid sequence row or probabilities')
  complete=len(coordinates)==100 and not issues;boundaries=[]
  for b in range(2,11):
   if (b,2) in coordinates and (b-1,10) in coordinates:
    delta=coordinates[b,2]-coordinates[b-1,10];boundaries.append(dict(block=b,incoming_context=schedule[b-1],signed=delta,absolute=abs(delta)))
  probes={};probe_errors=[]
  for row in trial.get('block_probes',[]) if isinstance(trial.get('block_probes',[]),list) else []:
   try:
    b,when=row['block'],row['when']
    if type(b) is not int or not 1<=b<=10 or when not in ['before','after'] or (b,when) in probes:raise ValueError('Invalid probe coordinate')
    probes[b,when]={c:score_predictions(row[c],SEQUENCE[1:])['ce'] for c in ['A','B']}
   except (KeyError,ValueError,TypeError,IndexError,OverflowError):probe_errors.append('Invalid before/after probe')
  gains=[]
  for b in range(1,11):
   if (b,'before') in probes and (b,'after') in probes:gains.append(dict(block=b,active_context=schedule[b-1] if schedule else None,loss_before=probes[b,'before'],loss_after=probes[b,'after'],gains={c:probes[b,'before'][c]-probes[b,'after'][c] for c in ['A','B']}))
  output.append(dict(trial_id=tid,seed=trial.get('seed'),condition=condition,initial_parameter_sha256=trial.get('initial_parameter_sha256'),reset_policy=trial.get('reset_policy'),schedule_complete=complete,errors=issues,probe_errors=probe_errors,probe_coverage=len(probes),analyzed_sequences=[r for r in measurements if r['primary']],boundaries=boundaries,block_learning=gains,source_measurements='program-reported probabilities; CE independently recomputed, optimizer/probe timing not independently instrumented'))
 return dict(status='coverage_audit',protocol_id=p['id'],trials=output,errors=errors,full_behavioral_target_verified=False,RT_fit=False,scope='Human-schedule proxy; compliance coverage is not scientific success or proof of separate learning states')
