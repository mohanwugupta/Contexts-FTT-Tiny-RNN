"""Source-linked decision memory over existing authority; no execution or grading.

Run `python -m ...research_cycle --run RUN --destination NEW_DIRECTORY` to
export a read-only retrospective. Live snapshots are written only by the manager.
"""
import argparse,json,math,sqlite3
from collections import Counter
from pathlib import Path
from research_search.common import read,sha,write
from . import records
from .contract import ID,score_predictions,digest

VERSION='evidence-cycle-v1'
MAX_JSON_BYTES=8*1024**2
STAGES=['interface_check','pilot','development','replication','confirmation']


def reported_updates(claims):
 """Counts are reported, never an independent optimizer meter."""
 fields=['completed_optimizer_updates_this_run','optimizer_updates','completed_optimizer_updates']
 values={k:claims[k] for k in fields if k in claims}
 valid=bool(values) and all(type(v) in (int,float) and math.isfinite(v) and v>=0 and int(v)==v for v in values.values())
 n=next(iter(values.values())) if valid and len(set(values.values()))==1 else None
 return dict(value=n,fields=values,kind='training' if n is not None and n>0 else 'diagnostic' if n==0 else 'unknown',provenance='program-reported; optimizer accounting unverified')


def _number(v):return type(v) in (int,float) and math.isfinite(v)
def _text(v,n=1400):return str(v)[:n]


def _artifact(root,jid,name,warnings):
 """Read only published JSON with verified identity and bounded parsing cost."""
 if not ID.fullmatch(jid):raise ValueError('Invalid job identity')
 folder=root/'open_attempts'/jid/'artifacts';p=folder/name;manifest_path=folder.parent/'ARTIFACTS.json'
 if not manifest_path.is_file():return None
 if manifest_path.is_symlink() or not manifest_path.resolve().is_relative_to(root):
  warnings.append('artifact manifest escaped run');return None
 manifest=read(manifest_path)
 if name not in manifest:return None
 if p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()) or not p.resolve().is_relative_to(root) or not p.is_file():
  warnings.append(name+': unsafe or missing artifact');return None
 if p.stat().st_size>MAX_JSON_BYTES:
  warnings.append(name+': exceeds bounded summary reader; use existing paged retrieval');return None
 if sha(p)!=manifest[name]:warnings.append(name+': artifact hash mismatch; not summarized');return None
 try:
  value=read(p)
  return value if isinstance(value,dict) else None
 except (ValueError,OSError):warnings.append(name+': invalid JSON');return None


def _losses(report):
 arms=report.get('arms')
 if not isinstance(arms,dict):arms={'single':report}
 out={}
 for name,arm in arms.items():
  if not isinstance(arm,dict):continue
  before=arm.get('initial_losses',{});after=arm.get('final_losses',{})
  if not isinstance(before,dict) or not isinstance(after,dict):continue
  gains={k:before[k]-v for k,v in after.items() if k in before and _number(v) and _number(before[k])}
  segments=[]
  for segment in arm.get('segments',[]) if isinstance(arm.get('segments',[]),list) else []:
   if not isinstance(segment,dict):continue
   a=segment.get('active_loss_gain');b=segment.get('inactive_loss_gain')
   if not _number(a) or not _number(b):continue
   segments.append(dict(active_context=segment.get('active_context'),start_step=segment.get('start_step'),end_step=segment.get('end_step'),active_gain=a,inactive_gain=b,active_minus_inactive_gain=a-b,inactive_to_active_gain=b/a if a>0 else None))
  if gains or segments:out[name]=dict(initial_losses=before,final_losses=after,loss_gains=gains,segments=segments,initial_parameter_sha256=arm.get('initial_parameter_sha256'),completed_updates=arm.get('completed_updates'),scope=report.get('measurement_scope','program-reported; scope unverified'))
 return out


def _switching(report):
 rows=[]
 for m in report.get('measurements',[]) if isinstance(report.get('measurements',[]),list) else []:
  if not isinstance(m,dict):continue
  groups={};excluded=0
  for pair in m.get('raw_pairs',[]) if isinstance(m.get('raw_pairs',[]),list) else []:
   if not isinstance(pair,dict):continue
   a=pair.get('switched',{}).get('destination',[]);b=pair.get('repeat',{}).get('destination',[])
   if not a or len(a)!=len(b) or any(not isinstance(x,dict) or not isinstance(y,dict) or not isinstance(x.get('input'),dict) or x.get('input')!=y.get('input') or 'label' not in x or x.get('label')!=y.get('label') or x.get('actual_cue')!=y.get('actual_cue') or not _number(x.get('ce')) or not _number(y.get('ce')) for x,y in zip(a,b)):
    excluded+=1;continue
   key=(str(pair.get('control','unknown')),str(pair.get('direction','unknown')))
   groups.setdefault(key,[]).append([x['ce']-y['ce'] for x,y in zip(a,b)])
  controls={}
  for (control,direction),values in groups.items():
   # Different observation lengths cannot be pooled by positional index.
   lengths={len(v) for v in values}
   summary=dict(matched_pair_count=len(values),mean_first_destination_ce_difference=sum(v[0] for v in values)/len(values),positional_ce_differences=[sum(v[i] for v in values)/len(values) for i in range(len(values[0]))] if len(lengths)==1 else None)
   controls.setdefault(control,{})[direction]=summary
  if groups:rows.append(dict(global_step=m.get('global_step'),directions=controls.get('carried',{}),controls=controls,excluded_unmatched_pairs=excluded,parameter_freeze='unverified',scope=m.get('scope','program-reported'),interpretation='signed switched minus repeat; negative effects retained; varying destination inputs do not establish recovery'))
 return rows


def _training_boundaries(report):
 groups={}
 for e in report.get('signed_boundary_events',[]) if isinstance(report.get('signed_boundary_events',[]),list) else []:
  if isinstance(e,dict) and _number(e.get('signed_boundary_change')):groups.setdefault(str(e.get('direction','unknown')),[]).append(e['signed_boundary_change'])
 return {k:dict(n=len(v),primary_metric='mean_absolute_change',mean_absolute_change=sum(abs(x) for x in v)/len(v),min_absolute_change=min(abs(x) for x in v),max_absolute_change=max(abs(x) for x in v),mean_signed_change=sum(v)/len(v),min_signed_change=min(v),max_signed_change=max(v),positive_fraction=sum(x>0 for x in v)/len(v),signed_role='diagnostic only',frozen_switch_control=False,scope='training-boundary magnitudes; signed direction diagnostic, not frozen switched-versus-repeat') for k,v in groups.items()}


def _host_scores(root,jid,warnings):
 """Recalculate host CE from saved probabilities and the pinned labeled cases."""
 rows=[]
 for p in sorted(root.glob('open_evaluations*/'+jid+'.json')):
  if p.is_symlink() or not p.resolve().is_relative_to(root) or p.stat().st_size>MAX_JSON_BYTES:continue
  report=read(p);eid=report.get('evaluation_job')
  if not isinstance(eid,str) or not ID.fullmatch(eid):continue
  cases_path=next((x for x in root.glob('EVALUATION*.json') if not x.is_symlink() and x.stat().st_size<=MAX_JSON_BYTES and sha(x)==report.get('evaluation_sha256')),None)
  predictions=_artifact(root,eid,'RETURN.json',warnings)
  if cases_path is None or predictions is None:
   warnings.append('Host score inputs unavailable; not recomputed');continue
  try:
   cases=read(cases_path);probs=predictions.get('probabilities',[])
   scores=score_predictions(probs,[x['label'] for x in cases])
   by_context={}
   for name in sorted({x['input']['context'] for x in cases}):
    ids=[i for i,x in enumerate(cases) if x['input']['context']==name]
    by_context[name]=score_predictions([probs[i] for i in ids],[cases[i]['label'] for i in ids])
   agrees=abs(scores['ce']-report['scores']['ce'])<1e-12
   if not agrees:warnings.append('Saved host CE differs from recomputed CE')
   rows.append(dict(source=str(p.relative_to(root)),sha256=sha(p),evaluation_job=eid,evaluation_sha256=sha(cases_path),scores=scores,by_context=by_context,saved_ce_agrees=agrees,provenance='host arithmetic recomputed from hash-verified saved predictions; model/evaluator not reexecuted',confirmation=False))
  except (ValueError,TypeError,KeyError,IndexError):warnings.append('Saved host evaluation inputs invalid; not recomputed')
 return rows


def _design(plan):
 req=plan.get('request',{})
 if 'request_json' in plan:
  try:req=json.loads(plan['request_json'])
  except (ValueError,TypeError):req={}
 if not isinstance(req,dict):req={}
 value=req.get('research_design',{})
 design=value if isinstance(value,dict) else {}
 advisories=[]
 for k in ['stage','question','alternatives','decision_if_supported','decision_if_contradicted','inconclusive_if']:
  if not design.get(k):advisories.append('Prospective research_design.'+k+' unavailable; explain in next planning turn, not a dispatch gate')
 if design.get('stage')=='confirmation':advisories.append('Planning label does not authorize confirmation; existing confirmation policy remains unchanged')
 return design,advisories


def build(root,store,history):
 """Derive a full retrievable view; observations never inherit model verdicts."""
 root=Path(root).resolve();programs={r['id']:json.loads(r['value']) for r in store.db.execute('SELECT id,value FROM open_programs ORDER BY rowid')}
 proposals=[]
 for p in sorted((root/'research_records/proposals').glob('*.json')):
  v=records.unseal(p);plan=v.get('raw_plan',{});notes=v.get('research_log',{});design,advice=_design(plan)
  outcomes=[dict(source=str(x.relative_to(root)),value=records.unseal(x)) for x in sorted((root/'research_records/outcomes'/p.stem).glob('*.json'))]
  proposals.append(dict(experiment_id=v['experiment_id'],job_id=v.get('job_id'),program=plan.get('program'),action=plan.get('action'),parent_experiment_ids=v.get('parent_experiment_ids',[]),recorded_at=v.get('recorded_at'),timing=v.get('timing'),source=str(p.relative_to(root)),prior_observations=notes.get('prior_observations',[]),predictions=notes.get('predictions',[]),interpretation_criteria=notes.get('interpretation_criteria'),design=design,advisories=advice,outcomes=outcomes))
 experiments=[];repairs=[];decision_jobs={}
 for row in store.db.execute('SELECT * FROM open_jobs ORDER BY rowid'):
  job=dict(row);decision_jobs[job['id']]=job;warnings=[];result=json.loads(job['result'] or '{}');claims=result.get('untrusted_claims') or {}
  returned=_artifact(root,job['id'],'RETURN.json',warnings)
  report=_artifact(root,job['id'],'report.json',warnings)
  switch=_artifact(root,job['id'],'longitudinal_switching.json',warnings)
  updates=reported_updates(returned if returned is not None else claims)
  if any('hash mismatch' in w for w in warnings):updates=reported_updates({})
  request=json.loads(job['request']);design,advice=_design(request)
  params=request.get('request',{})
  params={k:v for k,v in params.items() if k not in ['research_design','provided_training_data','inputs']} if isinstance(params,dict) else {}
  kind='evaluation' if job['mode']=='evaluate' else updates['kind']
  try:arms=_losses(report or returned or {});switches=_switching(switch or {})
  except (TypeError,ValueError,AttributeError,KeyError,OverflowError,RecursionError):
   arms={};switches=[];warnings.append('malformed auxiliary measurement schema; not summarized, use saved evidence')
  measurement=report or returned or {}
  obs=dict(provenance='arithmetic over program-reported artifacts; not independent replication',arms=arms,switching=switches,host_evaluation=_host_scores(root,job['id'],warnings),reported_scalar_metrics={k:v for k,v in measurement.items() if _number(v) or type(v) is bool},training_boundary_changes=_training_boundaries(measurement))
  exp=dict(job_id=job['id'],program=job['program'],mode=job['mode'],parent=job['parent'],status=job['status'],kind=kind,updates=updates,request_source='open_jobs.request',artifacts='open_attempts/'+job['id']+'/artifacts',manifest='open_attempts/'+job['id']+'/ARTIFACTS.json',proposal_ids=[p['experiment_id'] for p in proposals if p['job_id']==job['id']],design=design,observations=obs,scientific_verdict='unassessed',warnings=warnings,advisories=advice)
  exp['execution_error']=result.get('untrusted_log_tails') or result.get('error') if job['status']=='failed' else None
  exp['request_parameters']=params
  exp['hypothesis']=programs.get(job['program'],{}).get('hypothesis')
  exp['alternative']=programs.get(job['program'],{}).get('alternative')
  experiments.append(exp)
  if job['status'] in ['failed','unknown','running']:
   repairs.append(dict(job_id=job['id'],program=job['program'],error=exp.get('execution_error'),category='engineering_failure' if job['status']=='failed' else 'unresolved_execution',status=job['status'],evidence=exp['artifacts'],automatic_retry=False,scientific_implication='does not falsify the hypothesis',usage_or_cleanup_hold_must_be_reconciled=job['status'] in ['unknown','running']))
 interpretations=[]
 for entry in history:
  for result in entry.get('results',[]):
   if result.get('action')=='analyze':
    review=result.get('review',{});interpretations.append(dict(round=entry.get('round'),program=result.get('program'),evidence_id=result.get('evidence_id'),source='open_rounds/%s/RESULT.json'%entry.get('round'),assessment=_text(review.get('assessment','')),uncertainties=_text(review.get('uncertainties','')),next_test=_text(review.get('next_test','')),status='model interpretation',review_reused=bool(result.get('review_reused'))))
   elif result.get('status') in ['invalid_plan','metered_output_unavailable']:
    repairs.append(dict(round=entry.get('round'),experiment_id=result.get('experiment_id'),category='planning_or_implementation_failure',error=_text(result.get('error','')),automatic_retry=False,scientific_implication='does not falsify the hypothesis',source='open_rounds/%s/RESULT.json'%entry.get('round')))
 # Existing sealed assessments remain interpretations linked to original records.
 assessments=[]
 for p in sorted((root/'research_records/interpretations').rglob('*.json')):
  assessments.append(dict(source=str(p.relative_to(root)),value=records.unseal(p),status='model interpretation'))
 for repair in repairs:
  linked=[e for e in experiments if e['design'].get('repair_of') in [repair.get('job_id'),repair.get('experiment_id')] and e['design'].get('repair_of')]
  repair['followup_jobs']=[dict(job_id=e['job_id'],status=e['status']) for e in linked]
  repair['resolution']='followup_completed_runtime_only' if any(e['status']=='completed' for e in linked) else 'unresolved_or_no_linked_followup'
 board=dict(version=VERSION,programs=[dict(id=k,hypothesis=v['hypothesis'],alternative=v['alternative']) for k,v in programs.items()],proposals=proposals,experiments=experiments,interpretations=interpretations,assessments=assessments,repairs=repairs,counts=dict(executions_by_status=dict(Counter(e['status'] for e in experiments)),completed_by_kind=dict(Counter(e['kind'] for e in experiments if e['status']=='completed'))),confirmation_authorized=False,full_target_status='unassessed',notice='Derived index, not a new authority or candidate archive. Predictions, observations and interpretations remain separate. No automatic promotion, retry, new threshold or dispatch requirement.')
 from experiments.lab_tools_v1.science import project
 board['scientific_decisions']=project(root,board,decision_jobs)
 return board


def context(board,max_experiments=8):
 """Prioritize measured outcomes; long planning prose cannot evict all evidence."""
 def text(v,n=300):return str(v)[:n]
 def smallmap(v):
  if not isinstance(v,dict):return {}
  return {str(k)[:80]:x if type(x) in (int,float,bool) or x is None else text(x,120) for k,x in list(v.items())[:16]}
 experiments=[]
 primary=[e for e in board['experiments'] if e.get('mode')!='evaluate']
 candidates=primary or board['experiments']
 for original in candidates[-max_experiments:] if max_experiments else []:
  e={k:original.get(k) for k in ['job_id','program','mode','parent','status','kind','updates','artifacts','manifest','scientific_verdict','warnings','execution_error']}
  e['request_parameters']=smallmap(original.get('request_parameters',{}))
  e['hypothesis']=text(original.get('hypothesis',''));e['alternative']=text(original.get('alternative',''))
  obs=original['observations'];arms={}
  for name,a in list(obs['arms'].items())[:4]:
   segments=a['segments'];groups={}
   for row in segments:groups.setdefault(row.get('active_context','unknown'),[]).append(row)
   summaries={}
   for label,rows in groups.items():
    summaries[label]=dict(n=len(rows),mean_active_gain=sum(x['active_gain'] for x in rows)/len(rows),mean_inactive_gain=sum(x['inactive_gain'] for x in rows)/len(rows),min_active_minus_inactive_gain=min(x['active_minus_inactive_gain'] for x in rows),nonpositive_selectivity_blocks=sum(x['active_minus_inactive_gain']<=0 for x in rows))
   # Uniformly spaced preview, never selected for favorable signs or effects.
   indices=sorted({round(i*(len(segments)-1)/5) for i in range(6)}) if len(segments)>6 else list(range(len(segments)))
   arms[name]=dict(initial_losses=smallmap(a['initial_losses']),final_losses=smallmap(a['final_losses']),loss_gains=smallmap(a['loss_gains']),initial_parameter_sha256=a.get('initial_parameter_sha256'),completed_updates=a.get('completed_updates'),segment_summary_by_active_context=summaries,segments=[segments[i] for i in indices],omitted_segments=len(segments)-len(indices),scope=text(a.get('scope',''),220))
  switches=obs['switching'];e['observations']=dict(provenance=obs['provenance'],arms=arms,switching=switches[-2:],omitted_switch_boundaries=max(0,len(switches)-2),host_evaluation=obs.get('host_evaluation'),reported_scalar_metrics=smallmap(obs.get('reported_scalar_metrics',{})),training_boundary_changes=dict(list(obs.get('training_boundary_changes',{}).items())[:8]))
  experiments.append(e)
 proposals=[]
 for p in board['proposals'][-4:]:
  proposals.append(dict(experiment_id=p['experiment_id'],job_id=p['job_id'],source=p['source'],recorded_at=p['recorded_at'],timing=p['timing'],predictions=[{k:text(v,220) for k,v in x.items()} for x in p['predictions'][:2] if isinstance(x,dict)],interpretation_criteria=text(p.get('interpretation_criteria',''),220),outcomes=[dict(source=x['source'],status=x['value'].get('status')) for x in p['outcomes']],advisories=p['advisories'][:2]))
 interpretations=[{k:text(v,650 if k=='assessment' else 300) if isinstance(v,str) else v for k,v in x.items()} for x in board['interpretations'][-2:]]
 index=[{k:e[k] for k in ['job_id','program','kind','status','parent']} for e in board['experiments']]
 v=dict(version=VERSION,counts=board['counts'],experiments=experiments,omitted_experiments=len(board['experiments'])-len(experiments),experiment_index=index[-80:],omitted_index_entries=max(0,len(index)-80),proposals=proposals,interpretations=interpretations,assessments=[dict(source=x['source'],status=x['status']) for x in board['assessments'][-4:]],repairs=board['repairs'][-4:],confirmation_authorized=False,notice=board['notice'])
 for key in ['proposals','interpretations','assessments','repairs']:v['omitted_'+key]=len(board[key])-len(v[key])
 for key in ['proposals','interpretations','assessments','repairs','experiment_index']:
  while len(json.dumps(v,ensure_ascii=False).encode())>24000 and v[key]:
   v[key].pop(0);v['omitted_'+('index_entries' if key=='experiment_index' else key)]=len(index if key=='experiment_index' else board[key])-len(v[key])
 # Measured bodies are last to shrink; keep at least the newest execution visible.
 while len(json.dumps(v,ensure_ascii=False).encode())>24000 and len(v['experiments'])>1:
  v['experiments'].pop(0);v['omitted_experiments']=len(board['experiments'])-len(v['experiments'])
 decisions=board.get('scientific_decisions',{});contradictions=decisions.get('contradictions',[])
 v['scientific_decisions']=dict(version=decisions.get('version'),hypotheses=decisions.get('hypotheses',[])[-8:],omitted_hypotheses=max(0,len(decisions.get('hypotheses',[]))-8),contradictions=contradictions[-4:],omitted_contradictions=max(0,len(contradictions)-4),prediction_count=len(decisions.get('predictions',[])),instruction='Earlier contradictions remain in the full board. Compare predictions with results and retain prior evidence when revising. Numerical agreement is not a mechanism verdict.')
 return v


def save(root,board,number):
 # Existing content-addressed immutable snapshots reuse unchanged cards.
 index={k:v for k,v in board.items() if not isinstance(v,list)}
 for key,values in board.items():
  if isinstance(values,list):
   refs=[]
   for v in values:
    kind='research_cycle_'+key;card=records.base(root)/'snapshots'/kind/(digest(v)+'.json')
    if card.exists():
     if records.unseal(card)!=v:raise ValueError('Decision memory card changed')
     refs.append(records.reference(root,card))
    else:refs.append(records.snapshot(root,kind,v))
   index[key]=refs
 path=Path(root)/'research_cycle/rounds'/('%06d.json'%number);records.seal(path,index)
 write(Path(root)/'EVIDENCE_BOARD.json',dict(version=VERSION,round=number,source=str(path.relative_to(root)),sha256=sha(path),counts=board['counts']))
 return path


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
 root=Path(a.run).resolve();dest=Path(a.destination).resolve()
 if dest.is_relative_to(root):p.error('Read-only export destination must be outside campaign')
 db=sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
 class View:pass
 store=View();store.db=db
 try:
  db.execute('BEGIN');row=db.execute("SELECT value FROM meta WHERE key='open_history'").fetchone();board=build(root,store,json.loads(row[0]) if row else [])
 finally:db.close()
 dest.mkdir(parents=True,exist_ok=False);records.seal(dest/'EVIDENCE_BOARD.json',board);write(dest/'CONTEXT.json',context(board),True)
 print(json.dumps(dict(destination=str(dest),counts=board['counts'],model_calls=0,numerical_executions=0,ledger='read-only')))

GUIDANCE='''CUMULATIVE RESEARCH CYCLE: Read evidence_board before proposing another review. It links competing hypotheses, sealed prospective predictions, saved numerical observations, interpretations and repair work. Older experiments remain in experiment_index and the full immutable snapshot; do not treat absence from a preview as absence of evidence. Program-reported arithmetic is not an independently verified scientific result. Distinct initial hashes help identify independent seeds; repeats of the same hash are reproducibility checks, not independent replication.
For selected experiments, put research_design in request_json: {stage: interface_check|pilot|development|replication|confirmation, question: text, alternatives: [{explanation: text, prediction: metric + directional pattern}], decision_if_supported: text, decision_if_contradicted: text, inconclusive_if: text, advance_rationale: text, repair_of: experiment/job ID or null}. Copy specific competing metric predictions into research_log before dispatch so they are sealed. Missing fields are planning advice, never a halt or a reason for another mandatory review. Distinguish plausible prediction from independently measured evidence.
Prefer the smallest informative pilot, then broader development or independent replication if warranted; give advance_rationale when skipping stages. An interface_check is a restricted numerical job using the existing sandbox, not permission to execute generated code on the host. Exercise dispatch keys, exact parent checkpoint loading and output schema before longer training. Full and confirmation labels never grant confirmation authority or alter owner objectives, activation scope, evaluator, budget or deadline.
Engineering errors create local repair work and do not contradict a scientific hypothesis. Reference the failed job in repair_of, preserve its records, repair one coherent issue, and let PI select a newly identified bounded test or a different branch. Never replay an unknown/failed call, clear an accounting hold, or bypass existing isolation. Reuse working checkpoints and code branches. Record unresolved questions and how the next result changes a decision; do not optimize round/job counts. Explanations and experimental methods remain open-ended.'''

if __name__=='__main__':main()

from experiments.lab_tools_v1.science import GUIDANCE as SCIENTIFIC_DECISION_GUIDANCE
GUIDANCE+='\n'+SCIENTIFIC_DECISION_GUIDANCE
