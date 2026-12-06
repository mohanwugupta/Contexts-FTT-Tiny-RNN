"""Cumulative decisions over existing records. Read-only, no automatic verdicts."""
import itertools,json,math
from pathlib import Path
from research_search.common import read,sha
from experiments.cloud_open_research_v1 import records
from . import api

METRICS={'mean_absolute_boundary','mean_signed_boundary','early_absolute_boundary','late_absolute_boundary','mean_active_gain','mean_inactive_gain'}
SELECTORS={'trial_id','condition','seed','initial_parameter_sha256','reset_policy','config_id','configuration_id'}
GUIDANCE='''SCIENTIFIC DECISION TABLE: Use existing request_json.research_design.forecasts for optional checkable predictions: [{hypothesis_id: explicit stable ID, metric: mean_absolute_boundary|mean_signed_boundary|early_absolute_boundary|late_absolute_boundary|mean_active_gain|mean_inactive_gain, unit: CE, selector: {condition: alternating_A, seed: 0}, expected: [lower,upper], aggregate: mean (only if intentionally pooling selected rows), reference_job: optional saved baseline ID for a signed difference}]. Record hypotheses:[{id,description,revises:[prior IDs]}] in research_design. Distinct explanations may share the same experiment. Predict before dispatch; do not retrofit observed outcomes into forecasts. Existing prose predictions remain valid but are not automatically numerical. Compare outcomes with predictions and earlier contradictory evidence in normal PI/critic turns; numerical agreement does not establish mechanism. Forecast overlap is design advice, not a stop rule. No hypothesis count, significance, or success gate is added.'''

def finite(x):return type(x) in (int,float) and math.isfinite(x)

def forecast_error(p):
 if not isinstance(p,dict):return 'Forecast must be an object'
 if not isinstance(p.get('hypothesis_id'),str) or not p['hypothesis_id']:return 'Explicit hypothesis_id missing'
 if p.get('metric') not in METRICS or p.get('unit')!='CE':return 'Unsupported metric/unit; retain prose, do not reinterpret it'
 r=p.get('expected');s=p.get('selector',{})
 if not isinstance(r,list) or len(r)!=2 or not all(finite(x) for x in r) or r[0]>r[1]:return 'Finite ordered expected interval required'
 if not isinstance(s,dict) or set(s)-SELECTORS:return 'Unsupported selector'
 if p.get('aggregate') not in (None,'mean'):return 'Unsupported aggregation'
 return None

def design(spec):
 forecasts=spec.get('forecasts',spec.get('predictions',[]));valid=[];warnings=[]
 if not isinstance(forecasts,list):warnings.append(dict(reason='Forecast list unavailable or malformed; retained as advice',original=forecasts));forecasts=[]
 for i,p in enumerate(forecasts):
  error=forecast_error(p)
  if error:warnings.append(dict(index=i,reason=error,original=p))
  else:valid.append(p)
 comparisons=[]
 for a,b in itertools.combinations(valid,2):
  if a['hypothesis_id']==b['hypothesis_id'] or any(a.get(k)!=b.get(k) for k in ['metric','unit','selector','aggregate','reference_job']):continue
  overlap=max(a['expected'][0],b['expected'][0])<=min(a['expected'][1],b['expected'][1])
  comparisons.append(dict(hypotheses=[a['hypothesis_id'],b['hypothesis_id']],metric=a['metric'],selector=a.get('selector',{}),overlap=overlap,gap=max(0,max(a['expected'][0],b['expected'][0])-min(a['expected'][1],b['expected'][1])),interpretation='Ranges overlap: this forecast may not distinguish accounts' if overlap else 'Ranges differ; noise, feasible intervention and uncertainty still require assessment'))
 return dict(version='discriminating-design-v1',comparisons=comparisons,warnings=warnings,block_dispatch=False,simulation_performed=False,notice='Declared predictions only. Disjoint ranges are not evidence of statistical power or an automatic reason to run.')

def measure(p,rows):
 chosen=[r for r in rows if all(r.get(k)==v for k,v in p.get('selector',{}).items())]
 if not chosen:return dict(status='missing',value=None,rows=0)
 if len(chosen)>1 and p.get('aggregate')!='mean':return dict(status='ambiguous',value=None,rows=len(chosen))
 values=[r.get(p['metric']) for r in chosen]
 if not all(finite(v) for v in values):return dict(status='missing',value=None,rows=len(chosen))
 return dict(status='available',value=sum(values)/len(values),rows=len(chosen),trial_ids=[r['trial_id'] for r in chosen],aggregation=p.get('aggregate'),independence='Not inferred from rows; repeated initialization hashes are not new replicates')

def check(p,rows,baseline=None):
 error=forecast_error(p)
 if error:return dict(status='uncheckable',reason=error,prediction=p)
 observed=measure(p,rows)
 if p.get('reference_job'):
  ref=measure(p,baseline or [])
  if ref['status']!='available':return dict(status='missing_reference',prediction=p,observation=observed,reference=ref)
  if observed['status']=='available':observed=dict(observed,value=observed['value']-ref['value'],reference=ref,quantity='current minus reference')
 if observed['status']!='available':return dict(status=observed['status'],prediction=p,observation=observed)
 v=observed['value'];lo,hi=p['expected'];inside=lo<=v<=hi
 return dict(status='within_declared_range' if inside else 'outside_declared_range',prediction=p,observation=observed,distance_to_range=max(lo-v,v-hi,0),scientific_verdict='unassessed',notice='Agreement/disagreement with declared numerical prediction, not mechanism support/falsification')

def _safe(root,relative):
 p=root/relative
 if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):raise ValueError('Escaped saved evidence')
 return p

def cached_rows(root,jid,job):
 """Reuse hash-bound host audit; no repeated trace rescoring in role context."""
 record=(job.get('result') or {}).get('human_protocol_audit',{})
 if not record.get('source') or not record.get('sha256'):return []
 p=_safe(root,record['source'])
 if sha(p)!=record['sha256']:raise ValueError('Saved host protocol audit changed')
 value=read(p)
 if not value.get('trials'):return []
 manifest=_safe(root,'open_attempts/'+jid+'/ARTIFACTS.json')
 expected=(job.get('result') or {}).get('artifact_manifest_sha256')
 if not expected or sha(manifest)!=expected:raise ValueError('Host audit artifact manifest identity unavailable/changed')
 if read(manifest).get('human_sequence_trace.json')!=value.get('trace_sha256'):raise ValueError('Host audit trace lineage changed')
 return api.trial_summaries(dict(trials=value['trials'],raw_trial_metadata=value.get('raw_trial_metadata',{})))

def project(root,board,jobs=None):
 root=Path(root).resolve();programs={p['id']:p for p in board['programs']};hypotheses={};experiments={e['job_id']:e for e in board['experiments']};proposals=[];warnings=[];rows={}
 if jobs is None:
  with api.database(root) as db:jobs={r['id']:dict(r) for r in db.execute('select id,result from open_jobs')}
 for jid,j in jobs.items():
  j=dict(j);j['result']=json.loads(j['result'] or '{}') if isinstance(j.get('result'),str) or j.get('result') is None else j['result']
  try:rows[jid]=cached_rows(root,jid,j)
  except (ValueError,OSError,KeyError) as e:rows[jid]=[];warnings.append(dict(job_id=jid,error=str(e)))
 for p in board['proposals']:
  proposals.append(dict(experiment_id=p['experiment_id'],job_id=p.get('job_id'),program=p.get('program'),timing=p['timing'],design=p['design'],legacy_predictions=p['predictions'],source=p['source']))
 for p in sorted((root/'research_records/lab_experiments_v1').glob('*.json')):
  r=records.unseal(p);spec=r.get('prospective') or {};proposals.append(dict(experiment_id=p.stem,job_id=p.stem,program=r['plan']['program'],timing=r.get('timing','unverified'),design=spec,legacy_predictions=spec.get('predictions',[]),source=str(p.relative_to(root))))
 cells=[]
 for pid,p in programs.items():hypotheses['program:'+pid]=dict(id='program:'+pid,description=p['hypothesis'],alternative=p['alternative'],revises=[],provenance='registered program explanation; separate program revisions remain separate')
 for p in proposals:
  d=p['design']
  for h in d.get('hypotheses',[]) if isinstance(d.get('hypotheses'),list) else []:
   if not isinstance(h,dict) or not isinstance(h.get('id'),str):continue
   old=hypotheses.get(h['id'])
   if old and old.get('description')!=h.get('description'):warnings.append(dict(hypothesis_id=h['id'],error='Description changed under same ID; use a new revision'))
   else:hypotheses[h['id']]=dict(h,source=p['source'])
  forecasts=d.get('forecasts',[])
  for prediction in forecasts if isinstance(forecasts,list) else []:
   jid=prediction.get('job_id',p['job_id']) if isinstance(prediction,dict) else p['job_id']
   result=check(prediction,rows.get(jid,[]),rows.get(prediction.get('reference_job'),[]) if isinstance(prediction,dict) else [])
   if isinstance(prediction,dict) and prediction.get('hypothesis_id'):hypotheses.setdefault(prediction['hypothesis_id'],dict(id=prediction['hypothesis_id'],description=None,source=p['source'],warning='Description not supplied'))
   cells.append(dict(hypothesis_id=prediction.get('hypothesis_id') if isinstance(prediction,dict) else None,experiment_id=p['experiment_id'],job_id=jid,prediction_timing=p['timing'],prospective=p['timing']=='prospective' and jid==p['job_id'],source=p['source'],comparison=result))
  if not forecasts:
   cells.append(dict(hypothesis_id='program:'+str(p['program']),experiment_id=p['experiment_id'],job_id=p['job_id'],prediction_timing=p['timing'],prospective=p['timing']=='prospective',source=p['source'],comparison=dict(status='text_only_or_missing_prediction',original=p['legacy_predictions'],scientific_verdict='unassessed')))
 # Include every hypothesis/experiment pair, explicitly marking untested cells.
 matrix=[];judgments=board.get('assessments',[])
 for hid in hypotheses:
  for jid,e in experiments.items():
   forecasts=[c for c in cells if c['hypothesis_id']==hid and c['job_id']==jid]
   assessments=[a for a in judgments if a['value'].get('experiment_id') in e.get('proposal_ids',[])]
   matrix.append(dict(hypothesis_id=hid,job_id=jid,execution_status=e['status'],predictions=forecasts,status='predicted' if forecasts else 'not_tested',agent_assessments=assessments,scientific_verdict='unassessed' if not assessments else 'see saved agent judgments'))
 return dict(version='scientific-decisions-v1',hypotheses=list(hypotheses.values()),predictions=cells,matrix=matrix,contradictions=[c for c in cells if c['comparison']['status']=='outside_declared_range'],design_advice=[dict(experiment_id=p['experiment_id'],advice=design(p['design'])) for p in proposals],warnings=warnings,source_scope=str(root),block_dispatch=False,notice='Complete within-cohort table. Retrospective/backfilled predictions are labeled; no automatic theory winner, promotion, dispatch or mechanism claim.')

def build(root):
 from experiments.cloud_open_research_v1 import research_cycle
 class View:pass
 with api.database(root) as db:
  db.execute('BEGIN');v=View();v.db=db
  r=db.execute("select value from meta where key='open_history'").fetchone();board=research_cycle.build(root,v,json.loads(r[0]) if r else [])
 return board['scientific_decisions']

def export(root,destination):
 out=api.output_directory(destination,[root]);data=build(root);entry=api.export(out/'DECISIONS.json',data)
 text=['# Cumulative hypothesis / experiment table','','Numerical agreement is separate from scientific interpretation. All earlier contradictions remain in DECISIONS.json.','', '| Hypothesis | Job | Execution | Prediction status |','|---|---|---|---|']
 for r in data['matrix']:text.append('| '+str(r['hypothesis_id']).replace('|','\\|')+' | '+r['job_id']+' | '+r['execution_status']+' | '+(', '.join(c['comparison']['status'] for c in r['predictions']) or 'not tested')+' |')
 path=out/'REPORT.md'
 payload='\n'.join(text)+'\n'
 if path.exists() and path.read_text()!=payload:raise ValueError('Existing derived report differs')
 path.write_text(payload)
 return dict(export=entry,report=str(path),hypotheses=len(data['hypotheses']),matrix_cells=len(data['matrix']),contradictions=len(data['contradictions']),numerical_forecast_checks=sum(c['comparison']['status'] in ['within_declared_range','outside_declared_range'] for c in data['predictions']),text_only_predictions=sum(c['comparison']['status']=='text_only_or_missing_prediction' for c in data['predictions']),model_calls=0,numerical_jobs=0)


def revision(root,before,after,keys,destination):
 out=api.output_directory(destination,[root]);comparison=api.compare(root,before,root,after,keys=keys);board=build(root)
 value=dict(schema='candidate-revision-v1',comparison=comparison,earlier_contradictions=board['contradictions'],hypotheses=board['hypotheses'],tradeoffs='Report improvements and regressions across the fixed evidence set; missing cells are not wins. Prior observations are development evidence, not untouched confirmation.',automatic_promotion=False,scientific_verdict='unassessed')
 entry=api.export(out/'REVISION.json',value)
 return dict(export=entry,matched=len(comparison['matched']),ambiguous=len(comparison['ambiguous']),retained_contradictions=len(board['contradictions']),automatic_promotion=False)
