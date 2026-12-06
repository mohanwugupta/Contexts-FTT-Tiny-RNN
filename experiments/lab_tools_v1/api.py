"""Stable lab operations; saved-data commands never dispatch models or change ledgers."""
import json,math,os,sqlite3,time,uuid
from collections import defaultdict
from pathlib import Path
from research_search.common import read,write,sha,identifier
from experiments.cloud_open_research_v1 import engine
from experiments.cloud_open_research_v1.contract import digest,validate_plan,validate_program


def database(root):
 root=Path(root).resolve();db=sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row;db.execute('pragma query_only=ON');return db


def job(root,jid):
 identifier(jid)
 with database(root) as db:row=db.execute('select * from open_jobs where id=?',(jid,)).fetchone()
 if row is None:raise ValueError('Unknown saved job')
 value=dict(row)
 for k in ['request','result']:value[k]=json.loads(value[k]) if value[k] else None
 return value


def source_identity(root,jid):
 folder=engine.artifacts(root,jid);return folder,read(folder.parent/'ARTIFACTS.json')


def status(root):
 from experiments.cloud_open_research_v1.status import project
 return project(root)


def logs(root,jid,offset=0,length=64000):
 if type(offset) is not int or offset<0 or type(length) is not int or length<=0:raise ValueError('Positive length and nonnegative offset required')
 folder,manifest=source_identity(root,jid);streams={}
 for name in ['STDOUT.log','STDERR.log']:
  if name not in manifest:continue
  path=folder/name
  with path.open('rb') as f:f.seek(offset);raw=f.read(length)
  stop=offset+len(raw);streams[name]=dict(content=raw.decode('utf-8',errors='replace'),offset=offset,next_offset=stop if stop<path.stat().st_size else None,bytes=path.stat().st_size,sha256=manifest[name],full_path=str(path))
 return dict(job_id=jid,streams=streams,missing=[n for n in ['STDOUT.log','STDERR.log'] if n not in streams],notice='Experiment logs only; authentication and private worker logs are never exposed.')


def observations(root,jid):
 from experiments.srn_human_matched_v1.protocol import score_trace
 root=Path(root).resolve();j=job(root,jid);d=read(root/'definition.json');name=d.get('human_protocol_file')
 folder=root/'open_attempts'/jid/'artifacts'
 if not (folder.parent/'ARTIFACTS.json').exists() and j['status']!='completed':
  return dict(schema='lab-observations-v1',job_id=jid,program=j['program'],mode=j['mode'],execution_status=j['status'],availability='unavailable',missing=['Execution has no published artifact manifest'],trials=[],raw_trial_metadata={},source=dict(root=str(root),manifest_sha256=None,artifacts={}),measurements_provenance='No measurements published; failure is not a zero behavioral effect')
 folder,manifest=source_identity(root,jid)
 base=dict(schema='lab-observations-v1',job_id=jid,execution_status=j['status'],program=j['program'],mode=j['mode'],source=dict(root=str(root),manifest_sha256=sha(folder.parent/'ARTIFACTS.json'),artifacts=manifest),measurements_provenance='Saved program-emitted probabilities; CE and boundaries independently recomputed. Optimizer/probe timing and scientific mechanism remain unverified.')
 if not name or 'human_sequence_trace.json' not in manifest:return dict(base,availability='unavailable',missing=['Human protocol or sequence trace not supplied'],trials=[],raw_trial_metadata={})
 protocol_path=root/name
 if protocol_path.is_symlink() or not protocol_path.resolve().is_relative_to(root):raise ValueError('Unsafe protocol path')
 expected=d.get('human_protocol_sha256')
 if expected and sha(protocol_path)!=expected:raise ValueError('Pinned human protocol changed')
 trace=read(folder/'human_sequence_trace.json');audit=score_trace(trace,read(protocol_path))
 metadata={}
 for item in trace.get('trials',[]):
  if isinstance(item,dict) and isinstance(item.get('trial_id'),str):metadata[item['trial_id']]={k:item.get(k) for k in ['config_id','setting_index','configuration_id','configuration','seed','condition','initial_parameter_sha256','reset_policy']}
 return dict(base,availability='available',protocol_sha256=sha(protocol_path),protocol_pin_verified=True if expected else None,audit_status=audit['status'],errors=audit.get('errors',[]),trials=audit['trials'],raw_trial_metadata=metadata)


def average(values):
 values=[v for v in values if type(v) in [int,float] and math.isfinite(v)];return sum(values)/len(values) if values else None


def trial_summaries(data):
 result=[]
 for t in data['trials']:
  boundaries=t['boundaries'];gains=t['block_learning'];meta=data['raw_trial_metadata'].get(t['trial_id'],{})
  active=[];inactive=[]
  for row in gains:
   c=row['active_context']
   if c in ['A','B']:active.append(row['gains'][c]);inactive.append(row['gains']['B' if c=='A' else 'A'])
  result.append(dict(meta,trial_id=t['trial_id'],seed=t['seed'],condition=t['condition'],initial_parameter_sha256=t['initial_parameter_sha256'],reset_policy=t['reset_policy'],schedule_complete=t['schedule_complete'],sequence_rows=len(t['analyzed_sequences']),boundary_rows=len(boundaries),mean_absolute_boundary=average(x['absolute'] for x in boundaries),mean_signed_boundary=average(x['signed'] for x in boundaries),early_absolute_boundary=average(x['absolute'] for x in boundaries if x['block']<=5),late_absolute_boundary=average(x['absolute'] for x in boundaries if x['block']>=6),mean_active_gain=average(active),mean_inactive_gain=average(inactive),probe_coverage=t['probe_coverage'],errors=t['errors'],probe_errors=t['probe_errors']))
 return result


def verify(root,jid):
 from .verification import saved_checks
 data=observations(root,jid);summaries=trial_summaries(data);complete=sum(t['schedule_complete'] for t in summaries)
 return dict(schema='lab-verification-v1',job_id=jid,source=data['source'],prediction_diagnostics=saved_checks(root,jid),validity=dict(execution_status=data['execution_status'],measurements=data['availability'],protocol_pin_verified=data.get('protocol_pin_verified'),schedule_complete=complete,incomplete=len(summaries)-complete),behavior=dict(trials=len(summaries),trial_summaries=summaries,primary_metric='mean(abs(CE incoming seq2 - previous seq10)); abs before averaging',early_window='incoming blocks2-5',late_window='incoming blocks6-10',signed_gains_preserved=True),interpretation=dict(full_behavioral_target_verified=False,mechanism='unresolved',RT_fit=False,notice='Protocol coverage and CE arithmetic are not scientific success or proof of representations.'),missing=data.get('missing',[])+data.get('errors',[]),provenance=data['measurements_provenance'])


def output_directory(destination,roots):
 target=Path(destination).resolve()
 if any(target.is_relative_to(Path(root).resolve()) for root in roots):raise ValueError('Derived exports must be outside scientific run roots')
 target.mkdir(parents=True,exist_ok=True);return target


def export(path,value):
 payload=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 if path.exists():
  if path.read_bytes()!=payload:raise ValueError('Existing derived export differs; choose a new output directory')
 else:path.write_bytes(payload)
 return dict(path=str(path),sha256=sha(path))


def results(root,jid,destination=None):
 data=observations(root,jid);value=dict(job=job(root,jid),source=data['source'],availability=data['availability'],trial_count=len(data['trials']),measurements_provenance=data['measurements_provenance'])
 if destination:
  out=output_directory(destination,[root]);value['exports']=dict(observations=export(out/'observations.json',data),verification=export(out/'verification.json',verify(root,jid)))
 return value


def compare(left_root,left_job,right_root,right_job,*,keys):
 if not isinstance(keys,list) or not keys or any(not isinstance(k,str) for k in keys):raise ValueError('Explicit nonempty matching keys required')
 left=verify(left_root,left_job);right=verify(right_root,right_job)
 def index(rows):
  grouped=defaultdict(list);missing=[]
  for r in rows:
   if any(r.get(k) is None for k in keys):missing.append(r);continue
   grouped[tuple(digest(r[k]) for k in keys)].append(r)
  return grouped,missing
 a,ma=index(left['behavior']['trial_summaries']);b,mb=index(right['behavior']['trial_summaries']);matched=[];ambiguous=[];ua=[];ub=[]
 metrics=['mean_absolute_boundary','mean_signed_boundary','early_absolute_boundary','late_absolute_boundary','mean_active_gain','mean_inactive_gain']
 for key in sorted(set(a)|set(b)):
  av,bv=a.get(key,[]),b.get(key,[])
  if len(av)>1 or len(bv)>1:ambiguous.append(dict(key_hashes=key,left=av,right=bv));continue
  if not av:ub+=bv;continue
  if not bv:ua+=av;continue
  x,y=av[0],bv[0];differences={k:y[k]-x[k] if x[k] is not None and y[k] is not None else None for k in metrics}
  matched.append(dict(key={k:x[k] for k in keys},left=x,right=y,right_minus_left=differences))
 return dict(schema='lab-comparison-v1',sources=[left['source'],right['source']],matching_keys=keys,matched=matched,unmatched_left=ua,unmatched_right=ub,ambiguous=ambiguous,missing_keys_left=ma,missing_keys_right=mb,interpretation='Descriptive matched differences, not independent lab replicates or causal proof. Explicit keys are caller-selected; matching labels alone cannot verify effective configurations.')


def report(root,jobs,destination):
 import matplotlib
 matplotlib.use('Agg')
 from matplotlib import pyplot as plt
 root=Path(root).resolve();out=output_directory(destination,[root]);all_data=[observations(root,jid) for jid in jobs];checks=[verify(root,jid) for jid in jobs];exports={}
 for jid,data,v in zip(jobs,all_data,checks):exports[jid]=dict(observations=export(out/(jid+'-observations.json'),data),verification=export(out/(jid+'-verification.json'),v))
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 try:
  for jid,data in zip(jobs,all_data):
   for t in data['trials']:
    means=[]
    for b in range(1,11):means.append(average(s['loss'] for s in t['analyzed_sequences'] if s['block']==b))
    label=jid[:12]+':'+t['trial_id'];axes[0].plot(range(1,11),means,label=label,alpha=.7)
    axes[1].plot([b['block'] for b in t['boundaries']],[b['absolute'] for b in t['boundaries']],alpha=.7)
  axes[0].set(xlabel='Block',ylabel='CE, sequences2-10',title='Saved learning trajectories')
  axes[1].set(xlabel='Incoming block',ylabel='Absolute CE transition',title='Individual absolute boundaries')
  if sum(len(d['trials']) for d in all_data)<=10:axes[0].legend(fontsize=6)
  fig.tight_layout();figure=out/'behavior.png';fig.savefig(figure)
 finally:plt.close(fig)
 lines=['# Saved-evidence lab report','', 'CE is a predictive-performance analogue, not measured human RT. Absolute values are taken before averaging. Signed changes and gains remain in the JSON exports.','', '| Job | Trials | Complete schedules | Measurement availability |','|---|---:|---:|---|']
 for jid,v in zip(jobs,checks):lines.append(f"| {jid} | {v['behavior']['trials']} | {v['validity']['schedule_complete']} | {v['validity']['measurements']} |")
 lines+=['','![Behavior](behavior.png)','','Protocol fidelity, behavioral observations and mechanistic conclusions are separate. Coverage is not scientific success. Mechanistic interpretation remains unresolved; figures do not establish independent representations or causal switching.','', 'Full sources, signs, incomplete trials and errors are retained in the per-job JSON exports. No models, evaluations or training were executed for this report.']
 markdown=out/'REPORT.md';text='\n'.join(lines)+'\n'
 if markdown.exists() and markdown.read_text()!=text:raise ValueError('Existing report differs; choose new destination')
 markdown.write_text(text)
 return dict(markdown=str(markdown),figures=[str(figure)],exports=exports,model_calls=0,numerical_jobs=0)


def plan(root,spec):
 import jsonschema
 jsonschema.validate(spec,read(Path(__file__).with_name('experiment.schema.json')))
 spec=dict(spec);program=spec.get('program')
 if isinstance(program,dict):spec['program']=program['id']
 candidate={k:spec[k] for k in ['action','program','parent','request','cpu_seconds','wall_seconds','reason','outcomes'] if k in spec};candidate=validate_plan(candidate)
 if candidate['action'] not in ['pilot','full','extend']:raise ValueError('lab run requires a numerical experiment; analysis uses saved-data commands')
 if not isinstance(program,dict):
  with database(root) as db:row=db.execute('select value from open_programs where id=?',(candidate['program'],)).fetchone()
  if row is None:raise ValueError('Unknown program; include a versioned program object in the experiment spec')
  program=json.loads(row[0])
 program=validate_program(program)
 return candidate,program,engine.job_identity(program,candidate,candidate['action'])


def run(root,spec,*,dry_run=False):
 root=Path(root).resolve();d=read(root/'definition.json')
 if not dry_run:
  auth=root/'TOOLKIT_AUTHORIZATION.json'
  if not auth.exists():raise ValueError('Explicit prepared-run toolkit authorization required; stopped cohorts cannot be restarted by lab run')
  authorization=read(auth)
  if authorization.get('scope')!='direct-experimental-tools-v1' or authorization.get('user_authorized') is not True or not authorization.get('user_instruction') or authorization.get('definition_sha256')!=sha(root/'definition.json'):raise ValueError('Current prepared-run toolkit authorization required')
  if (root/'STOP_REQUESTED').exists() or read(root/'state.json').get('status')!='running':raise ValueError('Run is stopped or not running')
 candidate,program,jid=plan(root,spec)
 with database(root) as db:old=db.execute('select status,result from open_jobs where id=?',(jid,)).fetchone()
 if old:
  if old['status']=='completed':return dict(job_id=jid,reused=True,result=json.loads(old['result']),numerical_dispatched=False)
  raise ValueError('Attempted job cannot be replayed; preserve failure and request an explicit new replicate')
 if dry_run:return dict(job_id=jid,plan=candidate,source_sha256=engine.sha_source(program['source']),numerical_dispatched=False,dry_run=True)
 from research_search.orchestration.queue import worker_lock
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 from experiments.cloud_open_research_v1.manifest import validate
 from experiments.cloud_open_research_v1.recovery import validate_acknowledged_holds
 from experiments.cloud_development_search_v1 import controller as controller
 from experiments.cloud_development_search_v1.native_auth import refresh_auth
 validate(root,d)
 project=Path(__file__).resolve().parents[2]
 for name,h in d['open_source_hashes'].items():
  if sha(project/'experiments/cloud_open_research_v1'/name)!=h:raise ValueError('Pinned execution source changed')
 for name,h in d.get('controller_hashes',{}).items():
  if sha(project/name)!=h:raise ValueError('Pinned controller source changed')
 for name,h in d.get('source_hashes',{}).items():
  if sha(root/'source'/name)!=h:raise ValueError('Pinned numerical baseline changed')
 if sha(d['runtime'])!=d['runtime_sha256']:raise ValueError('Pinned role runtime changed')
 with worker_lock(root/'dispatcher'):
  store=open_usage_store(root/'data',d)
  try:
   validate_acknowledged_holds(root,d,store);start=read(root/'START.json');deadline=store.get('started')+store.limits['wall_seconds']
   if deadline!=start['deadline'] or time.time()>=deadline:raise ValueError('Original run deadline expired or changed')
   # Existing trusted account/quota path, no LLM request and no credit purchase.
   auth_bytes=refresh_auth('/workspace/private-lab-login-v2/auth.json',root,deadline)
   controller.quota_check(root,d,store,read(d['runtime']),auth_bytes,'lab-'+uuid.uuid4().hex,deadline)
   engine.register(store,program)
   record=dict(schema='lab-experiment-v1',timing='prospective',recorded_at=time.time(),plan=candidate,prospective=spec.get('prospective'),replication_notice='Use distinct explicit seed/configuration/replicate_id in request for independent replicates; never replay failed IDs')
   from experiments.cloud_open_research_v1.records import seal
   seal(root/'research_records/lab_experiments_v1'/(jid+'.json'),record)
   value=engine.run_job(root,d,store,candidate,deadline)
   return dict(job_id=jid,reused=value.get('reused',False),result=value,numerical_dispatched=not value.get('reused',False))
  finally:store.close()
