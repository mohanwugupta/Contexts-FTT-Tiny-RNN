"""Append-only research cross-references over the existing job/artifact authority.

No scoring, selection, training, model loading, network or credential access here.
"""
import argparse,email,json,os,re,shutil,sqlite3,tempfile,time,uuid
from pathlib import Path
from research_search.common import read,sha,encoded
from .contract import digest,ID

VERSION='research-records-v1'
NOTE_FIELDS=['prior_observations','changes','rationale','predictions','interpretation_criteria']
VERDICTS=['supported','partially_supported','contradicted','inconclusive']
NOTES_SCHEMA=dict(type='object',additionalProperties=False,required=NOTE_FIELDS,properties=dict(
 prior_observations=dict(type='array',items=dict(type='string'),maxItems=8),
 changes=dict(type='string'),rationale=dict(type='string'),
 predictions=dict(type='array',maxItems=8,items=dict(type='object',additionalProperties=False,required=['metric','effect','basis'],properties={k:dict(type='string') for k in ['metric','effect','basis']})),
 interpretation_criteria=dict(type='string')))
ASSESSMENT_SCHEMA=dict(type='array',maxItems=8,items=dict(type='object',additionalProperties=False,
 required=['experiment_id','comparison','interpretation','implications','verdict'],properties=dict(
 experiment_id=dict(type='string'),comparison=dict(type='string'),interpretation=dict(type='string'),implications=dict(type='string'),verdict=dict(type='string',enum=VERDICTS))))


def seal(path,value):
 """Publish once, without the exists/replace race of ordinary mutable JSON writes."""
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 envelope=dict(schema=VERSION,sha256=digest(value),value=value)
 fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.pending-')
 try:
  with os.fdopen(fd,'wb') as f:f.write(encoded(envelope)+b'\n');f.flush();os.fsync(f.fileno())
  os.chmod(tmp,0o444)
  try:os.link(tmp,path)
  except FileExistsError:
   if encoded(unseal(path))!=encoded(value):raise ValueError('Immutable research record changed: '+str(path))
  directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
  try:os.fsync(directory)
  finally:os.close(directory)
 finally:os.unlink(tmp)
 return path


def unseal(path):
 path=Path(path)
 if path.is_symlink():raise ValueError('Symlink in research record')
 obj=read(path)
 if obj.get('schema')!=VERSION or digest(obj['value'])!=obj['sha256']:raise ValueError('Research record hash mismatch: '+str(path))
 return obj['value']


def base(root):return Path(root)/'research_records'
def proposal_path(root,eid):
 if not isinstance(eid,str) or not ID.fullmatch(eid):raise ValueError('Invalid experiment identity')
 return base(root)/'proposals'/(eid+'.json')


def reference(root,path):
 root=Path(root).resolve();path=Path(path)
 if path.is_symlink() or not path.resolve().is_relative_to(root):raise ValueError('Escaped research evidence')
 return dict(path=str(path.relative_to(root)),sha256=sha(path),bytes=path.stat().st_size)


def snapshot(root,kind,value):
 p=base(root)/'snapshots'/kind/(digest(value)+'.json');seal(p,value);return reference(root,p)


def _program(store,program):
 row=store.db.execute('SELECT value FROM open_programs WHERE id=?',(program,)).fetchone() if isinstance(program,str) else None
 return json.loads(row[0]) if row else None


def propose(root,store,plan,number,index,*,historical=False):
 """Seal all proposals, including malformed/rejected plans, before dispatch."""
 from .engine import job_identity
 eid='exp-r%06d-p%02d'%(number,index);path=proposal_path(root,eid)
 if path.exists():
  prior=unseal(path)
  if prior['raw_plan']!=plan:raise ValueError('Previously recorded proposal changed')
  return eid
 program=_program(store,plan.get('program'));job=None
 normalized=dict(plan)
 if 'request_json' in normalized:
  try:normalized['request']=json.loads(normalized.pop('request_json'))
  except (ValueError,TypeError):pass
 try:
  if program and plan.get('action') in ['pilot','full','extend']:job=job_identity(program,normalized,plan['action'])
 except (KeyError,TypeError):pass
 notes=plan.get('research_log')
 if not isinstance(notes,dict):notes={}
 previous=store.db.execute('SELECT status FROM open_jobs WHERE id=?',(job,)).fetchone() if job else None
 refs=[]
 for p in [Path(root)/'open_rounds'/str(number)/'INPUT.json',Path(root)/'open_rounds'/str(number)/'DECISION.json']:
  if p.is_file():refs.append(reference(root,p))
 value=dict(experiment_id=eid,round=number,plan_index=index,recorded_at=time.time(),
  timing='historical_unverified' if historical else ('existing_execution' if previous else 'prospective'),
  raw_plan=plan,job_id=job,parent_experiment_ids=[plan['parent']] if plan.get('parent') else [],
  program_parent=plan.get('request',{}).get('source_program') if isinstance(plan.get('request'),dict) else None,
  research_log=notes,missing_fields=[k for k in NOTE_FIELDS if not notes.get(k)],
  rationale_fallback=plan.get('reason'),interpretation_criteria_fallback=plan.get('outcomes'),
  program=snapshot(root,'programs',program) if program else None,prior_evidence=refs,
  observations_separate_from_interpretations=True)
 seal(path,value)
 return eid



def record_role(root,reply,number,role,path):
 """Index original author/reviewer replies, including proposals later rejected."""
 seal(base(root)/'roles'/('round-%06d'%number)/(role+'.json'),dict(round=number,role=role,reply=reference(root,path)))
 if reply.get('experiment_assessments'):assess(root,reply['experiment_assessments'],number,role,source_reply=reference(root,path))
 if role in ['open_pi','open_critic'] or role.startswith('open_review_'):return
 eid='exp-r%06d-a-%s'%(number,role)
 p=proposal_path(root,eid)
 if p.exists():return
 value=dict(experiment_id=eid,round=number,plan_index=None,recorded_at=time.time(),timing='design_proposal',
  raw_plan=dict(action='program_proposal',program=reply.get('id'),role=role),job_id=None,parent_experiment_ids=[],
  research_log=dict(hypothesis=reply.get('hypothesis'),alternative=reply.get('alternative')),
  missing_fields=NOTE_FIELDS,proposal_reply=reference(root,path),execution_requires_separate_plan=True)
 seal(p,value)

def finish_proposal(root,eid,result):
 proposal_path(root,eid) # Validate identifier.
 seal(base(root)/'outcomes'/eid/(digest(result)+'.json'),result)



def environment_snapshot(root,definition):
 baseline=[];missing=[]
 for name,expected in definition.get('source_hashes',{}).items():
  p=Path(root)/'source'/name
  if not p.is_file():missing.append(name);continue
  ref=reference(root,p)
  if ref['sha256']!=expected:raise ValueError('Baseline source changed')
  baseline.append(ref)
 dependencies=[]
 for p in sorted(Path(definition.get('dependencies','/nonexistent')).glob('*.dist-info/METADATA')):
  metadata=email.message_from_string(p.read_text(errors='replace'))
  dependencies.append(dict(name=metadata.get('Name'),version=metadata.get('Version'),metadata_sha256=sha(p)))
 return snapshot(root,'environments',dict(numerical_image=definition.get('numerical_image'),baseline_sources=baseline,
  missing_baseline_files=missing,dependency_versions=dependencies,dependency_binary_archive_included=False,
  reconstruction_note='Restore pinned image and compatible mounted dependencies; binary dependency files are not duplicated into each experiment.'))

def start_job(root,store,definition,job):
 path=base(root)/'executions'/job['id']/'START.json'
 if path.exists():return unseal(path)
 program=_program(store,job['program'])
 value=dict(job_id=job['id'],recorded_at=time.time(),parent_job=job['parent'],mode=job['mode'],
  plan=json.loads(job['request']),program=snapshot(root,'programs',program),
  definition=snapshot(root,'definitions',definition),environment=environment_snapshot(root,definition),
  training=reference(root,Path(root)/'TRAINING.json') if (Path(root)/'TRAINING.json').is_file() else None,
  evaluation_sha256=definition.get('evaluation_sha256'),evaluation_version=definition.get('evaluation_version'),
  numerical_image=definition.get('numerical_image'),dependencies=definition.get('dependencies'),
  cpu_reservation=job['cpu_id'],timing='prospective',proposal_references=[reference(root,p) for p in sorted((base(root)/'proposals').glob('*.json')) if unseal(p).get('job_id')==job['id']])
 seal(path,value);return value


def observe_job(root,store,jobid,*,historical=False):
 """Record host observations separately; retain incomplete and failed attempts."""
 row=store.db.execute('SELECT * FROM open_jobs WHERE id=?',(jobid,)).fetchone()
 if row is None:raise ValueError('Unknown recorded job')
 folder=Path(root)/'open_attempts'/jobid
 refs=[];artifacts={};metadata=None
 for name in ['REQUEST.json','request/REQUEST.json','program/experiment.py','PROCESS.json','LIFECYCLE.json','RESULT.json','ARTIFACTS.json','SUPERVISOR.stderr']:
  p=folder/name
  if p.is_file():refs.append(reference(root,p))
 for p in sorted((folder/'artifacts').rglob('*')):
  if p.is_symlink():raise ValueError('Artifact symlink')
  if p.is_file():artifacts[str(p.relative_to(folder/'artifacts'))]=reference(root,p)
 p=folder/'artifacts/RESEARCH_METADATA.json'
 legacy_metadata=folder/'artifacts/metadata.json'
 if not p.is_file() and legacy_metadata.is_file():p=legacy_metadata
 if p.is_file():
  try:metadata=read(p)
  except (ValueError,OSError):metadata={'invalid_json':True}
 input_refs=[reference(root,p) for p in sorted(Path(root).glob('EVALUATION*.json'))]
 if (Path(root)/'TRAINING.json').is_file():input_refs.append(reference(root,Path(root)/'TRAINING.json'))
 evaluation_refs=[]
 for evaluation in sorted(Path(root).glob('open_evaluations*/*.json')):
  if evaluation.stem in [jobid,row['parent']]:evaluation_refs.append(reference(root,evaluation))
 cpu=store.db.execute('SELECT * FROM cpu WHERE id=?',(row['cpu_id'],)).fetchone()
 result=json.loads(row['result']) if row['result'] else None
 program=_program(store,row['program'])
 value=dict(job_id=jobid,observed_at=time.time(),historical_import=historical,execution_status=row['status'],
  parent_job=row['parent'],program=snapshot(root,'programs',program) if program else None,
  request=json.loads(row['request']),artifacts=artifacts,receipts=refs,evaluations=evaluation_refs,inputs=input_refs,
  host_result=result,cpu=dict(cpu) if cpu else None,
  host_behavioral_metrics=[{k:read(Path(root)/ref['path']).get(k) for k in ['status','evaluation_version','evaluation_sha256','scores','by_context']} for ref in evaluation_refs],
  child_evaluation_jobs=[dict(r) for r in store.db.execute("SELECT id,status FROM open_jobs WHERE parent=? AND mode='evaluate'",(jobid,))],
  declared_configuration_untrusted=metadata,
  completeness=dict(explicit_configuration=(folder/'artifacts/RESEARCH_METADATA.json').is_file(),legacy_metadata_available=legacy_metadata.is_file(),seed_explicit='seed' in json.loads(row['request']).get('request',{}),
   training_history_files=[n for n in artifacts if any(x in n.lower() for x in ['history','report','training'])],
   checkpoint_files=[n for n in artifacts if n.endswith(('.pt','.pth','.npz','.ckpt','.safetensors'))],
   exact_reconstruction_verified=False),
  interpretation=None,token_cost='Shared role calls are linked by round/proposal; never divide shared cost into invented per-experiment charges.')
 folder=base(root)/'executions'/jobid/'observations'
 for old in folder.glob('*.json'):
  prior=unseal(old)
  if {k:v for k,v in prior.items() if k not in ['observed_at','historical_import']}=={k:v for k,v in value.items() if k not in ['observed_at','historical_import']}:return prior
 seal(folder/(digest(value)+'.json'),value)
 return value


def assess(root,assessments,number,role,source_reply=None):
 for assessment in assessments or []:
  eid=assessment.get('experiment_id')
  if not isinstance(eid,str) or not ID.fullmatch(eid) or not proposal_path(root,eid).exists() or assessment.get('verdict') not in VERDICTS:
   seal(base(root)/'unmatched_assessments'/('%06d-%s-%s.json'%(number,role,digest(assessment))),dict(assessment=assessment,round=number,role=role,reason='Unknown experiment identity or verdict; retained without attaching to another experiment'))
   continue
  value=dict(assessment,recorded_at=time.time(),round=number,role=role,kind='agent_interpretation',source_reply=source_reply)
  # Same saved role output is idempotent across restart; later roles append.
  path=base(root)/'interpretations'/eid/('%06d-%s-%s.json'%(number,role,digest(assessment)))
  if not path.exists():seal(path,value)


def load(root,eid,verify=False):
 """Retrieve by logical experiment ID or physical job ID without model loading."""
 root=Path(root).resolve();proposals=[]
 if eid.startswith('exp-'):proposals=[unseal(proposal_path(root,eid))]
 else:
  if not ID.fullmatch(eid):raise ValueError('Invalid experiment identity')
  proposals=[unseal(p) for p in sorted((base(root)/'proposals').glob('*.json')) if unseal(p).get('job_id')==eid]
 jobs={p['job_id'] for p in proposals if p.get('job_id')}
 if eid.startswith('open-'):jobs.add(eid)
 executions=[]
 for job in sorted(jobs):
  folder=base(root)/'executions'/job;start=folder/'START.json'
  observations=[unseal(p) for p in sorted((folder/'observations').glob('*.json'))]
  observations.sort(key=lambda v:v['observed_at'])
  executions.append(dict(job_id=job,start=unseal(start) if start.exists() else None,
   observations=observations[-1] if observations else None,observation_history=observations))
 outcomes=[];interpretations=[]
 for p in proposals:
  logical=p['experiment_id']
  outcomes.extend(unseal(f) for f in sorted((base(root)/'outcomes'/logical).glob('*.json')))
  interpretations.extend(unseal(f) for f in sorted((base(root)/'interpretations'/logical).glob('*.json')))
 view=dict(experiment_id=eid,proposal=proposals[0] if len(proposals)==1 else None,proposals=proposals,
  executions=executions,outcomes=outcomes,interpretations=interpretations,round_records=[])
 for number in sorted({p['round'] for p in proposals}):
  round_path=base(root)/'rounds'/('%06d.json'%number)
  if round_path.exists():view['round_records'].append(unseal(round_path))
 if not proposals and not executions:raise ValueError('Experiment not recorded')
 if verify:
  verified=set()
  def check(value):
   if isinstance(value,dict):
    if set(['path','sha256','bytes'])<=value.keys():
     p=root/value['path']
     if p.is_symlink() or not p.resolve().is_relative_to(root) or sha(p)!=value['sha256']:raise ValueError('Referenced evidence hash mismatch: '+value['path'])
     if value['path'].startswith('research_records/') and value['path'] not in verified and p.suffix=='.json':
      verified.add(value['path']);check(unseal(p))
    for v in value.values():check(v)
   elif isinstance(value,list):
    for v in value:check(v)
  check(view)
 return view


def pending(root,limit=8):
 entries=[]
 for path in sorted((base(root)/'proposals').glob('*.json')):
  p=unseal(path);eid=p['experiment_id']
  if p['timing']=='historical_unverified' or list((base(root)/'interpretations'/eid).glob('*.json')):continue
  outcomes=[unseal(f) for f in (base(root)/'outcomes'/eid).glob('*.json')]
  if not outcomes:continue
  if p['raw_plan'].get('action') not in ['pilot','full','extend']:continue
  entries.append(dict(experiment_id=eid,job_id=p['job_id'],research_log=p['research_log'],
   outcomes_preview=json.dumps(outcomes,ensure_ascii=False)[:1800],missing_fields=p['missing_fields']))
  if len(entries)>=limit:break
 return entries


def deduplicate(root,job_ids=None):
 """Hash-identical files only, after verified cleanup; no performance filtering."""
 root=Path(root);changed=0;reclaimed=0
 manifests=sorted((root/'open_attempts').glob('*/ARTIFACTS.json')) if job_ids is None else [root/'open_attempts'/job/'ARTIFACTS.json' for job in job_ids]
 for manifest_path in manifests:
  if not manifest_path.exists():continue
  folder=manifest_path.parent;cleanup=folder/'LIFECYCLE.json'
  if not cleanup.is_file() or read(cleanup).get('resources_removed') is not True:continue
  for name,identity in read(manifest_path).items():
   if not isinstance(identity,str) or not re.fullmatch('[a-f0-9]{64}',identity):raise ValueError('Invalid artifact hash')
   path=folder/'artifacts'/name
   if path.is_symlink() or not path.resolve().is_relative_to((folder/'artifacts').resolve()) or sha(path)!=identity:raise ValueError('Artifact identity changed before sharing')
   target=base(root)/'objects'/identity
   target.parent.mkdir(parents=True,exist_ok=True)
   try:os.link(path,target)
   except FileExistsError:pass
   target.chmod(0o444)
   if target.is_symlink() or sha(target)!=identity:raise ValueError('Shared artifact hash differs')
   old=path.stat();canonical=target.stat()
   if (old.st_dev,old.st_ino)==(canonical.st_dev,canonical.st_ino):continue
   temporary=path.with_name('.share-'+uuid.uuid4().hex)
   try:os.link(target,temporary);os.replace(temporary,path)
   finally:temporary.unlink(missing_ok=True)
   if old.st_nlink==1:reclaimed+=old.st_size
   directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
   try:os.fsync(directory)
   finally:os.close(directory)
   changed+=1
 receipt=dict(files_shared=changed,duplicate_bytes_reclaimed=reclaimed,discarded_artifacts=[],policy='retain all outcomes; share identical bytes after cleanup only')
 if changed:seal(base(root)/'storage'/(uuid.uuid4().hex+'.json'),dict(receipt,at=time.time()))
 return receipt




def seal_round(root,store,number):
 """Seal links to original replies/decisions/results and actual shared costs."""
 path=base(root)/'rounds'/('%06d.json'%number)
 if path.exists():return unseal(path)
 root=Path(root);folder=root/'open_rounds'/str(number);refs=[];costs=[]
 for p in sorted(folder.glob('*.json')):refs.append(reference(root,p))
 for p in sorted((base(root)/'proposals').glob('exp-r%06d-*.json'%number)):
  refs.append(reference(root,p));proposal=unseal(p)
  for result in sorted((base(root)/'outcomes'/proposal['experiment_id']).glob('*.json')):refs.append(reference(root,result))
  if proposal.get('job_id'):
   for record in (base(root)/'executions'/proposal['job_id']).rglob('*.json'):refs.append(reference(root,record))
 events=root/'events.jsonl'
 if events.is_file():
  with events.open() as stream:
   for line in stream:
    try:event=json.loads(line)
    except ValueError:continue # A live trailing partial line is not a receipt.
    value=event.get('value',{});label=value.get('label','') if isinstance(value,dict) else ''
    if not re.match(r'round-0*%d-'%number,label) or not value.get('call_id'):continue
    row=store.db.execute('SELECT id,activity,reserved,status,total,cached FROM calls WHERE id=?',(value['call_id'],)).fetchone()
    if row and not any(c['id']==row['id'] for c in costs):costs.append(dict(row,label=label))
 for p in (root/'calls').glob('round-%02d-*-exec/RECEIPT.json'%number):refs.append(reference(root,p))
 value=dict(round=number,sealed_at=time.time(),evidence=refs,shared_role_costs=costs,currency_cost=None,
  cost_note='Actual call usage is shared round cost, not duplicated or divided across experiments. Currency charges unavailable.',
  interpretation_note='Original critic/PI/review replies remain separate from host observations; unstructured historical text has no invented verdict.')
 seal(path,value);return value


def export(root,eid,destination):
 """Export only verified referenced scientific files; never transport auth homes."""
 root=Path(root).resolve();destination=Path(destination)
 view=load(root,eid,verify=True);paths={}
 def collect(value):
  if isinstance(value,dict):
   if set(['path','sha256','bytes'])<=value.keys():paths[value['path']]=value
   for v in value.values():collect(v)
  elif isinstance(value,list):
   for v in value:collect(v)
 collect(view);destination.mkdir(parents=True,exist_ok=False)
 # Include reference closure, especially program and definition snapshots.
 while True:
  before=len(paths)
  for name in list(paths):
   if name.startswith('research_records/snapshots/'):
    collect(unseal(root/name))
  if len(paths)==before:break
 for name,ref in paths.items():
  source=root/name
  if source.is_symlink() or not source.resolve().is_relative_to(root) or sha(source)!=ref['sha256']:raise ValueError('Export source changed')
  target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
  if sha(target)!=ref['sha256']:raise ValueError('Export differs')
 seal(destination/'EXPERIMENT.json',view)
 return dict(experiment_id=eid,destination=str(destination),files=len(paths),credentials_included=False)


def import_history(root):
 """Index saved evidence through read-only SQL; never recreate predictions/ledgers."""
 root=Path(root).resolve();count=0
 class View:pass
 store=View();store.db=sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True)
 store.db.row_factory=sqlite3.Row
 try:
  for folder in sorted((root/'open_rounds').iterdir(),key=lambda p:int(p.name) if p.name.isdigit() else -1):
   if not folder.is_dir() or not folder.name.isdigit():continue
   number=int(folder.name);decision=folder/'DECISION.json'
   plans=read(decision).get('plans',[]) if decision.exists() else []
   for index,plan in enumerate(plans):
    eid=propose(root,store,plan,number,index,historical=True);count+=1
    result=folder/'RESULT.json'
    if result.exists():finish_proposal(root,eid,dict(status='historical_recorded',round_result=reference(root,result),interpretation='Original round result retained; no prospective timing or hypothesis verdict manufactured.'))
   for path in folder.glob('open_*.json'):
    saved_role=read(path)
    if not isinstance(saved_role,dict) or not any(k in saved_role for k in ['reply','recoverable_error']):continue
    reply=saved_role.get('reply',{})
    record_role(root,reply,number,path.stem,path)
   if (folder/'RESULT.json').exists():seal_round(root,store,number)
  jobs=[]
  for row in store.db.execute('SELECT id FROM open_jobs ORDER BY rowid').fetchall():
   observation=observe_job(root,store,row['id'],historical=True)
   jobs.append(dict(job_id=row['id'],status=observation['execution_status'],artifacts=len(observation['artifacts']),explicit_configuration=observation['completeness']['explicit_configuration']))
 finally:store.db.close()
 receipt=dict(at=time.time(),proposal_count=count,jobs=jobs,historical_predictions_not_reconstructed=True,ledger_opened_read_only=True)
 seal(base(root)/'imports'/(digest(receipt)+'.json'),receipt)
 return receipt



def audit_saved(root):
 """Read-only integrity/coverage audit; independently recalculate saved CE only."""
 from collections import Counter
 from .contract import score_predictions
 root=Path(root).resolve();began=time.monotonic();issues=[];files=0;checkpoint_jobs=0;history_jobs=0;source_checks=0;evaluation_checks=0
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;db.execute('BEGIN')
  jobs=[dict(r) for r in db.execute('SELECT * FROM open_jobs')]
  programs={r['id']:json.loads(r['value']) for r in db.execute('SELECT * FROM open_programs')}
  for job in jobs:
   folder=root/'open_attempts'/job['id'];manifest=folder/'ARTIFACTS.json'
   if manifest.exists():
    entries=read(manifest);files+=len(entries)
    for name,identity in entries.items():
     p=folder/'artifacts'/name
     if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to((folder/'artifacts').resolve()) or sha(p)!=identity:issues.append(dict(job=job['id'],kind='artifact_hash',file=name))
    checkpoint_jobs+=any(n.endswith(('.pt','.pth','.npz','.ckpt','.safetensors')) for n in entries)
    history_jobs+=any(any(t in n.lower() for t in ['history','report','training']) for n in entries)
   else:issues.append(dict(job=job['id'],kind='artifact_manifest_unavailable',status=job['status']))
   source=folder/'program/experiment.py'
   if source.exists():
    if source.read_text()!=programs[job['program']]['source']:issues.append(dict(job=job['id'],kind='source_mismatch'))
    else:source_checks+=1
   if job['parent'] and job['parent'] not in {j['id'] for j in jobs}:issues.append(dict(job=job['id'],kind='missing_parent'))
  calls=dict(db.execute('SELECT status,count(*) FROM calls GROUP BY status'))
 for p in root.glob('open_evaluations*/*.json'):
  report=read(p);eid=report.get('evaluation_job')
  if not eid or 'scores' not in report:continue
  predictions=root/'open_attempts'/eid/'artifacts/RETURN.json'
  candidates=[c for c in root.glob('EVALUATION*.json') if sha(c)==report.get('evaluation_sha256')]
  if not predictions.exists() or not candidates:issues.append(dict(file=str(p.relative_to(root)),kind='evaluation_input_unavailable'));continue
  cases=read(candidates[0]);probabilities=read(predictions)['probabilities']
  recalculated=score_predictions(probabilities,[c['label'] for c in cases])
  if abs(recalculated['ce']-report['scores']['ce'])>1e-12:issues.append(dict(file=str(p.relative_to(root)),kind='CE_mismatch'))
  else:evaluation_checks+=1
 proposal_files=list((base(root)/'proposals').glob('*.json'));verified=0
 for p in proposal_files:
  load(root,p.stem,verify=True);verified+=1
 return dict(audited_at=time.time(),wall_seconds=time.monotonic()-began,executed_jobs=len(jobs),
  statuses=dict(Counter(j['status'] for j in jobs)),modes=dict(Counter(j['mode'] for j in jobs)),programs=len(programs),
  artifact_files_verified=files,exact_program_sources_verified=source_checks,jobs_with_checkpoint_named_files=checkpoint_jobs,
  jobs_with_report_or_history_named_files=history_jobs,saved_CE_reports_recalculated=evaluation_checks,
  proposal_records_verified=verified,call_accounting_statuses=calls,issues=issues,
  checkpoint_semantics_verified=False,models_reexecuted=0,model_calls_launched=0,ledger_opened_read_only=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['show','verify','export','import-history','deduplicate','audit'])
 parser.add_argument('--out',required=True);parser.add_argument('--experiment');parser.add_argument('--destination');args=parser.parse_args()
 if args.action in ['show','verify']:
  if not args.experiment:parser.error('--experiment is required')
  result=load(args.out,args.experiment,verify=args.action=='verify')
 elif args.action=='audit':result=audit_saved(args.out)
 elif args.action=='export':
  if not args.experiment or not args.destination:parser.error('--experiment and --destination are required')
  result=export(args.out,args.experiment,args.destination)
 elif args.action=='deduplicate':result=deduplicate(args.out)
 else:result=import_history(args.out)
 print(json.dumps(result,indent=2))

if __name__=='__main__':main()
