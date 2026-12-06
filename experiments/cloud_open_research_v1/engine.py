"""Host-owned versioning, job admission, immutable evaluation and pilot extension."""
import concurrent.futures,json,math,time,uuid,hashlib,shutil
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.budget import BudgetError
from .contract import VERSION,ID,digest,validate_program,validate_plan,score_predictions
from .transport import execute


def sha_source(text):return hashlib.sha256(text.encode()).hexdigest()

def install(store):
 with store.transaction():
  store.db.execute('CREATE TABLE IF NOT EXISTS open_programs(id TEXT PRIMARY KEY,hash TEXT NOT NULL,value TEXT NOT NULL)')
  store.db.execute('CREATE TABLE IF NOT EXISTS open_jobs(id TEXT PRIMARY KEY,program TEXT NOT NULL,mode TEXT NOT NULL,parent TEXT,status TEXT NOT NULL,cpu_id TEXT UNIQUE NOT NULL,request TEXT NOT NULL,result TEXT)')
  store.set('open_protocol',VERSION)


def register(store,program):
 program=validate_program(program);identity=digest(program)
 with store.transaction():
  store.check();old=store.db.execute('SELECT hash FROM open_programs WHERE id=?',(program['id'],)).fetchone()
  if old:
   if old[0]!=identity:raise ValueError('Program id is immutable; use a new revision id')
   return identity
  store.db.execute('INSERT INTO open_programs VALUES(?,?,?)',(program['id'],identity,json.dumps(program)))
  store.event('open_program_registered',dict(id=program['id'],source_sha256=identity))
 return identity


def artifacts(root,jobid):
 if not ID.fullmatch(jobid):raise ValueError('Invalid saved job identity')
 folder=Path(root)/'open_attempts'/jobid/'artifacts'
 if folder.is_symlink() or not folder.resolve().is_relative_to((Path(root)/'open_attempts').resolve()):raise ValueError('Escaped checkpoint root')
 try:manifest=read(folder.parent/'ARTIFACTS.json')
 except OSError as error:raise ValueError('Saved artifacts unavailable') from error
 for name,value in manifest.items():
  path=folder/name
  if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()) or sha(path)!=value:raise ValueError('Checkpoint artifacts changed')
 return folder


def storage_guard(root,running=0,extra_bytes=0):
 root=Path(root);used=0;seen=set()
 for path in root.rglob('*'):
  try:
   if path.is_symlink():raise ValueError('Symlink in open campaign storage')
   if path.is_file():
    metadata=path.stat();identity=(metadata.st_dev,metadata.st_ino)
    if identity not in seen:used+=metadata.st_size;seen.add(identity)
  except FileNotFoundError:continue
 reserve=(running+1)*128*1024**2+extra_bytes
 if used+reserve>10*1024**3 or shutil.disk_usage(root).free-reserve<5*1024**3:
  raise BudgetError('Open retained-storage/free-space admission boundary')
 return dict(used_bytes=used,reserved_headroom=reserve)


def job_identity(program,plan,mode):
 return 'open-'+digest(dict(source=sha_source(program['source']),mode=mode,parent=plan['parent'],request=plan['request'],cpu=plan['cpu_seconds'],wall=plan['wall_seconds']))[:32]


def admit(root,store,plan,deadline,*,mode=None):
 plan=validate_plan(plan);mode=mode or plan['action']
 if mode not in ['pilot','full','extend','evaluate']:raise ValueError('Execution mode required')
 with store.transaction():
  store.check()
  if time.time()>=deadline or (Path(root)/'STOP_REQUESTED').exists():raise BudgetError('Open experiment admission closed')
  if store.db.execute("SELECT 1 FROM open_jobs WHERE status='unknown'").fetchone():raise BudgetError('Unknown open usage requires explicit adjudication')
  program=store.db.execute('SELECT * FROM open_programs WHERE id=?',(plan['program'],)).fetchone()
  if program is None:raise ValueError('Unknown versioned program')
  parent=None
  if plan['parent']:
   parent=store.db.execute('SELECT * FROM open_jobs WHERE id=?',(plan['parent'],)).fetchone()
   if parent is None or parent['status']!='completed':raise ValueError('Only completed parent artifacts may be reused')
  jobid=job_identity(json.loads(program['value']),plan,mode)
  old=store.db.execute('SELECT * FROM open_jobs WHERE id=?',(jobid,)).fetchone()
  if old:
   if old['status']=='completed':return dict(old)|dict(reused=True)
   raise ValueError('Attempted open job cannot be replayed or automatically retried')
  running=store.db.execute("SELECT count(*) FROM open_jobs WHERE status='running'").fetchone()[0]
  if running>=4:raise BudgetError('Four open workers already active')
  storage_guard(root,running)
  totals=store.totals();reserve=plan['cpu_seconds']+5
  if totals['cpu_seconds']+totals['reserved_cpu_seconds']+reserve>store.limits['cpu_seconds']:raise BudgetError('Global CPU reservation exhausted')
  cpu='open-cpu-'+uuid.uuid4().hex
  store.db.execute("INSERT INTO cpu VALUES(?,?,NULL,'reserved')",(cpu,reserve))
  job=dict(id=jobid,program=plan['program'],mode=mode,parent=plan['parent'],status='running',cpu_id=cpu,request=json.dumps(plan),result=None)
  store.db.execute('INSERT INTO open_jobs VALUES(:id,:program,:mode,:parent,:status,:cpu_id,:request,:result)',job)
  store.event('open_job_admitted',dict(id=jobid,mode=mode,CPU_reservation=reserve,parent=plan['parent']))
  return job|dict(reused=False)


def run_job(root,definition,store,plan,deadline,*,mode=None):
 from . import records
 job=admit(root,store,plan,deadline,mode=mode)
 if job['reused']:return json.loads(job['result'])|dict(reused=True)
 process=Path(root)/'open_attempts'/job['id']/'PROCESS.json'
 try:
  records.start_job(root,store,definition,job)
  source=json.loads(store.db.execute('SELECT value FROM open_programs WHERE id=?',(plan['program'],)).fetchone()[0])
  checkpoint=artifacts(root,plan['parent']) if plan['parent'] else None
  payload=dict(plan['request'])
  training=Path(root)/'TRAINING.json'
  if job['mode']!='evaluate' and training.exists():
   if sha(training)!=definition['training_sha256']:raise ValueError('Pinned training inputs changed')
   payload['provided_training_data']=read(training)
  if job['mode']!='evaluate' and definition.get('human_protocol_file'):
   protocol=Path(root)/definition['human_protocol_file']
   if sha(protocol)!=definition['human_protocol_sha256']:raise ValueError('Pinned human task changed')
   payload['provided_human_protocol']=read(protocol)
  grace=definition.get('finish_active_grace_seconds',0)
  if type(grace) is not int or not 0<=grace<=900:raise ValueError('Invalid admitted-job completion grace')
  request=dict(job,request=payload,cpu_seconds=plan['cpu_seconds'],wall_seconds=min(plan['wall_seconds'],max(1,int(deadline+grace-time.time()))))
  receipt=execute(root,definition,source,request,checkpoint=checkpoint)
  # Kernel accounting is trusted; experiment return values remain claims.
  store.reconcile_cpu(job['cpu_id'],receipt['cpu_seconds'])
  directory=Path(root)/'open_attempts'/job['id']/'artifacts'
  manifest={}
  for path in directory.rglob('*'):
   if path.is_symlink():raise ValueError('Artifact symlink')
   if path.is_file():manifest[str(path.relative_to(directory))]=sha(path);path.chmod(0o644)
   elif path.is_dir():path.chmod(0o755)
  directory.chmod(0o755);write(directory.parent/'ARTIFACTS.json',manifest,True)
  claims=None
  if (directory/'RETURN.json').is_file():
   raw=(directory/'RETURN.json').read_text()
   claims=json.loads(raw) if len(raw)<=6000 else dict(omitted=True,preview=raw[:2000],artifact_sha256=sha(directory/'RETURN.json'))
  logs={}
  for name in ['STDOUT.log','STDERR.log']:
   path=directory/name
   if path.is_file():
    with path.open('rb') as stream:
     stream.seek(max(0,path.stat().st_size-2000));logs[name]=stream.read().decode(errors='replace')
  result=dict(cancelled=bool(receipt.get('cancelled')),untrusted_claims=claims,untrusted_log_tails=logs,artifact_files=list(manifest),job_id=job['id'],program=plan['program'],mode=job['mode'],passed=receipt['passed'],CPU_seconds=receipt['cpu_seconds'],optimizer_updates=None,artifact_manifest_sha256=sha(directory.parent/'ARTIFACTS.json'),status='development_only',source_sha256=sha_source(source['source']),program_manifest_sha256=digest(source))
  if job['mode']!='evaluate' and definition.get('human_protocol_file'):
   from experiments.srn_human_matched_v1.audit import audit_job
   result['human_protocol_audit']=audit_job(root,definition,job['id'],manifest)
  with store.transaction():store.db.execute('UPDATE open_jobs SET status=?,result=? WHERE id=?',('cancelled' if receipt.get('cancelled') else 'completed' if receipt['passed'] else 'failed',json.dumps(result),job['id']));store.event('open_job_finished',result)
  return result
 except BaseException:
  # Preserve trusted CPU receipt even when artifacts fail validation.
  if process.exists():
   row=store.db.execute('SELECT status FROM cpu WHERE id=?',(job['cpu_id'],)).fetchone()
   if row['status']!='reconciled':store.reconcile_cpu(job['cpu_id'],read(process)['cpu_seconds'])
  known=store.db.execute('SELECT status FROM cpu WHERE id=?',(job['cpu_id'],)).fetchone()[0]=='reconciled'
  lifecycle=process.parent/'LIFECYCLE.json'
  cleanup_known=lifecycle.exists() and read(lifecycle).get('resources_removed') is True
  with store.transaction():store.db.execute('UPDATE open_jobs SET status=? WHERE id=?',('failed' if known and cleanup_known else 'unknown',job['id']))
  raise
 finally:
  records.deduplicate(root,job_ids=[job['id']])
  records.observe_job(root,store,job['id'])


def prediction_readiness(root,result):
 folder=artifacts(root,result['job_id']);manifest=read(folder.parent/'ARTIFACTS.json')
 declaration={}
 if (folder/'RETURN.json').is_file():
  value=read(folder/'RETURN.json')
  if isinstance(value,dict):declaration=value
 declared=declaration.get('prediction_artifacts') or declaration.get('checkpoint') or declaration.get('prediction_checkpoint')
 if isinstance(declared,str):declared=[declared]
 if declared is not None:
  if not isinstance(declared,list) or not declared or any(not isinstance(n,str) or n not in manifest for n in declared):return dict(ready=False,reason='Declared prediction artifacts are absent or invalid; diagnostic outputs remain saved')
  return dict(ready=True,files=declared,identity=digest({n:manifest[n] for n in declared}),provenance='program declaration checked against saved files; semantics remain unverified')
 for name in ['checkpoint.pt','checkpoint.npz','model.pt','state.npz']:
  if name in manifest and (name!='state.npz' or 'metadata.json' in manifest):
   files=[name]+(['metadata.json'] if name=='state.npz' else [])
   return dict(ready=True,files=files,identity=digest({n:manifest[n] for n in files}),provenance='legacy checkpoint-name compatibility; semantics remain unverified')
 return dict(ready=False,reason='No persisted prediction artifact; standalone diagnostic is not automatically sent to predict')


def evaluate(root,definition,store,result,deadline):
 ready=prediction_readiness(root,result)
 if not ready['ready']:return dict(status='not_applicable_no_prediction_artifacts',reason=ready['reason'],diagnostic_job=result['job_id'],prediction_dispatched=False)
 cases=read(Path(root)/definition.get('evaluation_file','EVALUATION.json'))
 if sha(Path(root)/definition.get('evaluation_file','EVALUATION.json'))!=definition['evaluation_sha256']:raise ValueError('Independent evaluation changed')
 inputs=[c['input'] for c in cases];labels=[c['label'] for c in cases]
 plan=dict(action='pilot',program=result['program'],parent=result['job_id'],cpu_seconds=30,wall_seconds=60,request=dict(inputs=inputs),reason='Host-owned common evaluation',outcomes='Development comparison; not final confirmation')
 evaluated=run_job(root,definition,store,plan,deadline,mode='evaluate')
 if not evaluated['passed']:return dict(status='evaluation_failed',job_id=evaluated['job_id'])
 claims=read(artifacts(root,evaluated['job_id'])/'RETURN.json')
 scores=score_predictions(claims.get('probabilities',[]),labels)
 by_context={}
 for context in sorted({c['input']['context'] for c in cases}):
  indices=[i for i,c in enumerate(cases) if c['input']['context']==context]
  by_context[context]=score_predictions([claims['probabilities'][i] for i in indices],[labels[i] for i in indices])
 legacy=[i for i,c in enumerate(cases) if c['input']['context']!='Mixed']
 comparable=score_predictions([claims['probabilities'][i] for i in legacy],[labels[i] for i in legacy])
 report=dict(status='development_only',evaluation_job=evaluated['job_id'],evaluation_version=definition.get('evaluation_version','four-context-development-v1'),evaluation_sha256=definition['evaluation_sha256'],scores=scores,legacy_four_context_scores=comparable,by_context=by_context,prediction_readiness=ready,owner_target_status='unassessed: switching/selective-learning/representation assays require prospective definitions',activation_scope='linear required by instructions; arbitrary source is not a formal proof of linearity',optimizer_updates='unverified',confirmation=False)
 write(Path(root)/definition.get('evaluation_output_directory','open_evaluations')/(result['job_id']+'.json'),report,True)
 return report
