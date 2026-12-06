"""Content-addressed scientific recovery snapshots; credentials never selected."""
import json,os,shutil,sqlite3,subprocess,tempfile,time,uuid,hashlib
from pathlib import Path
from research_search.common import read,write,sha

DIRS={'human_protocol_audits','source','requests','replies','open_programs','open_rounds','open_evaluations','open_evaluations_v2','analysis_reviews','communication','research_records','research_cycle'}
ROOT_FILES={'RUN_MANIFEST-backup-push-repair-v2.json','INPUT_REPAIR_CONTINUATION.json','INPUT_REPAIR_LAUNCH.json','INPUT_REPAIR_PROCESS_LAUNCH.json','INPUT_REPAIR_FINISHED.json','INPUT_REPAIR_BLOCKED.json','RUN_MANIFEST-input-repair-v1.json','RUN_MANIFEST-analysis-repair-v1.json','RUN_MANIFEST-owner-continuation-v1.json','TASK.json','RUN_MANIFEST.json','OWNER_CONTINUATION.json','OWNER_CONTINUATION_LAUNCH.json','OWNER_PROCESS_LAUNCH.json','OWNER_CONTINUATION_BLOCKED.json','OWNER_CONTINUATION_FINISHED.json','HUMAN_PROTOCOL.json','AUTHORIZATION.json','BASELINE_PROTOCOL.json','START.json','FINISHED.json','BLOCKED.json','definition.json','state.json','TRAINING.json','EVALUATION.json','EVALUATION_MIXED_v2.json','PRIOR_EVIDENCE.json','FRESH_RESTART.json','PRIOR_UNKNOWN_USAGE_HOLDS.json','DURABLE_BACKUP.json','TIMEOUT_RECOVERY_ACK.json','EVIDENCE_BOARD.json'}

def selected_files(root):
 root=Path(root).resolve();paths=[]
 for p in root.rglob('*'):
  rel=p.relative_to(root);parts=rel.parts
  if p.is_symlink():continue
  if not p.is_file() or p.name=='auth.json' or any(x in parts for x in ['credential_renewals','runtime_cache','private']):continue
  keep=(len(parts)==1 and p.name in ROOT_FILES) or parts[0] in DIRS
  if parts[0]=='open_attempts' and len(parts)>=3:
   keep=parts[2] in ['artifacts','program','request','PROCESS.json','RESULT.json','LIFECYCLE.json','ARTIFACTS.json']
  if parts[0]=='calls':
   keep=(len(parts)==2 and (p.name.endswith('-request.json') or p.name.endswith('-REJECTED_REPLY.json') or p.name.endswith('-READY.json'))) or (len(parts)==3 and p.name=='RECEIPT.json')
  if keep:paths.append(p)
 return sorted(paths)


def collect(root,repository,store=None):
 """Build a recoverable manifest and unique raw blobs, including consistent SQL."""
 root=Path(root).resolve();repository=Path(repository).resolve();objects=repository/'objects';objects.mkdir(parents=True,exist_ok=True)
 entries={}
 def put(name,path):
  # Read each version once; a concurrent atomic replacement must not split
  # the hash and copied bytes into different versions.
  fd,temporary=tempfile.mkstemp(prefix='.capture-',dir=objects)
  try:
   with os.fdopen(fd,'wb') as destination,path.open('rb') as source:
    shutil.copyfileobj(source,destination)
   identity=sha(temporary);target=objects/identity
   if not target.exists():os.replace(temporary,target)
   if sha(target)!=identity:raise ValueError('Backup object differs')
   entries[name]=dict(sha256=identity,bytes=target.stat().st_size)
  finally:Path(temporary).unlink(missing_ok=True)
 # Companion publication/retirement uses this same lock. Hold it from
 # enumeration through capture so every selected inbox path remains present.
 from experiments.cloud_development_search_v1.messaging import _lock
 with _lock(root):
  for p in selected_files(root):put(str(p.relative_to(root)),p)
 with tempfile.TemporaryDirectory() as temporary:
  snapshot=Path(temporary)/'campaign.sqlite'
  connection=store.db if store is not None else sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True)
  try:
   with sqlite3.connect(snapshot) as destination:connection.backup(destination)
  finally:
   if store is None:connection.close()
  put('data/campaign.sqlite',snapshot)
 return dict(version='scientific-durable-snapshot-v1',created_at=time.time(),original_root=str(root),files=entries,
  credential_files_included=False,missing_runtime_auth_requires_new_login=True,
  restore='Fetch this backup branch; verify object SHA256 and copy each object to its manifest path. Restore exact source/runtime/dependencies separately; reconcile any interrupted usage before dispatch.')


PUSH_BACKOFF=(2,10,30,60)

def push_failure(code,stderr):
 """Classification/hash only: never persist helper output or credential text."""
 text=stderr.lower();category='unclassified'
 for pattern,label in [('could not resolve host','dns'),('authentication failed','authentication'),('permission denied','permission'),('non-fast-forward','non_fast_forward'),('fetch first','non_fast_forward'),('timed out','timeout'),('connection reset','connection_reset'),('http 5','remote_server'),('http 4','remote_client'),('exceeds github','remote_size_limit')]:
  if pattern in text:category=label;break
 return dict(exit_code=code,category=category,stderr_sha256=hashlib.sha256(stderr.encode()).hexdigest())

class BackupGitError(RuntimeError):
 def __init__(self,operation,code,stderr):
  super().__init__('Durable backup git operation failed: '+operation+' (exit '+str(code)+')')
  self.diagnostic=push_failure(code,stderr)


def checkpoint(root,store,label,config):
 repository=Path(config['repository']);environment=dict(os.environ,GH_CONFIG_DIR=config['github_config'])
 for key in ['GH_TOKEN','GITHUB_TOKEN']:environment.pop(key,None)
 def git(*args):
  completed=subprocess.run(['git','-C',str(repository),*args],env=environment,capture_output=True,text=True,timeout=120)
  if completed.returncode:raise BackupGitError(args[0],completed.returncode,completed.stderr)
  return completed.stdout.strip()
 manifest=collect(root,repository,store);manifest['round_label']=label
 identifier=str(label)+'-'+str(time.time_ns());path=repository/'checkpoints'/(identifier+'.json');write(path,manifest,True)
 git('add','objects','checkpoints');git('commit','-m','Scientific recovery checkpoint '+identifier)
 attempts=[]
 for number in range(1,len(PUSH_BACKOFF)+2):
  failure=None
  try:git('push','origin','HEAD:refs/heads/'+config['branch'])
  except (RuntimeError,subprocess.TimeoutExpired) as error:failure=error
  attempts.append(dict(at=time.time(),attempt=number,succeeded=failure is None,error_type=type(failure).__name__ if failure else None,diagnostic=getattr(failure,'diagnostic',dict(category='timeout' if isinstance(failure,subprocess.TimeoutExpired) else 'unclassified')) if failure else None))
  write(Path(root)/'research_records/backup_attempts'/(identifier+'-'+str(number)+'.json'),dict(round_label=label,manifest='checkpoints/'+path.name,attempts=attempts),True)
  if failure is None:break
  if number==len(PUSH_BACKOFF)+1:raise RuntimeError('Durable backup push failed after'+str(number)+'attempts; local snapshot retained') from failure
  time.sleep(PUSH_BACKOFF[number-1])
 receipt=dict(at=time.time(),round_label=label,branch=config['branch'],commit=git('rev-parse','HEAD'),files=len(manifest['files']),manifest='checkpoints/'+path.name,credentials_excluded=True,remote_push_succeeded=True,push_attempts=attempts)
 write(Path(root)/'DURABLE_BACKUP.json',receipt)
 return receipt
