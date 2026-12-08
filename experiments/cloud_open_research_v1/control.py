"""One explicit clean-catalogue preparation/launch path and read-only health projection.
Historical launchers remain for restoration. No implicit restart or model retry.
"""
import fcntl,hashlib,json,math,os,sqlite3,subprocess,sys,time
from dataclasses import dataclass,asdict
from pathlib import Path
from research_search.common import read,write,sha
from . import records

PROJECT=Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class Spec:
 root:str
 runtime:str
 runtime_sha256:str
 resources_run:str
 authorization:str
 authorization_sha256:str
 preflight:str
 preflight_sha256:str
 backup_repository:str
 backup_branch:str
 cpu_ceiling:float
 window_seconds:int
 weekly_ceiling:int
 expected_CPU_holds:dict
 current_pointer:str|None=None

 @classmethod
 def parse(cls,value):
  s=cls(**value)
  for field in ['root','runtime','resources_run','authorization','preflight','backup_repository']:
   p=Path(getattr(s,field))
   if not p.is_absolute() or p.is_symlink():raise ValueError('Explicit absolute canonical paths required: '+field)
  for field in ['runtime_sha256','authorization_sha256','preflight_sha256']:
   v=getattr(s,field)
   if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):raise ValueError('SHA256 required: '+field)
  if type(s.window_seconds) is not int or not 0<s.window_seconds<=1800 or s.weekly_ceiling not in [85,90]:raise ValueError('This entry point supports explicitly authorized catalogue-only pilots up to30minutes under explicitly approved85/83 or90/88')
  if type(s.cpu_ceiling) not in [int,float] or not math.isfinite(s.cpu_ceiling) or s.cpu_ceiling<=0:raise ValueError('Finite unchanged absolute CPU ceiling required')
  if not isinstance(s.expected_CPU_holds,dict) or any(not isinstance(k,str) or type(v) not in [int,float] or not math.isfinite(v) or v<0 for k,v in s.expected_CPU_holds.items()):raise ValueError('Exact inherited CPU holds required')
  if not isinstance(s.backup_branch,str) or not s.backup_branch.strip():raise ValueError('Existing archive branch required')
  if Path(s.root).resolve()==Path(s.resources_run).resolve():raise ValueError('Fresh scientific root required')
  if s.current_pointer is not None:
   pointer=Path(s.current_pointer)
   if not pointer.is_absolute() or pointer.is_symlink() or pointer.resolve().is_relative_to(Path(s.root).resolve()):raise ValueError('Current pointer must be canonical and outside science')
  return s


def source_identity():
 commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT,text=True).strip()
 if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=PROJECT,text=True).strip():raise ValueError('Commit source changes before preparation/launch')
 extra=subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','experiments','scripts','src','research_search'],cwd=PROJECT,text=True).splitlines()
 if any(Path(p).suffix in ['.py','.json','.toml','.sh'] or p.startswith('scripts/') for p in extra):raise ValueError('Uncommitted executable/configuration source cannot be pinned')
 return dict(checkout=str(PROJECT),commit=commit)


def pinned(path,identity):
 if sha(path)!=identity:raise ValueError('Pinned input changed: '+str(path))
 return read(path)


def prepare(spec_path):
 from experiments.srn_scaffolding_ab_v1.launch import known_resources,prepare_arm
 from experiments.cloud_role_runner_v1.runtime import load_pinned
 from .manifest import validate as validate_manifest
 s=Spec.parse(read(spec_path));source=source_identity()
 load_pinned(s.runtime,s.runtime_sha256)
 pinned(s.authorization,s.authorization_sha256);auth=records.unseal(s.authorization)
 instruction=auth.get('instruction')
 if not isinstance(instruction,str) or not instruction.strip() or auth.get('weekly_ceiling')!=s.weekly_ceiling or auth.get('dispatch_stop')!=s.weekly_ceiling-2 or auth.get('window_seconds')!=s.window_seconds or auth.get('cpu_ceiling')!=s.cpu_ceiling:raise ValueError('Exact owner authorization must match pilot scope')
 q=pinned(s.preflight,s.preflight_sha256)
 if not q.get('isolation_passed') or not q.get('resources_removed') or q.get('model_calls')!=0 or q.get('weekly_percent',100)>=s.weekly_ceiling-2:raise ValueError('Completed isolated quota admission below dispatch stop required')
 resources=known_resources(s.resources_run,s.expected_CPU_holds)
 if resources['allowance']['last_percent']!=q['weekly_percent'] or resources['allowance']['last_percent']>=s.weekly_ceiling-2:raise ValueError('No remaining approved dispatch headroom')
 if resources['allowance']!=q['allowance'] or resources['actual_CPU_seconds']!=q['CPU_accounting']['cpu_seconds']:raise ValueError('Quota/resource accounting checkpoints differ')
 d=prepare_arm(s.root,'catalogue',resources,s.weekly_ceiling-2-resources['allowance']['last_percent'],s.backup_repository,s.backup_branch,runtime_path=s.runtime,owner_instruction=instruction,window_seconds=s.window_seconds,weekly_ceiling=s.weekly_ceiling,cpu_ceiling=s.cpu_ceiling)
 receipt=dict(version='lab-control-v1',spec=asdict(s),spec_sha256=sha(spec_path),source=source,definition_sha256=sha(Path(s.root)/'definition.json'),runtime_sha256=s.runtime_sha256,prepared_at=time.time(),fresh_scientific_history=True)
 write(Path(s.root)/'CONTROL_SPEC.json',receipt,True)
 validate_manifest(s.root,d)
 return dict(root=s.root,prepared=True,source=source,model_calls=0,numerical_jobs=0)


def validate(root,*,require_fresh=True):
 from .manifest import validate as validate_manifest
 from experiments.cloud_role_runner_v1.runtime import load_pinned
 root=Path(root).resolve();control=read(root/'CONTROL_SPEC.json');s=Spec.parse(control['spec'])
 if str(root)!=str(Path(s.root).resolve()) or control['source']!=source_identity():raise ValueError('Prepared root/source identity changed')
 d=pinned(root/'definition.json',control['definition_sha256']);load_pinned(s.runtime,s.runtime_sha256);validate_manifest(root,d)
 if d['runtime']!=s.runtime or d['limits']['cpu_seconds']!=s.cpu_ceiling or d['limits']['wall_seconds']!=s.window_seconds or d['owner_weekly_limit']!=s.weekly_ceiling or d['stop_dispatch_percent']!=s.weekly_ceiling-2:raise ValueError('Prepared limits/runtime differ from specification')
 pinned(s.authorization,s.authorization_sha256);pinned(s.preflight,s.preflight_sha256)
 if require_fresh:
  if any((root/x).exists() for x in ['START.json','LAUNCH.json','LAUNCH_ATTEMPT.json']):raise ValueError('Already started/attempted; explicit adjudication required, no retry')
  with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
   for table in ['calls','open_jobs','open_programs']:
    if db.execute('select 1 from '+table+' limit 1').fetchone():raise ValueError('Fresh scientific database required')
   started=db.execute("select value from meta where key='started'").fetchone()
   if started and json.loads(started[0]) is not None:raise ValueError('Clock already started')
 return dict(valid=True,root=str(root),source=control['source'],runtime_sha256=s.runtime_sha256)


def launch(root):
 root=Path(root).resolve()
 with (root/'launch.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verified=validate(root)
  from experiments.cloud_role_runner_v1.runtime import load_pinned
  if load_pinned(read(root/'definition.json')['runtime'])['synthetic']:raise ValueError('Synthetic runtime cannot launch a live study')
  write(root/'LAUNCH_ATTEMPT.json',dict(at=time.time(),validation=verified,no_retry=True),True)
  command=[sys.executable,'-m','experiments.srn_scaffolding_ab_v1.launch','--run-arm',str(root)]
  env=dict(os.environ,PYTHONPATH=str(PROJECT)+':'+str(PROJECT/'src'))
  with (root/'CONTROLLER.log').open('xb') as log:
   child=subprocess.Popen(command,cwd=PROJECT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  write(root/'LAUNCH.json',dict(at=time.time(),pid=child.pid,command=command,source_checkout=str(PROJECT),source_commit=verified['source']['commit']),True)
  from .status import project
  deadline=time.monotonic()+60
  while time.monotonic()<deadline and child.poll() is None:
   if (root/'START.json').exists() and (root/'HEARTBEAT.json').exists():
    s=project(root)
    if s['controller'].get('verified') and s['state'].get('status')=='running':break
   time.sleep(.1)
  else:return dict(launched=True,verified=False,pid=child.pid,reason='Retain launch evidence; no automatic retry or clock reset')
  command=[sys.executable,'-m','experiments.cloud_open_research_v1.table_companion','--run',str(root),'--stop-file',str(root/'research_records/decision_support_v1/STOP_COMPANION')]
  with (root/'COMPANION.log').open('xb') as log:
   companion=subprocess.Popen(command,cwd=PROJECT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  write(root/'research_records/evidence_tables_v1/SERVICE_LAUNCH-control-v1.json',dict(at=time.time(),pid=companion.pid,command=command,controller_pid=child.pid),True)
  while time.monotonic()<deadline:
   status=project(root)
   if status['controller'].get('verified') and status['companion'].get('verified') and (status.get('backup') or {}).get('remote_push_succeeded'):
    write(root/'VERIFIED_LAUNCH.json',status,True)
    spec=Spec.parse(read(root/'CONTROL_SPEC.json')['spec'])
    if spec.current_pointer:
     pointer=Path(spec.current_pointer)
     if pointer.exists():write(pointer.parent/'pointer-history'/(pointer.name+'.'+str(time.time_ns())+'.json'),read(pointer),True)
     write(pointer,dict(at=time.time(),root=str(root),checkout=str(PROJECT),source_commit=verified['source']['commit'],arm='catalogue',fresh_scientific_history=True,weekly_ceiling=spec.weekly_ceiling,dispatch_stop=spec.weekly_ceiling-2,start=read(root/'START.json'),runtime=spec.runtime))
    return dict(launched=True,verified=True,pid=child.pid,companion_pid=companion.pid,current_pointer=spec.current_pointer)
   if child.poll() is not None or companion.poll() is not None:break
   time.sleep(.1)
  return dict(launched=True,verified=False,pid=child.pid,companion_pid=companion.pid,reason='Keep launch evidence and inspect health; pointer not advanced; no retry')


def health(root,state_directory,*,snapshot=None):
 from .status import project
 root=Path(root).resolve();folder=Path(state_directory).resolve()
 if folder==root or folder.is_relative_to(root) or root.is_relative_to(folder):raise ValueError('Monitor state must be separate from scientific run')
 s=project(root) if snapshot is None else snapshot;folder.mkdir(parents=True,exist_ok=True)
 with (folder/'health.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);path=folder/'health.json';previous=read(path) if path.exists() else dict(root=str(root),issues={})
  if previous['root']!=str(root):raise ValueError('Monitor directory belongs to a different run')
  issues={}
  for role in ['controller','companion']:
   if s.get(role+'_expected') and not s[role].get('verified'):issues[role+'_unavailable']=dict(kind=role+'_unavailable')
  status=s.get('state',{}).get('status')
  if status in ['blocked','failed']:issues['blocked']=dict(kind='blocked',error=s['state'].get('error'),round=s['state'].get('round'),phase=s['state'].get('phase'))
  if s.get('unknown_calls'):issues['unknown_usage']=dict(kind='unknown_usage',calls=s['unknown_calls'])
  active=status=='running'
  expected={}
  if (root/'CONTROL_SPEC.json').exists():
   held=sum(read(root/'CONTROL_SPEC.json')['spec']['expected_CPU_holds'].values())
   expected={'inherited_unknown_preflight_CPU':held} if held else {}
  elif (root/'definition.json').exists():
   inherited=read(root/'definition.json').get('quota_provenance',{}).get('inherited_resources',{}).get('holds',[])
   expected={'inherited_unknown_preflight_CPU':sum(c['reserved'] for c in inherited)} if inherited else {}
  pending=[c for c in s.get('pending_CPU',[]) if c.get('id') not in expected or c.get('reserved')!=expected[c['id']] or c.get('actual') is not None]
  if not active and pending:issues['unknown_CPU']=dict(kind='unknown_CPU',reservations=pending)
  heartbeat=s.get('state',{}).get('heartbeat')
  if active and isinstance(heartbeat,(int,float)) and s['at']-heartbeat>1800:issues['stalled']=dict(kind='stalled',round=s['state'].get('round'),phase=s['state'].get('phase'))
  backup=s.get('backup');round=s.get('state',{}).get('round')
  if active and isinstance(round,int) and round>1 and (not backup or backup.get('remote_push_succeeded') is not True):issues['backup']=dict(kind='backup',round=round)
  backed_round=backup.get('round_label') if backup else None
  if active and isinstance(round,int) and isinstance(backed_round,int) and round>backed_round+1:issues['backup']=dict(kind='backup',round=round,last_backed_round=backed_round)
  events=[v for k,v in issues.items() if previous['issues'].get(k)!=v]
  for key in previous['issues'].keys()-issues.keys():events.append(dict(kind='recovered',issue=key))
  complete=s.get('drained') and not s.get('unknown_calls') and not pending and not s.get('active_jobs')
  if complete and not previous.get('completion_claimed'):events.append(dict(kind='completed'));previous['completion_claimed']=True
  write(path,dict(root=str(root),at=s['at'],issues=issues,completion_claimed=previous.get('completion_claimed',False)))
 return dict(status=s,events=events,completion_eligible=bool(complete),scientific_read_only=True,notice='Events are claimed atomically for one watcher; retain this journal if notification delivery fails. No repair, restart, usage reconciliation or scientific verdict is performed.')


def health_current(pointer,state_root):
 """One watcher follows the owner-maintained pointer; no clock/cap copied here."""
 value=read(pointer);root=Path(value['root']).resolve()
 key=hashlib.sha256(str(root).encode()).hexdigest()[:24]
 return health(root,Path(state_root)/key)
