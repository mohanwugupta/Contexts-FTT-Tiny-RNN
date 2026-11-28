"""Offline preparation of one inherited-clock, individually approved recovery.

Only the known first-login setup failure is eligible. The original stopped tree
is never opened as a writable SQLite database or changed. No provider operations.
"""
import json,math,shutil,sqlite3,tempfile,time
from pathlib import Path
from .agent import guard_campaign
from .contract import remaining,save,sha
from . import rehearsal as r

PHASE='specialist_initialization'

def manifest(root):
 result={}
 for p in root.rglob('*'):
  if p.is_symlink():raise ValueError('Recovery source contains a symlink')
  if p.is_file():
   if p.name=='auth.json':raise ValueError('Authentication cannot be copied into recovery evidence')
   result[str(p.relative_to(root))]=sha(p)
 return result

def _runtime(value):
 if value.get('synthetic') or json.loads((Path(value['directory'])/'RUNTIME.json').read_text())!=value:raise ValueError('Live-pinned runtime identity required')
 if sha(value['codex_path'])!=value['codex_sha256']:raise ValueError('Installed executable changed')
 for name,h in value['source_hashes'].items():
  if sha(Path(value['source'])/name)!=h:raise ValueError('Runtime source changed')

def prepare_recovery(previous,out,previous_runtime,runtime):
 cpu_started=time.process_time()
 previous=Path(previous).resolve();out=Path(out).absolute();guard_campaign(previous);guard_campaign(out)
 if out.exists() or out.is_symlink() or any(p.is_symlink() for p in out.parents):raise ValueError('New canonical recovery destination required')
 if previous in out.parents or out in previous.parents:raise ValueError('Recovery and predecessor must be separate trees')
 definition=json.loads((previous/'definition.json').read_text())
 if definition.get('version')!='linux-native-rehearsal-v1' or definition.get('limits')!=r.LIMITS or json.loads((previous/'budgets.json').read_text())!=r.LIMITS:raise ValueError('Unchanged native rehearsal limits required')
 if definition.get('recovery'):raise ValueError('Only one versioned first-login recovery is supported')
 if definition.get('inputs')!=r.INPUTS:raise ValueError('Different scientific inputs')
 for name,h in r.INPUTS.items():
  if sha(Path(definition['evidence'])/name)!=h:raise ValueError('Evidence changed')
 _runtime(previous_runtime);_runtime(runtime)
 if sha(Path(previous_runtime['directory'])/'RUNTIME.json')!=definition['runtime_sha256']:raise ValueError('Wrong predecessor runtime')
 for key in ['image','socket','codex_sha256','launcher_sha256','proxy_environment_sha','TLS_verification']:
  if previous_runtime.get(key)!=runtime.get(key):raise ValueError('Runtime execution/trust identity changed: '+key)
 for key in ['codex','ca.pem','requirements.toml','managed_config.toml']:
  if previous_runtime['source_hashes'].get(key)!=runtime['source_hashes'].get(key):raise ValueError('Runtime policy or trust changed: '+key)
 attempt=previous/'attempts'/PHASE;login=json.loads((attempt/'login/RECEIPT.json').read_text());receipt=json.loads((previous/'receipts'/(PHASE+'.json')).read_text())
 if login.get('passed') is not False or login.get('mode')!='login' or login.get('error_type')!='TimeoutError' or login.get('reason')!='Call deadline/cancellation reached during setup; no model dispatched' or login.get('resources_removed') is not True:raise ValueError('Not the reviewed setup-only failure')
 if receipt.get('model_dispatch_attempted') is not False or receipt.get('call_id') is not None or receipt.get('provider_usage') is not None:raise ValueError('Possible model dispatch requires separate adjudication')
 if json.loads((attempt/'TRANSPORT.json').read_text())!=dict(receipts=[],native_accounted_cpu=0):raise ValueError('Different transport history')
 for name in ['PROCESS.json','ISOLATION.json']:
  if (attempt/'login/stage/output'/name).exists():raise ValueError('Process/isolation outcome requires separate adjudication')
 for p in (previous/'attempts').iterdir():
  if p.name!=PHASE:raise ValueError('Other role attempt exists')
 for mode in ['exec','quota']:
  if (attempt/mode).exists():raise ValueError('Later operation exists')
 for entry in json.loads((attempt/'login/DOCKER_COMMANDS.json').read_text()):
  args=entry.get('command',[])
  if entry.get('returncode')!=0 or ('start' in args and args[-1].endswith('-agent')):raise ValueError('Uncertain Docker history or role start')
 started=receipt['started'];remaining(started,r.LIMITS['wall_seconds'])
 if receipt['deadline']!=started+r.LIMITS['wall_seconds']:raise ValueError('Predecessor receipt deadline mismatch')
 before=manifest(previous)
 with tempfile.TemporaryDirectory(prefix='srn-recovery-review-') as td:
  snapshot=Path(td)/'snapshot';shutil.copytree(previous,snapshot)
  if manifest(snapshot)!=before or manifest(previous)!=before:raise ValueError('Predecessor changed during snapshot')
  # SQLite may replay WAL/checkpoint only on this private copy, never the source.
  s=r.RehearsalStore(snapshot,r.LIMITS)
  try:
   if s.get('phase')!='failed' or s.get('status')!='stopped' or s.get('started')!=started or s.get('agent_inflight'):raise ValueError('Not the terminal pre-dispatch ledger')
   for table in ['calls','steps','jobs','nodes','update_reservations']:
    if s.db.execute('SELECT count(*) FROM '+table).fetchone()[0]:raise ValueError('Existing agent/optimizer/research work requires separate adjudication')
   rows=s.db.execute('SELECT * FROM cpu').fetchall()
   for row in rows:
    if row['id']!='owner-'+PHASE or row['reserved']!=120 or row['status'] not in ['reserved','reconciled']:raise ValueError('Unexpected CPU history')
    if row['actual'] is not None and (not math.isfinite(row['actual']) or not 0<=row['actual']<=120):raise ValueError('Uncertain CPU history exceeds registered setup reserve')
   totals=s.totals()
   if totals['tokens'] or totals['reserved_tokens'] or totals['optimizer_steps']:raise ValueError('Existing usage holds require separate adjudication')
   held=max(0,120-totals['reserved_cpu_seconds'])
   if totals['cpu_seconds']+totals['reserved_cpu_seconds']+held+180+120>r.LIMITS['cpu_seconds']:raise ValueError('Insufficient inherited CPU capacity')
   remaining(started,r.LIMITS['wall_seconds'])
   if manifest(previous)!=before:raise ValueError('Predecessor changed during review')
   out.mkdir(parents=True,mode=0o700)
   # Retain exact failed evidence; the copied SQLite backup below is the only
   # ledger whose terminal status may be versioned into a pending new request.
   shutil.copytree(previous,out/'predecessor_evidence')
   db=sqlite3.connect(out/'campaign.sqlite')
   try:s.db.backup(db)
   finally:db.close()
  finally:s.close()
  recovery=dict(version='first-login-setup-recovery-v1',predecessor=str(previous),predecessor_hashes=before,predecessor_approval_sha=sha(previous/'requests'/(PHASE+'.json')),reason='separate setup/execution clocks and repair duplicate-mode receipt',started=started,deadline=started+r.LIMITS['wall_seconds'],additional_uncertain_CPU_hold=held,new_agent_calls=0,provider_usage=None)
  updated=definition|dict(code=r.code(),runtime_sha256=sha(Path(runtime['directory'])/'RUNTIME.json'),clock_policy='inherit_original_absolute_start_and_deadline',recovery=recovery)
  save(out/'definition.json',updated);save(out/'budgets.json',r.LIMITS);save(out/'RECOVERY_PREPARATION.json',recovery)
  s=r.RehearsalStore(out,r.LIMITS)
  try:
   # Explicit versioned correction in the successor only; never reopen source.
   with s.transaction():
    s.set('phase',PHASE);s.set('status','manual_checkpoint');s.event('versioned_pre_dispatch_recovery_prepared',recovery)
    if held:s.db.execute("INSERT INTO cpu VALUES('predecessor-unknown-preflight',?,NULL,'reserved')",(held,))
   packet=r.request(s,runtime)
  finally:s.close()
  if manifest(previous)!=before:raise ValueError('Predecessor changed; do not dispatch recovery')
  used=time.process_time()-cpu_started
  s=r.RehearsalStore(out,r.LIMITS)
  try:
   if used>120:s.control('stopped');raise ValueError('Recovery preparation exceeded its CPU reserve')
   s.db.execute("INSERT INTO cpu VALUES('recovery-preparation',120,?,'reconciled')",(used,));s.event('recovery_preparation_cpu',dict(actual=used,reservation=120))
  finally:s.close()
  save(out/'RECOVERY_PREPARATION_CPU.json',dict(CPU_seconds=used,CPU_reserve_seconds=120,new_agent_calls=0))
 return packet|dict(prepared=True,recovery=True,deadline=recovery['deadline'],limits=r.LIMITS,additional_uncertain_CPU_hold=held,new_agent_calls=0,next='manual_approval_of_new_request; no automatic retry')
