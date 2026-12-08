"""Explicit85percent owner successor for a quota-stopped partial proposal stage.

The donor remains immutable. This is not automatic retry or a new scientific lab.
"""
import json,sqlite3,shutil,time,os,stat,re
from pathlib import Path
from research_search.common import read,write,sha
from . import records
TABLES=('calls','cpu','open_jobs','open_programs')
CONTROL={'definition.json','START.json','FINISHED.json','BLOCKED.json','state.json','DURABLE_BACKUP.json','RUN_MANIFEST.json','AUTHORIZATION.json'}

def rows(db):
 db.row_factory=sqlite3.Row
 return {table:[dict(r) for r in db.execute('select * from '+table+' order by rowid')] for table in TABLES}

def validate_worker_source_permissions(root,definition):
 baseline=Path(root).resolve()/'source'
 for rel,identity in definition.get('source_hashes',{}).items():
  if Path(rel).is_absolute() or '..' in Path(rel).parts:raise ValueError('Escaped worker source pin')
  path=baseline/rel
  if baseline.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(baseline) or not path.is_file() or sha(path)!=identity:raise ValueError('Pinned worker source missing, escaped or changed')
  if not path.stat().st_mode & stat.S_IROTH:raise ValueError('Pinned worker source is not readable by nonroot worker')
  for parent in path.parents:
   if not parent.is_relative_to(baseline):break
   if parent.is_symlink() or not parent.stat().st_mode & stat.S_IXOTH:raise ValueError('Pinned worker source directory is not traversable by nonroot worker')


def restore_worker_source_permissions(root,definition):
 """Expose only verified public worker source to the nonroot readonly mount."""
 baseline=Path(root).resolve()/'source';verified=[]
 for rel,identity in definition.get('source_hashes',{}).items():
  if Path(rel).is_absolute() or '..' in Path(rel).parts:raise ValueError('Escaped worker source pin')
  path=baseline/rel
  if baseline.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(baseline) or not path.is_file() or sha(path)!=identity:raise ValueError('Pinned worker source missing, escaped or changed')
  if any(p.is_symlink() for p in path.parents if p.is_relative_to(baseline)):raise ValueError('Symlink in worker source')
  verified.append(path)
 # Validate the complete pin set before changing modes. Do not chmod the run
 # root, private state, metadata, unpinned source or any original donor file.
 for path in verified:
  path.chmod(0o644)
  for parent in path.parents:
   if not parent.is_relative_to(baseline):break
   parent.chmod(0o755)
 return [str(p.relative_to(baseline)) for p in verified]


def copy_cli_snapshots(previous,root,runtime_path):
 """Copy only the verified static CLI binary, never an agent/private directory."""
 previous=Path(previous).resolve();root=Path(root).resolve()
 expected=read(runtime_path)['source_hashes']['codex']
 if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('Invalid CLI identity')
 cache=root/'runtime_cache'/expected/'codex';copied=[];prestart=[]
 for receipt in sorted((root/'calls').glob('*/RECEIPT.json')):
  saved=read(receipt)
  if saved.get('resources_removed') is not True:continue
  rel=receipt.relative_to(root).parent/'stage/source/codex';source=previous/rel
  if not source.exists() and not source.is_symlink():
   lineage=previous/'research_records/owner_ceiling85/original/LINEAGE.json'
   if lineage.exists():
    prior=records.unseal(lineage);ancestor=Path(prior['previous_root']).resolve()
    if sha(ancestor/'data/campaign.sqlite')!=prior['previous_ledger_sha256']:raise ValueError('Original donor ledger identity differs')
    ancestor_receipt=ancestor/receipt.relative_to(root)
    if ancestor_receipt.exists() and sha(ancestor_receipt)==sha(receipt):source=ancestor/rel
  if not source.exists() and not source.is_symlink():
   if saved.get('failure_stage')=='setup' and saved.get('role_start_requested') is False and saved.get('execution_wall_seconds')==0:
    prestart.append(str(rel));continue
   raise ValueError('Historical CLI snapshot unavailable; no provenance is invented')
  if source.is_symlink() or source.resolve()!=source or not stat.S_ISREG(source.stat().st_mode) or sha(source)!=expected:raise ValueError('Historical CLI snapshot identity differs')
  if not cache.exists():
   cache.parent.mkdir(parents=True,exist_ok=True,mode=0o700);shutil.copyfile(source,cache);cache.chmod(0o555)
  if sha(cache)!=expected:raise ValueError('Successor CLI cache identity differs')
  destination=root/rel;destination.parent.mkdir(parents=True,exist_ok=True);os.link(cache,destination);copied.append(str(rel))
 proof=dict(binary_sha256=expected,verified_completed_snapshot_paths=copied,missing_prestart_paths=prestart,credentials_read_or_copied=False,static_binary_only=True)
 records.seal(root/'research_records/owner_ceiling85/CLI_SNAPSHOTS.json',proof)
 return proof


def clone_history(previous,root,*,allow_snapshot_failure=False,timeout_exception=None):
 from .status import project
 from .durable_backup import selected_files
 previous=Path(previous).resolve();root=Path(root).resolve();status=project(previous)
 snapshot_failure=(allow_snapshot_failure and status['state'].get('status')=='blocked' and status['state'].get('phase')=='open_failure' and read(previous/'BLOCKED.json').get('error')=='Runtime snapshot integrity failure: Missing CLI snapshot for completed execution' and not status['controller'].get('alive',False) and not status['companion'].get('alive',False))
 timeout_restart=False
 if timeout_exception:
  from .owner_timeout_restart import validate_rows,validate_evidence
  with sqlite3.connect((previous/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
   db.row_factory=sqlite3.Row
   validate_rows(timeout_exception,[dict(r) for r in db.execute("select * from calls where status!='reconciled' order by rowid")],[dict(r) for r in db.execute("select * from cpu where status!='reconciled' order by id")])
  validate_evidence(previous,timeout_exception)
  if sha(previous/'data/campaign.sqlite')!=timeout_exception['previous_ledger_sha256'] or status['controller'].get('alive') or status['companion'].get('alive') or status['state'].get('status')!='blocked':raise ValueError('Timeout donor must be unchanged and services stopped')
  timeout_restart=True
 if not snapshot_failure and not timeout_restart:
  if not status['drained'] or status['state'].get('phase')!='budget_boundary':raise ValueError('A drained quota-stopped proposal stage is required')
  if status['weekly_allowance']['last_percent']<read(previous/'definition.json')['stop_dispatch_percent']:raise ValueError('Previous phase did not reach quota dispatch stop')
 if (status['unknown_calls'] and not timeout_restart) or status['active_jobs']:raise ValueError('Unresolved original work; no successor')
 if len(status['pending_CPU'])!=1 or any(r['id']!='inherited_unknown_preflight_CPU' or r['reserved']!=320 or r['actual'] is not None for r in status['pending_CPU']):raise ValueError('New/changed unknown CPU; no successor')
 if status['state'].get('round')!=1 or (previous/'open_rounds/1/DECISION.json').exists():raise ValueError('Only partial initial-proposal continuation is supported')
 original_sha=sha(previous/'data/campaign.sqlite')
 with sqlite3.connect((previous/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  original_rows=rows(db)
  completed=[r for r in original_rows['calls'] if r['status']=='reconciled']
  if original_rows['open_jobs'] or not 1<=len(completed)<=4 or len(original_rows['calls'])!=len(completed)+(1 if timeout_restart else 0):raise ValueError('Expected reconciled partial proposals only, with no numerical work')
  expected=[role for role in ['open_initialization','open_learning','open_capacity','open_alternative'] if (previous/'open_rounds/1'/(role+'.json')).exists()]
  if len(expected)!=len(completed):raise ValueError('Proposal/call counts differ')
  for role in expected:
   call_ids=[r['id'] for r in original_rows['calls'] if r['id'].endswith('round-0001-'+role)]
   if len(call_ids)!=1:raise ValueError('Proposal has ambiguous call lineage')
   call_id=call_ids[0]
   receipt=read(previous/'calls'/(call_id+'-exec')/'RECEIPT.json')
   if not (receipt.get('passed') and receipt.get('resources_removed') and receipt.get('effective_configuration_verified') and receipt.get('isolation',{}).get('passed')):raise ValueError('Completed proposal lacks validated isolation/cleanup receipt')
   phase=read(previous/'open_rounds/1'/(role+'.json'));reply=read(previous/'replies'/(call_id+'.json'))
   if phase.get('reply')!=reply.get('reply') or reply.get('call_id')!=call_id:raise ValueError('Cached role/call identity differs')
  if root.exists():raise ValueError('Fresh successor root required')
  root.mkdir(mode=0o700,parents=True);archive=root/'research_records/owner_ceiling85/original';archive.mkdir(parents=True)
  for source in selected_files(previous):
   rel=source.relative_to(previous)
   target=(archive/rel if len(rel.parts)==1 and source.name in CONTROL else archive/'prior_owner_records'/Path(*rel.parts[2:]) if rel.parts[:2]==('research_records','owner_ceiling85') else root/rel)
   target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
  restore_worker_source_permissions(root,read(previous/'definition.json'))
  for rel in ['research_records/decision_support_v1/STOP_COMPANION','research_records/evidence_tables_v1/FINISHED.json','research_records/evidence_tables_v1/HEARTBEAT.json']:
   p=root/rel
   if p.exists():
    archived=archive/'service_controls'/rel;archived.parent.mkdir(parents=True,exist_ok=True);p.rename(archived)
  copy_cli_snapshots(previous,root,read(previous/'definition.json')['runtime'])
  (root/'data').mkdir(exist_ok=True)
  with sqlite3.connect(root/'data/campaign.sqlite') as destination:db.backup(destination)
 with sqlite3.connect(root/'data/campaign.sqlite') as db:
  if rows(db)!=original_rows:raise ValueError('Copied usage or work rows changed')
 if sha(previous/'data/campaign.sqlite')!=original_sha:raise ValueError('Original ledger changed')
 proof=dict(previous_root=str(previous),previous_ledger_sha256=original_sha,original_start=read(previous/'START.json'),original_finish=read(previous/'FINISHED.json') if (previous/'FINISHED.json').exists() else None,original_blocked=read(previous/'BLOCKED.json') if snapshot_failure or timeout_restart else None,cached_roles=expected,retained_rows=original_rows,scientific_lab_lineage='same lab, explicit successor phase; not an independent replicate')
 records.seal(archive/'LINEAGE.json',proof)
 return proof

def prepare(previous,root,control,owner_instruction,*,allow_snapshot_failure=False,timeout_exception=None,runtime_override=None):
 from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy
 from experiments.srn_scaffolding_ab_v1.launch import known_resources
 from .manifest import save,validate
 if not owner_instruction:raise ValueError('Explicit owner continuation instruction required')
 previous=Path(previous).resolve();root=Path(root).resolve();control=Path(control).resolve()
 resources=known_resources(control,{'inherited_unknown_preflight_CPU':320})
 if resources['allowance']['last_percent']>=83:raise ValueError('No remaining83percent dispatch allowance')
 if timeout_exception and timeout_exception.get('version') in ['owner-two-timeout-holds-v1','owner-three-timeout-holds-v1']:
  from .worker_access_successor import clone_saved_progress
  proof=clone_saved_progress(previous,root,timeout_exception)
 else:proof=clone_history(previous,root,allow_snapshot_failure=allow_snapshot_failure,timeout_exception=timeout_exception)
 old=read(previous/'definition.json');d=dict(old)
 if old.get('resource_window_started_at') or old['limits']['wall_seconds']!=1800:raise ValueError('Expected original30minute partial pilot')
 project=Path(__file__).resolve().parents[2]
 d.update(ResourcePolicy.catalogue85(resources['allowance'],owner_instruction).definition())
 d.update(output_root=str(root),role_call_prefix='audit85' if timeout_exception and timeout_exception.get('version')=='owner-three-timeout-holds-v1' else 'workerperm85' if timeout_exception and timeout_exception.get('version')=='owner-two-timeout-holds-v1' else 'relayfix85' if timeout_exception else 'restart85' if allow_snapshot_failure else 'ceiling85',resource_scope='Owner-authorized30minute continuation phase of same catalogue lab; original clock retained in lineage',owner_successor=dict(version='owner-ceiling85-v1',previous_root=str(previous),original_start_sha256=sha(previous/'START.json'),original_ledger_sha256=proof['previous_ledger_sha256'],user_authorized=True))
 d['quota_provenance']['inherited_resources']=resources
 if timeout_exception:
  records.seal(root/'research_records/owner_timeout_restart/EXCEPTION.json',timeout_exception)
  d['owner_timeout_exception']=sha(root/'research_records/owner_timeout_restart/EXCEPTION.json')
  for rel in timeout_exception['evidence_sha256']:
   target=root/rel
   if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(previous/rel,target)
 if runtime_override:
  runtime=read(runtime_override)
  if runtime['codex_sha256']!=read(old['runtime'])['codex_sha256'] or not all(sha(Path(runtime['source'])/name)==identity for name,identity in runtime['source_hashes'].items()):raise ValueError('Pinned restart runtime differs')
  d['runtime']=str(Path(runtime_override).resolve());d['runtime_sha256']=sha(runtime_override)
 d['open_source_hashes']={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')}
 d['controller_hashes']={str(p.relative_to(project)):sha(p) for p in (project/'experiments/cloud_development_search_v1').glob('*.py')}
 d['scaffolding_source_hashes']={str(p.relative_to(project)):sha(p) for p in (project/'experiments/srn_scaffolding_ab_v1').glob('*') if p.suffix in ['.py','.json','.md']}
 d['toolkit_source_hashes']={str(p.relative_to(project)):sha(p) for p in (project/'experiments/lab_tools_v1').glob('*') if p.suffix in ['.py','.json']}
 d['toolkit_source_hashes']['experiments/srn_human_matched_v1/audit.py']=sha(project/'experiments/srn_human_matched_v1/audit.py')
 write(root/'AUTHORIZATION.json',dict(at=time.time(),user_instruction=owner_instruction,weekly_ceiling=85,dispatch_stop=83,window_seconds=1800,new_time_phase_explicit=True,original_clock_unchanged=True,CPU_ceiling_unchanged=old['limits']['cpu_seconds'],same_scientific_lab=True,no_credit_or_provisioning=True),True)
 d['run_manifest']=save(root,d)
 write(root/'definition.json',d,True)
 with sqlite3.connect(control.as_uri()+'/data/campaign.sqlite?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row
  incremental=[dict(r) for r in db.execute("select * from cpu where id not in ('prior_reconciled_CPU','inherited_unknown_preflight_CPU')")]
  if any(r['status']!='reconciled' or r['actual'] is None for r in incremental):raise ValueError('Unresolved admission CPU')
 with sqlite3.connect(root/'data/campaign.sqlite') as db:
  db.execute('BEGIN IMMEDIATE')
  for r in incremental:db.execute('insert into cpu values(?,?,?,?)',tuple(r[k] for k in ['id','reserved','actual','status']))
  for key,value in dict(definition=d,weekly_allowance=resources['allowance'],status='ready',started=None).items():db.execute('insert or replace into meta values(?,?)',(key,json.dumps(value)))
  after=rows(db)
  if any(after[t]!=proof['retained_rows'][t] for t in ['calls','open_jobs','open_programs']):raise ValueError('Original work rows changed')
  if after['cpu'][:len(proof['retained_rows']['cpu'])]!=proof['retained_rows']['cpu']:raise ValueError('Original CPU rows changed')
  db.commit()
 write(root/'state.json',dict(status='ready',round=proof.get('next_round',1),phase='owner_successor_prepared',original_root=str(previous)),True)
 # Operator clock/cap update only; no scientific strategy or prior outcomes.
 message_id='owner-audit85-v1' if timeout_exception and timeout_exception.get('version')=='owner-three-timeout-holds-v1' else 'owner-workerperm85-v1' if timeout_exception and timeout_exception.get('version')=='owner-two-timeout-holds-v1' else 'owner-relayfix85-v1' if timeout_exception else 'owner-restart85-v2' if allow_snapshot_failure else 'owner-ceiling85'
 write(root/('communication/messages/'+message_id+'.json'),dict(id=message_id,at=time.time(),target='all',request_report=False,kind='guidance',persistent=True,text='Owner authorized continuing this same catalogue lab from saved work under total weekly ceiling85percent, dispatch stop83percent, and a new30minute phase. Completed proposal calls are cached, not rerun. CPU ceiling and scientific objective are unchanged. Actual phase deadline/remaining_wall_seconds govern.'),True)
 records.seal(root/'research_records/owner_ceiling85/PREPARED.json',dict(at=time.time(),source_checkout=str(project),original_ledger_sha256=proof['previous_ledger_sha256'],original_clock=proof['original_start'],new_phase_starts_at_actual_admission=True,cached_roles=proof['cached_roles'],preflight_CPU_added=incremental,original_rows_retained=True,CPU_ceiling_unchanged=True))
 validate(root,d)
 return d
