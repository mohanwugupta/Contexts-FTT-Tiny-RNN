"""Shared autonomous lifecycle, configured by a pinned Task and run definition."""
import argparse,json,os,time,sqlite3
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.budget import BudgetError
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from .role_client import RoleClient
from . import manager,engine,evidence,records,research_cycle,durable_backup
from .planning import schema_for,normalize_review_reply
from .evidence import _program_view
from experiments.srn_behavior_discovery_v2.protocol import safe_prompt

def call_label(definition,number,role):
 from research_search.common import identifier
 prefix=definition.get('role_call_prefix')
 if prefix:identifier(prefix)
 return (prefix+'-' if prefix else '')+'round-%04d-%s'%(number,role)


def can_continue(status,receipt,new_cpu_unknown):
 return status=='reconciled' and not new_cpu_unknown and receipt.get('resources_removed') is True and receipt.get('effective_configuration_verified') is True and receipt.get('isolation',{}).get('passed') is True


class LabRoles(RoleClient):
 prompt_validator=staticmethod(safe_prompt)
 def guard(self):
  definition=self.store.get('definition') or {}
  if definition.get('owner_timeout_exception'):
   from .owner_timeout_restart import validate
   self.store.check();validate(self.root,definition,self.store)
   if time.time()>=self.deadline:raise RuntimeError('Authorized continuation deadline reached')
  elif definition.get('closed_output_continuation'):
   from experiments.cloud_open_research_v1.role_recovery import validate
   self.store.check();validate(self.root,definition,self.store)
   if time.time()>=self.deadline:raise RuntimeError('Authorized continuation deadline reached')
  else:super().guard()
  if self.store.db.execute("select 1 from cpu where status!='reconciled' and id!='inherited_unknown_preflight_CPU'").fetchone():raise RuntimeError('New unknown CPU usage retained; no role dispatch')


def validate_repair_resume(root,definition,store):
 """Explicit continuation only; never reset start/accounting or replay work."""
 root=Path(root);start=read(root/'START.json');repair=read(root/'REPAIR_AUTHORIZATION-v1.json')
 if time.time()>=start['deadline']:raise ValueError('Original deadline expired')
 if (root/'REPAIR_RESUME-v1.json').exists():raise ValueError('Repair continuation already consumed')
 if repair.get('user_authorized') is not True or sha(root/'START.json')!=repair['start_sha256'] or sha(root/'definition.json')!=repair['corrected_definition_sha256']:raise ValueError('Repair inputs changed')
 if store.get('started')!=start['started_at'] or start['deadline']!=store.get('started')+store.limits['wall_seconds']:raise ValueError('Repair changed original time window')
 if read(root/'state.json').get('status')!='blocked':raise ValueError('Repair requires blocked state')
 if store.get('open_next_round')!=repair['next_round']:raise ValueError('Repair must use saved next round')
 if store.db.execute("SELECT 1 FROM calls WHERE status!='reconciled'").fetchone():raise ValueError('Repair has unreconciled model usage')
 if store.db.execute("SELECT 1 FROM open_jobs WHERE status!='completed'").fetchone():raise ValueError('Repair has unresolved numerical jobs')
 if store.db.execute("SELECT 1 FROM cpu WHERE status!='reconciled' AND id!='inherited_unknown_preflight_CPU'").fetchone():raise ValueError('Repair has unresolved CPU')
 if definition.get('owner_weekly_limit')!=50 or definition.get('stop_dispatch_percent')!=48:raise ValueError('Repair changed percentage policy')
 return start['deadline']


def run(root,*,resume_prestart=False,resume_repair=False,resume_owner=False,resume_input_repair=False,task=None):
 root=Path(root).resolve();definition=read(root/'definition.json')
 if definition.get('run_manifest'):
  from .manifest import validate
  validate(root,definition)
 store=open_usage_store(root/'data',definition)
 if definition.get('task_manifest'):
  from experiments.cloud_open_research_v1.tasks import Task
  task=Task.load(root,definition['task_manifest'])
 if task is None:
  from .tasks import baseline_task
  task=baseline_task()
 if resume_input_repair:
  auth=read(root/'INPUT_REPAIR_CONTINUATION.json');start=read(root/'START.json')
  if auth.get('user_authorized') is not True or sha(root/'definition.json')!=auth['definition_sha256'] or sha(root/'START.json')!=auth['START_sha256'] or store.get('started')!=start['started_at'] or auth['deadline']!=start['deadline'] or time.time()>=start['deadline']:raise ValueError('Input repair must preserve original study clock/source')
  if (root/'INPUT_REPAIR_LAUNCH.json').exists():raise ValueError('Input repair already launched; no replay')
  from .role_recovery import reopen
  reopen(root,definition,store);deadline=start['deadline']
  write(root/'INPUT_REPAIR_LAUNCH.json',dict(at=time.time(),pid=os.getpid(),deadline=deadline,next_round=store.get('open_next_round')),True)
 elif resume_owner:
  auth=read(root/'OWNER_CONTINUATION.json')
  if auth.get('user_authorized') is not True or sha(root/'definition.json')!=auth['definition_sha256'] or store.get('started')!=auth['original_started'] or time.time()>=auth['deadline']:raise ValueError('Owner continuation invalid or expired')
  if (root/'OWNER_CONTINUATION_LAUNCH.json').exists():raise ValueError('Owner continuation already launched')
  deadline=auth['deadline']
  if definition.get('owner_timeout_exception'):
   start=read(root/'START.json')
   if start['started_at']!=store.get('started') or start['deadline']!=deadline or start['deadline']!=store.get('started')+store.limits['wall_seconds']:raise ValueError('Owner timeout continuation changed original clock')
   from .owner_timeout_restart import validate
   validate(root,definition,store);store.set('status','running')
  else:
   from experiments.cloud_open_research_v1.role_recovery import reopen
   reopen(root,definition,store)
  write(root/'OWNER_CONTINUATION_LAUNCH.json',dict(at=time.time(),pid=os.getpid(),deadline=deadline,next_round=store.get('open_next_round')),True)
 elif resume_repair:
  deadline=validate_repair_resume(root,definition,store)
  write(root/'REPAIR_RESUME-v1.json',dict(at=time.time(),pid=os.getpid(),deadline=deadline,next_round=store.get('open_next_round'),start_sha256=sha(root/'START.json')),True)
 elif store.get('started') is not None:
  if not resume_prestart or not (root/'PRESTART_REPAIR.json').exists():raise ValueError('Fresh start or explicit verified prestart repair required; no silent restart')
  repair=read(root/'PRESTART_REPAIR.json');start=read(root/'START.json');deadline=start['deadline']
  if time.time()>=deadline or sha(root/'definition.json')!=repair['corrected_definition_sha256'] or store.get('started')!=start['started_at']:raise ValueError('Prestart repair changed inputs/time or expired')
  if store.db.execute('select 1 from calls').fetchone() or store.db.execute('select 1 from open_jobs').fetchone():raise ValueError('Prestart resume requires zero model calls and zero numerical jobs')
  if store.db.execute("select 1 from cpu where status!='reconciled' and id!='inherited_unknown_preflight_CPU'").fetchone():raise ValueError('Prestart resume has unresolved new CPU')
  write(root/'PRESTART_RESUME.json',dict(at=time.time(),deadline=deadline,pid=os.getpid(),prior_start_sha256=sha(root/'START.json'),zero_model_calls=True,zero_numerical_jobs=True),True)
 else:
  if resume_prestart:raise ValueError('Prestart repair requires the existing launch')
  now=time.time();window_started=definition.get('resource_window_started_at',now);deadline=window_started+store.limits['wall_seconds']
  if time.time()>=deadline:raise ValueError('Original admission deadline expired')
  if definition.get('admission_deadline',deadline)!=deadline:raise ValueError('Inconsistent inherited deadline')
  store.set('started',window_started)
  if definition.get('owner_timeout_exception'):
   from .owner_timeout_restart import validate
   validate(root,definition,store);store.set('status','running');store.event('owner_timeout_restart_started',dict(unknown_hold_unchanged=True))
  else:store.control('running')
  write(root/'START.json',dict(started_at=window_started,cohort_started_at=now,deadline=deadline,completion_grace_ends=deadline+900,pid=os.getpid(),scope='new cohort under inherited window' if 'resource_window_started_at' in definition else definition.get('resource_scope','fresh authorized24hour baseline')),True)
 c.state(root,status='running',round=store.get('open_next_round') or 1,phase='starting',deadline=deadline)
 roles=LabRoles.__new__(LabRoles);roles.root=root;roles.runtime=read(definition['runtime']);roles.limits=definition['limits'];roles.store=store;roles.deadline=deadline;roles.cumulative_stop=definition['weekly_cumulative_dispatch_stop'];roles.auth=read(root/'AUTHORIZATION.json');roles.dispatch_percent=definition.get('stop_dispatch_percent',48)
 def call(role,context,number):
  if definition.get('role_tail_admission_buffer_seconds') and deadline-time.time()<definition['role_tail_admission_buffer_seconds']:raise BudgetError('Role admission closed for active-work drain before deadline')
  engine.storage_guard(root,extra_bytes=3*(Path(roles.runtime['source'])/'codex').stat().st_size)
  label=call_label(definition,number,role);c.state(root,status='running',round=number,phase=role)
  local=dict(context)
  if role in ['open_critic','open_pi']:
   local['source_previews']=[_program_view(json.loads(row['value']),{'include_source':True,'source_limit':9000}) for row in store.db.execute('select value from open_programs order by rowid desc limit 4')]
  from experiments.cloud_development_search_v1.messaging import freeze_guidance
  guidance=freeze_guidance(root,label,role)
  from .prompt_transport import assemble
  review_packets=local.get('decision_loop',{}).get('pending',[]) if definition.get('deterministic_analysis_version')=='deterministic-analysis-v1' and definition.get('decision_loop_version')=='decision-loop-v1' and role in ['open_pi','open_critic'] else None
  if review_packets==[]:local['review_response_contract']=dict(no_pending_reports=True,host_owned_field='analysis_dispositions' if role=='open_pi' else 'analysis_checks',instruction='No analyst reports are pending. The wire schema omits the empty report-review field; the host supplies [] deterministically. Experimental assessments remain separate and unchanged.')
  prompt=assemble(root,label,task,role,local,guidance)
  evidence_ids=None
  if definition.get('deterministic_analysis_version')=='deterministic-analysis-v1' and role.startswith('open_review_owner_'):
   from .evidence_registry import entries
   owner=local['analysis_owner'];evidence_ids=[e['id'] for e in owner.get('evidence_index',[])]+[e['id'] for e in entries(root,owner['id'])]
   if owner.get('initial_context'):evidence_ids.append(owner['initial_evidence_id'])
  try:
   reply=roles.call(label,schema_for(role,decision_loop=definition.get('decision_loop_version')=='decision-loop-v1',question_fidelity=definition.get('question_fidelity_version')=='question-fidelity-v1',review_packets=review_packets,evidence_ids=evidence_ids),prompt,True)
   return normalize_review_reply(role,reply,review_packets)
  except Exception as error:
   allowance=store.get('weekly_allowance')
   row=store.db.execute('select status from calls where id=?',(label,)).fetchone();p=root/'calls'/(label+'-exec')/'RECEIPT.json';receipt=read(p) if p.exists() else {};unknown=store.db.execute("select 1 from cpu where status!='reconciled' and id!='inherited_unknown_preflight_CPU'").fetchone()
   if definition.get('closed_output_continuation') and row and row['status']=='unknown':
    from experiments.cloud_open_research_v1.role_recovery import eligible_output_failure,reopen
    if eligible_output_failure(root,label):
     reopen(root,definition,store)
     raise c.RecoverableRoleError('Provider output limit; failed response retained and never replayed. Use a smaller anchored change or saved-data table query; actual usage unknown and reservation retained.') from error
   from experiments.cloud_role_runner_v1.execution_trace import failure_kind
   failure=failure_kind(receipt)
   diagnostic=dict(call_id=label,role=role,round=number,failure_kind=failure,timed_out=receipt.get('timed_out'),CLI_returncode=receipt.get('process',{}).get('CLI_returncode'),resources_removed=receipt.get('resources_removed'),isolation_passed=receipt.get('isolation',{}).get('passed'),actual_token_usage_not_inferred=True,receipt='calls/'+label+'-exec/RECEIPT.json')
   try:write(root/'research_records/transport_failures'/(label+'.json'),diagnostic,True)
   except OSError:pass
   retained=set(r['id'] for r in store.db.execute("select id from calls where status!='reconciled'"))
   if definition.get('owner_timeout_exception'):
    from .owner_timeout_restart import validate
    try:retained-=validate(root,definition,store)
    except ValueError as hold_error:raise RuntimeError(label+': '+failure+'; new or changed unknown usage retained; no further dispatch') from error
   if unknown or (retained and not definition.get('closed_output_continuation')):raise RuntimeError(label+': '+failure+'; unknown role usage/CPU retained, including at deadline; no further dispatch') from error
   if time.time()>=deadline or allowance['last_percent']>=definition.get('stop_dispatch_percent',48) or allowance['spent']>=roles.cumulative_stop:raise BudgetError('Baseline deadline or percentage dispatch boundary reached') from error
   if can_continue(row['status'] if row else None,receipt,bool(unknown)):
    raise c.RecoverableRoleError('Known metered role response error preserved; no replay: '+type(error).__name__+': '+str(error)[:500]) from error
   raise
 result=None
 try:
  result=manager.run(root,None,call=call)
  if result['status']=='completed':store.control('stopped')
  write(root/('INPUT_REPAIR_FINISHED.json' if resume_input_repair else 'OWNER_CONTINUATION_FINISHED.json' if resume_owner else 'FINISHED.json'),dict(status=result['status'],at=time.time(),deadline=deadline,usage=store.totals(),weekly_allowance=store.get('weekly_allowance'),model='gpt-6.1-sol',thinking='medium'),True)
  durable_backup.checkpoint(root,store,'final',definition['durable_backup']);return result
 except BaseException as error:
  write(root/('INPUT_REPAIR_BLOCKED.json' if resume_input_repair else 'OWNER_CONTINUATION_BLOCKED.json' if resume_owner else 'REPAIR_BLOCKED-v1.json' if resume_repair else 'RESUME_BLOCKED.json' if resume_prestart else 'BLOCKED.json'),dict(at=time.time(),error=str(error)[:1000],usage=store.totals(),deadline=deadline,no_automatic_retry=True),True);raise
 finally:store.close()


# Historical import name; current execution has one implementation.
BaselineRoles=LabRoles
