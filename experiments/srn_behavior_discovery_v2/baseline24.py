"""Fresh 24h behavior-only SRN baseline over the existing full open manager."""
import argparse,json,os,shutil,sqlite3,time
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.budget import BudgetError
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from experiments.cloud_open_research_v1 import manager,engine,evidence,records,research_cycle,durable_backup
from experiments.cloud_open_research_v1.planning import schema_for,PROPOSERS
from experiments.cloud_open_research_v1.evidence import _program_view
from experiments.known_result_benchmark_v1.lab import Pilot
from experiments.known_result_benchmark_v1.reproduction import readable_tree
from .protocol import PATTERNS,INTERFACE,cases,safe_prompt

CHECKPOINT=Path('/workspace/work/srn-behavior-discovery-v2/evidence-review-v2/CORRECTION_FINISHED.json')
RUNTIME=Path('/workspace/lab-restart-assets/role-runtime-v4-prompt-advisory/RUNTIME.json')
BACKUP=Path('/workspace/srn-baseline24-scientific-backup-v1')
TASKS=dict(open_initialization='Independently propose a minimal SRN explanation and implementation, considering learning sensitivities.',open_learning='Independently consider learning dynamics, schedules and a competing explanation.',open_capacity='Independently consider minimal capacity and input representations, avoiding unnecessary complexity.',open_alternative='Independently challenge the preferred explanation and propose a discriminating minimal SRN account.')
GUIDANCE='''This is a full fresh baseline, not a two-loop pilot. Choose the smallest informative experiments and progress beyond code reviews into empirical tests. Where a hypothesis depends on parameters, choose consequential variables and run cheap coarse parameter sweeps rather than drawing conclusions from one setting. Consider interactions; one-variable-at-a-time tests can miss them. Use logarithmic spacing when justified by the variable. Refine informative regions, counterbalance seed and starting order, retain learning failures and signed negative effects. First verify that an implementation runs, then batch independent trials. A sweep can be a sequence of bounded jobs or a documented within-job experiment; save every configuration, seed, trace and checkpoint where feasible. Increasing throughput is useful when experiments discriminate hypotheses, not merely to increase job counts. Do not supply a fake switching penalty, change the behavioral target or interpret failure to learn as separation.
PI returns up to four plans, each with action/program/parent/cpu_seconds/wall_seconds/request_json/research_log/reason/outcomes. request_json is a JSON OBJECT STRING whose keys are passed directly to run. Budgets: CPU1..600seconds, wall2..900seconds and wall>=CPU. Use pilot/full/extend/analyze/develop/defer/stop. Full means exploratory, never confirmation. Existing completed identical requests are reused; distinct seeds/orders/settings produce new experiments. Extend uses a completed parent job's read-only checkpoint. Failed or unknown work is never automatically replayed. Known metered local format or plan errors produce feedback for a new coherent plan; unknown usage/cleanup/isolation blocks dispatch.
For develop, set a fresh program ID and request_json.source_program to the existing ID, plus a narrow patch_task. Authors return anchored patches when using the open_patch role; preserve unchanged functions, exact base_source_sha256 and report deferred work. Patches allow up to four edits and24000total old/new characters. Larger ideas can use successive coherent revisions; this does not limit scientific methods. Initial author roles return complete executable source once, with a unique program id matching their role. No baseline scientific code is available.
For analyze, select parent=<completed job id> and request_json.artifact=<filename> or files=[explicit filenames]. Use question/analysis_task to state the decision-relevant uncertainty. Large JSON is indexed honestly: retrieve json_path (list of keys/indices), offset/limit pages as needed. A filename/catalog is not its full contents. Use source_symbols/include_helpers or include_source/source_offset/source_limit for targeted source audits. Cached reviews are available; give question and reanalysis_reason for a genuinely new question on the same evidence.
Read evidence_board, review_memory, repair feedback and pending_assessments. Fill prospective research_log for every plan: prior empirical observations with IDs, changes, rationale, predicted metric effects and interpretation criteria. Assess completed experiments in existing critic/PI turns; keep observations separate from interpretation. Missing evidence is unknown, not zero or a falsified hypothesis. Use saved records before rerunning. For switching, distinguish same-weight context differences from switched-versus-repeated controls, and define hidden-state/reset policy. For learning selectivity, inspect both active and inactive loss changes and starting losses, controls and persistence with remaining loss headroom. No quantitative acceptance threshold or new probe task is implied.
Stop only when the investigation should conclude, or external resource/deadline rules require it; an uninformative branch is not by itself a reason to stop the whole investigation. The host retains evidence and enforces safety/accounting. The time window and percentage budget are not editable by any role. Context size recommendations are advisory; use focused retrieval to conserve usage. Return only schema-valid JSON.'''


def make_prompt(role,context,guidance):
 task=TASKS.get(role,'Assess actual available evidence and plan the cheapest informative next step.' if role=='open_pi' else 'Critically assess predictions, controls, supplied measurements and remaining uncertainty.')
 if role.startswith('open_patch_'):task='Return anchored edits for the supplied exact source and requested patch_task; do not return an entire replacement program.'
 elif role.startswith('open_revision_'):task='Return a complete runnable program for the supplied coherent revision request.'
 elif role.startswith('open_review_'):task='Analyze only the actually supplied saved evidence/source and answer its specific question; state incomplete coverage honestly.'
 prompt=PATTERNS+'\n'+INTERFACE+'\n'+GUIDANCE+'\nROLE '+role+': '+task+'\nOWNER MESSAGES '+json.dumps(guidance)+'\nCONTEXT '+json.dumps(context,separators=(',',':'))
 from experiments.srn_scaffolding_ab_v1.protocol import neutralize
 prompt=neutralize(prompt,context)
 safe_prompt(prompt);return prompt


def prepare(root,*,checkpoint_path=CHECKPOINT,runtime_path=RUNTIME,backup_repository=BACKUP):
 root=Path(root).resolve();root.mkdir(mode=0o700,exist_ok=False);previous=read(checkpoint_path);allowance=previous['weekly_allowance'];runtime=read(runtime_path);project=Path(__file__).resolve().parents[2]
 source=root/'source';source.mkdir();shutil.copytree(project/'experiments/worker_isolation_preflight_v1',source/'experiments/worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'));readable_tree(source)
 limits=dict(c.LIMITS,wall_seconds=86400,cpu_seconds=345600)
 ceiling=allowance['spent']+max(0,50-allowance['last_percent'])
 definition=dict(version='cloud-development-search-v1',new_run=True,baseline_version='srn-behavior-baseline24-v1',experiment_protocol='open-research-v1',output_root=str(root),limits=limits,runtime=str(Path(runtime_path).resolve()),runtime_sha256=sha(runtime_path),numerical_image=runtime['image'],dependencies='/workspace/lab-restart-assets/python-deps',source_hashes={str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')},controller_hashes={str(p.relative_to(project)):sha(p) for p in (project/'experiments/cloud_development_search_v1').glob('*.py')},open_source_hashes={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')},usage_budget_mode='weekly_percentage',aggregate_token_cap=None,percentage_budget_owner_approved=True,percentage_policy_version='weekly-total-ceiling-v2',weekly_baseline=58,owner_weekly_limit=50,stop_dispatch_percent=48,weekly_max_percentage_points=ceiling,weekly_cumulative_dispatch_stop=max(0,ceiling-2),weekly_limit_owner_approval=dict(total_weekly_ceiling=50,inherited_allowance=allowance),quota_provenance=dict(source=str(checkpoint_path),checkpoint=allowance,sha256=sha(checkpoint_path),no_allowance_reset=True),max_rounds=1000,numerical_workers=4,finish_active_grace_seconds=900,revision_protocol='anchored-patch-v1',evidence_throughput_version='evidence-throughput-v1',research_cycle_version=research_cycle.VERSION,research_records_version=records.VERSION,evaluation_file='EVALUATION.json',evaluation_version='behavior-only-ab-baseline-v1',evaluation_output_directory='open_evaluations',evaluation_contract='Four-symbol next-token probabilities on identical supplied A/B prefixes only. No C/no-context/mixed target is included in this paper-behavior baseline. Loss is primary. Development-only, not held-out-item validation.',communication_enabled=True,custom_role_snapshot_maintenance=True,new_role_model='gpt-6.1-sol',new_role_thinking='medium',model_activation_policy='agent_choice_within_minimal_SRN_for_separate_behavioral_baseline',confirmation_authorized=False,durable_backup=dict(repository=str(backup_repository),github_config='/workspace/private-lab-github-v2',branch='srn-behavior-baseline24-archive-v1'))
 for name in ['TRAINING.json','EVALUATION.json']:write(root/name,cases(),True)
 write(root/'PRIOR_EVIDENCE.json',dict(interpretation='Fresh behavior-only baseline. Prior results and model recipes deliberately withheld; scientific baseline contains trusted isolation probes only.'),True)
 definition.update(training_sha256=sha(root/'TRAINING.json'),evaluation_sha256=sha(root/'EVALUATION.json'),prior_evidence_sha256=sha(root/'PRIOR_EVIDENCE.json'))
 write(root/'definition.json',definition,True)
 write(root/'AUTHORIZATION.json',dict(prepared_at=time.time(),user_instruction='Full baseline test,50percent limit,24hours; let it rip',scope='new cohort; previous deadlines and ledgers preserved',inherited_allowance=allowance,unknown_preflight_CPU_seconds_retained=80),True)
 write(root/'BASELINE_PROTOCOL.json',dict(scientific_prompt=PATTERNS,operational_contract=INTERFACE,generic_sweep_guidance=GUIDANCE,prior_results_supplied=False,paper_recipe_supplied=False,paper_code_available=False,agents_choose_sweep_variables=True,model_pretraining_blindness_unverifiable=True,initial_proposers=PROPOSERS,round_cap=1000,wall_seconds=86400,finish_active_grace_seconds=900,weekly_ceiling=50,dispatch_stop=48,optimizer_updates='program-reported, not independently metered'),True)
 store=open_usage_store(root/'data',definition)
 try:
  engine.install(store);evidence.install(store);store.set('definition',definition);store.set('weekly_allowance',allowance);store.set('manual_checkpoints',False);store.reserve_cpu('inherited_unknown_preflight_CPU',80);store.control('ready')
 finally:store.close()
 c.state(root,status='ready',round=1,phase='prepared',deadline=None)
 return definition


def can_continue(status,receipt,new_cpu_unknown):
 return status=='reconciled' and not new_cpu_unknown and receipt.get('resources_removed') is True and receipt.get('effective_configuration_verified') is True and receipt.get('isolation',{}).get('passed') is True


class BaselineRoles(Pilot):
 def guard(self):
  definition=self.store.get('definition') or {}
  if definition.get('closed_output_continuation'):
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


def run(root,*,resume_prestart=False,resume_repair=False,resume_owner=False):
 root=Path(root).resolve();definition=read(root/'definition.json');store=open_usage_store(root/'data',definition)
 if resume_owner:
  auth=read(root/'OWNER_CONTINUATION.json')
  if auth.get('user_authorized') is not True or sha(root/'definition.json')!=auth['definition_sha256'] or store.get('started')!=auth['original_started'] or time.time()>=auth['deadline']:raise ValueError('Owner continuation invalid or expired')
  if (root/'OWNER_CONTINUATION_LAUNCH.json').exists():raise ValueError('Owner continuation already launched')
  deadline=auth['deadline']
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
  store.set('started',window_started);store.control('running')
  write(root/'START.json',dict(started_at=window_started,cohort_started_at=now,deadline=deadline,completion_grace_ends=deadline+900,pid=os.getpid(),scope='new cohort under inherited window' if 'resource_window_started_at' in definition else definition.get('resource_scope','fresh authorized24hour baseline')),True)
 c.state(root,status='running',round=store.get('open_next_round') or 1,phase='starting',deadline=deadline)
 roles=BaselineRoles.__new__(BaselineRoles);roles.root=root;roles.runtime=read(definition['runtime']);roles.limits=definition['limits'];roles.store=store;roles.deadline=deadline;roles.cumulative_stop=definition['weekly_cumulative_dispatch_stop'];roles.auth=read(root/'AUTHORIZATION.json');roles.dispatch_percent=definition.get('stop_dispatch_percent',48)
 def call(role,context,number):
  if definition.get('role_tail_admission_buffer_seconds') and deadline-time.time()<definition['role_tail_admission_buffer_seconds']:raise BudgetError('Role admission closed for active-work drain before deadline')
  engine.storage_guard(root,extra_bytes=3*(Path(roles.runtime['source'])/'codex').stat().st_size)
  label='round-%04d-%s'%(number,role);c.state(root,status='running',round=number,phase=role)
  local=dict(context)
  if role in ['open_critic','open_pi']:
   local['source_previews']=[_program_view(json.loads(row['value']),{'include_source':True,'source_limit':9000}) for row in store.db.execute('select value from open_programs order by rowid desc limit 4')]
  from experiments.cloud_development_search_v1.messaging import freeze_guidance
  guidance=freeze_guidance(root,label,role);prompt=make_prompt(role,local,guidance)
  try:return roles.call(label,schema_for(role),prompt,True)
  except Exception as error:
   allowance=store.get('weekly_allowance')
   row=store.db.execute('select status from calls where id=?',(label,)).fetchone();p=root/'calls'/(label+'-exec')/'RECEIPT.json';receipt=read(p) if p.exists() else {};unknown=store.db.execute("select 1 from cpu where status!='reconciled' and id!='inherited_unknown_preflight_CPU'").fetchone()
   if definition.get('closed_output_continuation') and row and row['status']=='unknown':
    from experiments.cloud_open_research_v1.role_recovery import eligible_output_failure,reopen
    if eligible_output_failure(root,label):
     reopen(root,definition,store)
     raise c.RecoverableRoleError('Provider output limit; failed response retained and never replayed. Use a smaller anchored change or saved-data table query; actual usage unknown and reservation retained.') from error
   retained=set(r['id'] for r in store.db.execute("select id from calls where status!='reconciled'"))
   if unknown or (retained and not definition.get('closed_output_continuation')):raise RuntimeError('Unknown role usage/CPU retained, including at deadline; no further dispatch') from error
   if time.time()>=deadline or allowance['last_percent']>=definition.get('stop_dispatch_percent',48) or allowance['spent']>=roles.cumulative_stop:raise BudgetError('Baseline deadline or percentage dispatch boundary reached') from error
   if can_continue(row['status'] if row else None,receipt,bool(unknown)):
    raise c.RecoverableRoleError('Known metered role response error preserved; no replay: '+type(error).__name__+': '+str(error)[:500]) from error
   raise
 result=None
 try:
  result=manager.run(root,None,call=call)
  if result['status']=='completed':store.control('stopped')
  write(root/('OWNER_CONTINUATION_FINISHED.json' if resume_owner else 'FINISHED.json'),dict(status=result['status'],at=time.time(),deadline=deadline,usage=store.totals(),weekly_allowance=store.get('weekly_allowance'),model='gpt-6.1-sol',thinking='medium'),True)
  durable_backup.checkpoint(root,store,'final',definition['durable_backup']);return result
 except BaseException as error:
  write(root/('OWNER_CONTINUATION_BLOCKED.json' if resume_owner else 'REPAIR_BLOCKED-v1.json' if resume_repair else 'RESUME_BLOCKED.json' if resume_prestart else 'BLOCKED.json'),dict(at=time.time(),error=str(error)[:1000],usage=store.totals(),deadline=deadline,no_automatic_retry=True),True);raise
 finally:store.close()


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--out',required=True);p.add_argument('--resume-prestart',action='store_true');p.add_argument('--resume-repair',action='store_true');a=p.parse_args();prepare(a.out) if a.action=='prepare' else run(a.out,resume_prestart=a.resume_prestart,resume_repair=a.resume_repair)
