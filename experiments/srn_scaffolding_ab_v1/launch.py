"""One owner-authorized sequential A/B pilot, shared quota, no automatic retry."""
import argparse,contextlib,json,math,os,random,shutil,sqlite3,subprocess,time
from pathlib import Path
from research_search.common import read,write,sha
from .protocol import VERSION,payload,context as study_context
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from experiments.cloud_open_research_v1 import engine,evidence,records
from experiments.srn_human_matched_v1 import protocol as human
from experiments.srn_behavior_discovery_v2 import baseline24 as baseline

INSTRUCTION="Okay, yeah, go ahead and let's start with that AB pair. And let's cap it at 75% usage"
LITERATURE=dict(scope='shared_bounded_reference_library',instruction='On-demand host retrieval, same library in both arms: use action=defer, request_json={"literature_query":{"query":"your scientific question","limit":1,"offset":0}}. Select source_id to read a particular note; offset pages results. Results retain citations, source identity and reading level. This library contains curator notes grounded in primary abstracts/pages, not full papers or live web search. No fresh web search or full-paper reading may be claimed. You may record unanswered retrieval needs. No target paper or previous lab outcomes are included.')

def budget_policy(previous,allocation):
 from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy
 return ResourcePolicy.pair(previous,allocation,INSTRUCTION).definition()

def known_resources(root,expected_holds=None):
 root=Path(root).resolve()
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row
  if db.execute("select 1 from calls where status!='reconciled'").fetchone():raise ValueError('Unresolved model usage; no next arm')
  if db.execute("select 1 from open_jobs where status in ('running','unknown')").fetchone():raise ValueError('Unresolved numerical work; no next arm')
  allowance=json.loads(db.execute("select value from meta where key='weekly_allowance'").fetchone()[0])
  actual=db.execute("select coalesce(sum(actual),0) from cpu where status='reconciled'").fetchone()[0]
  holds=[dict(r) for r in db.execute("select * from cpu where status!='reconciled' order by id")]
 if expected_holds is None:expected_holds={'inherited_unknown_preflight_CPU':80,'round-0116-open_critic-preflight':120}
 if {r['id']:r['reserved'] for r in holds}!=expected_holds or any(r['actual'] is not None for r in holds):raise ValueError('New/changed unknown CPU; do not propagate it')
 return dict(root=str(root),allowance=allowance,actual_CPU_seconds=actual,holds=holds,ledger_sha256=sha(root/'data/campaign.sqlite'))

def role_context(definition,ctx,role):
 out=dict(ctx)
 out.setdefault('research_scaffolding',study_context(definition,[]))
 out['literature_access']=LITERATURE
 return out

@contextlib.contextmanager
def task_configuration(definition):
 from experiments.srn_human_matched_v1.runner import task_configuration as common
 with common():
  original=baseline.make_prompt;old_guidance=baseline.GUIDANCE
  try:
   baseline.GUIDANCE=old_guidance.replace('under the inherited resource window','under a new owner-authorized two-hour pilot window')
   def make(role,ctx,guidance):return original(role,role_context(definition,ctx,role),guidance)
   baseline.make_prompt=make
   yield
  finally:baseline.make_prompt=original;baseline.GUIDANCE=old_guidance

def prepare_arm(root,arm,resources,allocation,backup,branch,*,runtime_path=baseline.RUNTIME,owner_instruction=None,closed_output_continuation=False,window_seconds=7200,weekly_ceiling=75,cpu_ceiling=None):
 if type(window_seconds) is not int or window_seconds<=0:raise ValueError('Positive authorized window required')
 if window_seconds!=7200 and not owner_instruction:raise ValueError('Non-pilot window requires owner instruction')
 if weekly_ceiling in [80,85,90]:
  from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy
  if arm!='catalogue':raise ValueError('Raised-ceiling approval is catalogue-only')
  policy=({80:ResourcePolicy.catalogue,85:ResourcePolicy.catalogue85,90:ResourcePolicy.catalogue90}[weekly_ceiling])(resources['allowance'],owner_instruction).definition()
  if allocation!=policy['arm_additional_percentage_points']:raise ValueError('Catalogue allocation must preserve the approved dispatch stop')
 elif weekly_ceiling==75:policy=budget_policy(resources['allowance'],allocation)
 else:raise ValueError('Explicit supported weekly ceiling required')
 inherited_cpu=resources['actual_CPU_seconds']+sum(x['reserved'] for x in resources['holds'])
 default_cpu=inherited_cpu+math.ceil(6000*window_seconds/7200)
 if cpu_ceiling is None:cpu_ceiling=default_cpu
 elif not owner_instruction or not isinstance(cpu_ceiling,(int,float)) or isinstance(cpu_ceiling,bool) or not math.isfinite(cpu_ceiling) or not inherited_cpu<cpu_ceiling<=default_cpu:raise ValueError('Explicit CPU ceiling must retain inherited accounting without extending allowance')
 root=Path(root).resolve();root.mkdir(mode=0o700,exist_ok=False);runtime_path=Path(runtime_path);runtime=read(runtime_path)
 project=Path(__file__).resolve().parents[2]
 source=root/'source';source.mkdir()
 shutil.copytree(project/'experiments/worker_isolation_preflight_v1',source/'experiments/worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 from experiments.known_result_benchmark_v1.reproduction import readable_tree
 readable_tree(source)
 d=policy
 d.update(version='cloud-development-search-v1',new_run=True,baseline_version=VERSION,experiment_protocol='open-research-v1',output_root=str(root),limits=dict(c.LIMITS,wall_seconds=window_seconds,cpu_seconds=cpu_ceiling),runtime=str(runtime_path),runtime_sha256=sha(runtime_path),numerical_image=runtime['image'],dependencies='/workspace/lab-restart-assets/python-deps',source_hashes={str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')},controller_hashes={str(p.relative_to(project)):sha(p) for p in (project/'experiments/cloud_development_search_v1').glob('*.py')},open_source_hashes={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')},max_rounds=math.ceil(1000*window_seconds/7200),numerical_workers=4,storage_max_bytes=8*1024**3,evidence_throughput_version='evidence-throughput-v1',research_records_version=records.VERSION,research_cycle_version='evidence-cycle-v1',custom_role_snapshot_maintenance=True,research_scaffolding=dict(version=VERSION,arm=arm),evaluation_version='human-task-endpoint-development-v1',evaluation_file='EVALUATION.json',evaluation_output_directory='open_evaluations',open_confirmation_authorized=False,confirmation_authorized=False,evaluation_contract='Identical four-symbol targets in A/B/NoContext. Primary human schedule, complete learning curves and absolute boundaries independently recomputed; CE proxy not motor RT.',durable_backup=dict(repository=str(backup),github_config='/workspace/private-lab-github-v2',branch=branch),resource_scope=f'Fresh authorized {window_seconds/3600:g}-hour A/B arm; inherited accounting, no prior science',role_tail_admission_buffer_seconds=120)
 d['scientific_decisions_version']='scientific-decisions-v1'
 d['toolkit_source_hashes']={str(p.relative_to(project)):sha(p) for p in (project/'experiments/lab_tools_v1').glob('*') if p.suffix in ['.py','.json']}
 d['toolkit_source_hashes']['experiments/srn_human_matched_v1/audit.py']=sha(project/'experiments/srn_human_matched_v1/audit.py')
 d['revision_protocol']='anchored-patch-v1'
 d['finish_active_grace_seconds']=900
 if closed_output_continuation:
  if not owner_instruction:raise ValueError('Owner-authorized output continuation requires instruction')
  d['closed_output_continuation']=dict(user_authorized=True,user_instruction=owner_instruction,actual_tokens_unknown_retained=True)
 d['quota_provenance']['inherited_resources']=resources
 library=root/'research_records/literature/LIBRARY.json';library.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(__file__).with_name('library.json'),library)
 d['shared_literature']=dict(file=str(library.relative_to(root)),sha256=sha(library),scope=LITERATURE['scope'])
 p=human.protocol();write(root/'HUMAN_PROTOCOL.json',p,True);d.update(human_protocol_file='HUMAN_PROTOCOL.json',human_protocol_sha256=sha(root/'HUMAN_PROTOCOL.json'))
 for name in ['TRAINING.json','EVALUATION.json']:write(root/name,human.cases(),True)
 write(root/'PRIOR_EVIDENCE.json',dict(interpretation='Fresh isolated scientific history. Prior usage is inherited separately; no previous programs, outcomes or task-paper recipe supplied.'),True)
 d.update(training_sha256=sha(root/'TRAINING.json'),evaluation_sha256=sha(root/'EVALUATION.json'),prior_evidence_sha256=sha(root/'PRIOR_EVIDENCE.json'))
 d['scaffolding_source_hashes']={str(p.relative_to(project)):sha(p) for p in Path(__file__).parent.glob('*') if p.suffix in ['.py','.json','.md']}
 write(root/'AUTHORIZATION.json',dict(prepared_at=time.time(),user_instruction=owner_instruction or INSTRUCTION,window_seconds=window_seconds,weekly_ceiling=d['owner_weekly_limit'],dispatch_stop=d['stop_dispatch_percent'],arm_additional_percentage_points=allocation,inherited_CPU_holds_unresolved=resources['holds'],credits_or_reset_authorized=False),True)
 write(root/'BASELINE_PROTOCOL.json',dict(version=VERSION,arm=arm,scaffolding=payload(arm),human_protocol=p,task_prompt=human.PATTERNS.replace('Investigate contextual encoding/presentation mechanisms','Investigate competing computational explanations'),paper_recipe_supplied=False,prior_scientific_outcomes_supplied=False,literature=LITERATURE),True)
 from experiments.cloud_open_research_v1.tasks import scaffolding_task
 d['task_manifest']=scaffolding_task(d).save(root)
 d['infrastructure_version']='consolidated-lab-v1'
 d['analysis_owner_version']='analysis-owner-v1'
 d['decision_loop_version']='decision-loop-v1'
 d['question_fidelity_version']='question-fidelity-v1'
 d['deterministic_analysis_version']='deterministic-analysis-v1'
 from experiments.cloud_open_research_v1.manifest import save as save_manifest
 d['run_manifest']=save_manifest(root,d)
 write(root/'definition.json',d,True)
 store=open_usage_store(root/'data',d)
 try:
  engine.install(store);evidence.install(store);store.set('definition',d);store.set('weekly_allowance',resources['allowance']);store.set('manual_checkpoints',False)
  if resources['actual_CPU_seconds']>0:store.reserve_cpu('prior_reconciled_CPU',resources['actual_CPU_seconds']);store.reconcile_cpu('prior_reconciled_CPU',resources['actual_CPU_seconds'])
  hold=sum(x['reserved'] for x in resources['holds'])
  if hold:store.reserve_cpu('inherited_unknown_preflight_CPU',hold)
  store.control('ready')
 finally:store.close()
 c.state(root,status='ready',round=1,phase='prepared')
 return d

def prepare_catalogue(root,previous,backup,branch,*,owner_instruction,runtime_path,window_seconds=3600):
 """Future owner-authorized single catalogue lab; no pair or allowance reset.

 Historical A/B preparation remains available for restoration. A new instruction
 does not silently reconcile old unknown usage or replace its resource checkpoint.
 """
 resources=known_resources(previous,{'inherited_unknown_preflight_CPU':200})
 if read(Path(previous)/'state.json').get('status')=='running':
  raise ValueError('Prior lab must drain before a successor preparation')
 allocation=max(0,73-resources['allowance']['last_percent'])
 if allocation<=0:raise ValueError('No remaining approved weekly dispatch allowance')
 return prepare_arm(root,'catalogue',resources,allocation,backup,branch,
     runtime_path=runtime_path,owner_instruction=owner_instruction,window_seconds=window_seconds)


def run_arm(root):
 root=Path(root);d=read(root/'definition.json');project=Path(__file__).resolve().parents[2]
 for name,h in d['scaffolding_source_hashes'].items():
  if sha(project/name)!=h:raise ValueError('Pinned A/B source changed')
 from experiments.cloud_open_research_v1.tasks import Task,scaffolding_task
 task=Task.load(root,d['task_manifest']) if d.get('task_manifest') else scaffolding_task(d)
 return baseline.run(root,task=task)

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-arm');a=p.parse_args()
 if a.run_arm:run_arm(a.run_arm)
 else:raise ValueError('Use separately recorded pair supervisor; no implicit launch')
if __name__=='__main__':main()
