"""Explicit owner-authorized handoff; original study clocks and accounting retained."""
import argparse,copy,json,os,signal,sqlite3,subprocess,sys,time
from pathlib import Path
from research_search.common import read,write,sha
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from experiments.cloud_open_research_v1 import records
from experiments.cloud_open_research_v1.contract import digest
from .launch import known_resources,prepare_arm
from .pair import live

PHASE='analysis-retrieval-repair-v1'

def prepare(root):
 root=Path(root).resolve();pair=root.parent;archive=pair/'analysis-repair-v1';d=read(root/'definition.json');start=read(root/'START.json');state=read(root/'state.json')
 if (root/'OWNER_CONTINUATION.json').exists():raise ValueError('Continuation already prepared')
 if state.get('status')!='completed' or state.get('phase')!='open_stopped':raise ValueError('Verified cooperative maintenance drain required')
 heartbeat=read(root/'HEARTBEAT.json')
 if live(heartbeat['pid']):raise ValueError('Old controller still alive')
 if time.time()>=start['deadline']:raise ValueError('Original admission deadline expired')
 decision=read(root/'open_rounds'/str(state['round'])/'DECISION.json')
 if decision.get('stop') is not True or decision.get('plans'):raise ValueError('Explicit empty maintenance stop required')
 original=root/'research_records/analysis_retrieval_repair_v1/original';original.mkdir(parents=True,exist_ok=False)
 for name in ['definition.json','START.json','state.json','HEARTBEAT.json','FINISHED.json','DURABLE_BACKUP.json','RUN_MANIFEST.json']:
  (original/name).write_bytes((root/name).read_bytes())
 known_resources(root,{'inherited_unknown_preflight_CPU':200})
 store=open_usage_store(root/'data',d)
 try:
  with sqlite3.connect(original/'campaign.sqlite') as destination:store.db.backup(destination)
  before={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in ['calls','cpu','open_jobs']}
  old_definition=copy.deepcopy(d);project=Path(__file__).resolve().parents[2]
  d['open_source_hashes']={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')}
  d['scaffolding_source_hashes']={str(p.relative_to(project)):sha(p) for p in Path(__file__).parent.glob('*') if p.suffix in ['.py','.json','.md']}
  d['infrastructure_phase']=PHASE
  from experiments.cloud_open_research_v1.manifest import save
  d['run_manifest']=save(root,d,filename='RUN_MANIFEST-analysis-repair-v1.json')
  protected=[k for k in old_definition if k not in ['open_source_hashes','scaffolding_source_hashes','run_manifest']]
  if any(d[k]!=old_definition[k] for k in protected):raise ValueError('Repair changed protected definition fields')
  write(root/'definition.json',d)
  auth=dict(at=time.time(),user_authorized=True,user_instruction=read(archive/'OWNER_AUTHORIZATION.json')['user_instruction'],original_started=store.get('started'),original_deadline=start['deadline'],deadline=start['deadline'],completion_grace_ends=start['completion_grace_ends'],next_round=state['round']+1,infrastructure_phase=PHASE,controller_module='experiments.srn_scaffolding_ab_v1.analysis_repair',definition_sha256=sha(root/'definition.json'),original_start_sha256=sha(root/'START.json'),no_clock_extension=True)
  write(root/'OWNER_CONTINUATION.json',auth,True)
  with store.transaction():
   store.set('definition',d);store.set('open_next_round',auth['next_round']);store.event('owner_analysis_retrieval_repair',auth)
  if before!={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in before}:raise ValueError('Accounting/job rows changed')
  # Create successor question; preserve all ambiguous legacy citations in old sealed records.
  from experiments.cloud_open_research_v1.analysis_owner import base,read_question,assign
  successors=[]
  for pointer in sorted(base(root).glob('*/CURRENT.json')):
   old=read_question(root,pointer.parent.name)
   if old.get('question') and old['owner_role']=='existing_evidence_review':
    initial=dict(old['initial_context'],infrastructure_handoff=dict(phase=PHASE,legacy_question=old['id'],legacy_report_sources=old['reports'],last_assessment=old['working_notes'],missing_evidence=old['missing_evidence'],notice='Legacy artifact evidence IDs can collide. Earlier claims are provisional; reverify from hash-verified source/complete artifact pages. Old outputs are unchanged. New tools provide next_command and unique IDs; repeated data yields to PI.'))
    plan=dict(program=old['program'],parent=old['parent'],reason=old['decision_it_informs'],request=dict(question=old['question'],analysis_owner_id='analysis-'+digest(dict(previous=old['id'],phase=PHASE))[:24]))
    new=assign(root,plan,initial);successors.append(dict(previous=old['id'],successor=new['id']))
  write(root/'research_records/analysis_retrieval_repair_v1/HANDOFF.json',dict(at=time.time(),successors=successors,protected_START_sha256=sha(root/'START.json'),ledger_rows_preserved=True,source_checkout=str(project),original_definition_sha256=sha(original/'definition.json')),True)
  # Retire maintenance directive only after old actual PI stop; preserve its exact bytes.
  from experiments.cloud_development_search_v1.messaging import _lock,queue_message
  with _lock(root) as folder:
   source=folder/'messages/owner-analysis-repair-drain-v1.json'
   target=folder/'retired/owner-analysis-repair-drain-v1.json';target.parent.mkdir(exist_ok=True)
   if source.exists():source.rename(target)
  queue_message(root,'The owner-authorized analysis retrieval repair is deployed. The prior maintenance stop directive is retired. Continue the same study under the original unchanged deadline and quota. A successor of the legacy analysis question can retrieve complete pages, inspect saved source, preserve findings, or hand back an unresolved question when reads repeat. Legacy citation IDs may collide; new analysis must reverify them. No scientific conclusion is implied by repair or delivery.','all',False,'owner-analysis-repair-resumed-v1',kind='guidance',persistent=True)
  return auth
 finally:store.close()

def run_arm(root):
 from experiments.cloud_open_research_v1.lifecycle import run
 from experiments.cloud_open_research_v1.tasks import Task
 root=Path(root);d=read(root/'definition.json')
 return run(root,resume_owner=True,task=Task.load(root,d['task_manifest']))

def supervise(pair,*,phase_name=PHASE,phase_directory='analysis-repair-v1',resume_module='experiments.srn_scaffolding_ab_v1.analysis_repair',resume_finished='OWNER_CONTINUATION_FINISHED.json',authorization_file='OWNER_CONTINUATION.json',resources_fn=known_resources):
 from research_search.orchestration.queue import worker_lock
 from experiments.srn_human_matched_v1.launch import start_companion
 pair=Path(pair).resolve();project=Path(__file__).resolve().parents[2];config=read(pair/'PAIR.json');phase=pair/phase_directory
 environment=dict(os.environ,PYTHONPATH=str(project)+':'+str(project/'src'))
 with worker_lock(phase/'supervisor'):
  write(phase/'SUPERVISOR_START.json',dict(at=time.time(),pid=os.getpid(),source_checkout=str(project)),True)
  try:
   previous=None
   for index,arm in enumerate(config['order']):
    root=pair/arm
    if index==0:
     if not (root/authorization_file).exists():raise ValueError('Current arm handoff must be prepared')
     command=[sys.executable,'-m',resume_module,'--run-arm',str(root)]
     finish=root/resume_finished
    else:
     resources=resources_fn(previous,{'inherited_unknown_preflight_CPU':200})
     prepare_arm(root,arm,resources,config['allocation_per_arm'],config['backup_repository'],config['backup_branch'],owner_instruction=config['owner_instruction'],closed_output_continuation=config.get('closed_output_continuation',False),window_seconds=config['arm_window_seconds'])
     write(root/'research_records/pair/ORIGINAL_PAIR.json',config,True)
     write(root/'research_records/pair/ANALYSIS_REPAIR.json',read(phase/'HANDOFF.json'),True)
     if resources.get('acknowledged_model_usage_holds'):write(root/'research_records/pair/ACKNOWLEDGED_PRIOR_INPUT_REJECTIONS.json',resources['acknowledged_model_usage_holds'],True)
     write(root/'research_records/pair/PRIOR_UNKNOWN_USAGE_HOLDS.json',read(pair/'PRIOR_UNKNOWN_USAGE_HOLDS.json'),True)
     command=[sys.executable,'-m','experiments.srn_scaffolding_ab_v1.launch','--run-arm',str(root)];finish=root/'FINISHED.json'
    write(Path('/workspace/CURRENT_CLOUD_OPEN_RUN.json'),dict(at=time.time(),root=str(root),checkout=str(project),analysis_checkout=str(project),pair_root=str(pair),arm=arm,order=config['order'],infrastructure_phase=phase_name,weekly_ceiling=75,dispatch_stop=73,backup_branch=config['backup_branch']))
    with (root/('CONTROLLER-'+phase_name+'.log')).open('xb') as log:child=subprocess.Popen(command,cwd=project,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(root/('INPUT_REPAIR_PROCESS_LAUNCH.json' if authorization_file=='INPUT_REPAIR_CONTINUATION.json' else 'OWNER_PROCESS_LAUNCH.json') if index==0 else root/'LAUNCH.json',dict(at=time.time(),pid=child.pid,command=command,infrastructure_phase=phase_name),True)
    companion=None
    while child.poll() is None:
     hb=read(root/'HEARTBEAT.json') if (root/'HEARTBEAT.json').exists() else {}
     write(pair/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),arm=arm,controller_pid=child.pid,controller_live=live(child.pid),controller_heartbeat=hb,companion_pid=companion,companion_live=live(companion) if companion else False,phase='active',infrastructure_phase=phase_name))
     if companion is None and hb.get('pid')==child.pid:
      companion=start_companion(root,project,suffix='nestedrepair1' if authorization_file=='INPUT_REPAIR_CONTINUATION.json' else 'analysisrepair1')
     time.sleep(5)
    if child.returncode or not finish.exists() or read(finish).get('status')!='completed':raise RuntimeError('Repaired arm failed; no replay or next-arm dispatch: '+arm)
    resources=resources_fn(root,{'inherited_unknown_preflight_CPU':200})
    write(pair/(arm+'-COMPLETE.json'),dict(at=time.time(),root=str(root),infrastructure_phase=phase_name,finish_sha256=sha(finish),resources=resources,backup=read(root/'DURABLE_BACKUP.json')),True)
    if companion:
     while live(companion):
      if time.time()>read(root/'START.json')['completion_grace_ends']+120:raise RuntimeError('Companion has not drained')
      time.sleep(5)
    previous=root
   write(pair/'FINISHED.json',dict(at=time.time(),status='completed',arms=config['order'],infrastructure_phase=phase_name,final_resources=resources,interpretation='Exploratory; catalogue old and repaired infrastructure phases separate'),True)
   write(pair/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),phase='completed',infrastructure_phase=phase_name))
  except BaseException as error:
   write(phase/'BLOCKED.json',dict(at=time.time(),error=str(error),no_automatic_retry=True),True)
   write(pair/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),phase='blocked',infrastructure_phase=phase_name,error=str(error)))
   raise

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run-arm');parser.add_argument('--pair');a=parser.parse_args()
 if a.prepare:print(json.dumps(prepare(a.prepare)))
 elif a.run_arm:run_arm(a.run_arm)
 elif a.pair:supervise(a.pair)
 else:parser.error('Explicit authorized operation required')
