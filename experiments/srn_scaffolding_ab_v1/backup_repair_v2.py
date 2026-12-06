"""Explicit backup-failure continuation: saved rounds, clocks and usage preserved."""
import argparse,copy,json,time,sqlite3
from pathlib import Path
from research_search.common import read,write,sha
from experiments.cloud_open_research_v1 import records
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from .launch import known_resources
from .pair import live

PHASE='backup-push-repair-v2'

def prepare(root):
 root=Path(root).resolve();pair=root.parent;phase=pair/PHASE;phase.mkdir(exist_ok=True)
 if not read(pair/'AUTO_REPAIR_AUTHORIZATION.json').get('user_authorized'):raise ValueError('Owner repair authority required')
 d=read(root/'definition.json');start=read(root/'START.json');state=read(root/'state.json');heartbeat=read(root/'HEARTBEAT.json')
 if state.get('status')!='blocked' or state.get('error')!='Durable backup push failed after3attempts; local snapshot retained':raise ValueError('Exact diagnosed backup failure required')
 if live(heartbeat['pid']) or time.time()>=start['deadline']:raise ValueError('Stopped controller and remaining original window required')
 if (root/'OWNER_CONTINUATION.json').exists():raise ValueError('Existing continuation cannot be overwritten')
 if (pair/'catalogue').exists():raise ValueError('Queued catalogue must not already exist')
 known_resources(root,{'inherited_unknown_preflight_CPU':200})
 companion=read(root/'research_records/evidence_tables_v1/HEARTBEAT.json')
 if live(companion['pid']):raise ValueError('Old companion must drain before source handoff')
 archive=root/'research_records/backup_push_repair_v2/original';archive.mkdir(parents=True,exist_ok=False)
 for name in ['definition.json','START.json','state.json','HEARTBEAT.json','BLOCKED.json','DURABLE_BACKUP.json','RUN_MANIFEST.json']:(archive/name).write_bytes((root/name).read_bytes())
 store=open_usage_store(root/'data',d)
 try:
  with sqlite3.connect(archive/'campaign.sqlite') as dest:store.db.backup(dest)
  before={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in ['calls','cpu','open_jobs']};next_round=store.get('open_next_round')
  if next_round!=state['round']+1 or (store.get('open_history') or [])[-1]['round']!=state['round']:raise ValueError('Completed-round cursor mismatch; no replay')
  old=copy.deepcopy(d);project=Path(__file__).resolve().parents[2]
  d['open_source_hashes']={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')};d['scaffolding_source_hashes']={str(p.relative_to(project)):sha(p) for p in Path(__file__).parent.glob('*') if p.suffix in ['.py','.json','.md']};d['infrastructure_phase']=PHASE
  from experiments.cloud_open_research_v1.manifest import save,validate
  d['run_manifest']=save(root,d,filename='RUN_MANIFEST-backup-push-repair-v2.json')
  if any(d[k]!=v for k,v in old.items() if k not in ['open_source_hashes','scaffolding_source_hashes','infrastructure_phase','run_manifest']):raise ValueError('Protected task/budget/runtime fields changed')
  write(root/'definition.json',d);validate(root,d)
  auth=dict(at=time.time(),user_authorized=True,user_instruction=read(pair/'AUTO_REPAIR_AUTHORIZATION.json')['user_instruction'],original_started=store.get('started'),original_deadline=start['deadline'],deadline=start['deadline'],completion_grace_ends=start['completion_grace_ends'],next_round=next_round,infrastructure_phase=PHASE,definition_sha256=sha(root/'definition.json'),original_start_sha256=sha(root/'START.json'),no_clock_extension=True,no_call_or_job_replay=True)
  write(root/'OWNER_CONTINUATION.json',auth,True)
  with store.transaction():store.set('definition',d);store.event('owner_backup_push_repair',auth)
  if before!={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in before}:raise ValueError('Scientific accounting/job rows changed')
  marker=root/'research_records/decision_support_v1/STOP_COMPANION'
  if marker.exists():marker.rename(archive/'STOP_COMPANION')
  write(phase/'HANDOFF.json',dict(at=time.time(),phase=PHASE,source_checkout=str(project),next_round=next_round,original_START_sha256=sha(root/'START.json'),deadline=start['deadline'],all_prior_usage_and_jobs_preserved=True,original_failure='Backup pushes failed; no concrete Git cause retained',remote_recovered_commit='1447e50',scientific_hypotheses_unchanged=True),True)
  write(root/'research_records/backup_push_repair_v2/HANDOFF.json',read(phase/'HANDOFF.json'),True)
  from experiments.cloud_open_research_v1.durable_backup import checkpoint
  backup=checkpoint(root,store,'backup-repair-prepared',d['durable_backup']);write(phase/'PREPARED_BACKUP.json',backup,True)
  return auth
 finally:store.close()

def run_arm(root):
 from experiments.cloud_open_research_v1.lifecycle import run
 from experiments.cloud_open_research_v1.tasks import Task
 root=Path(root);d=read(root/'definition.json');return run(root,resume_owner=True,task=Task.load(root,d['task_manifest']))

def supervise(pair):
 from .analysis_repair import supervise as common
 return common(pair,phase_name=PHASE,phase_directory=PHASE,resume_module='experiments.srn_scaffolding_ab_v1.backup_repair_v2')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare');p.add_argument('--run-arm');p.add_argument('--pair');a=p.parse_args()
 if a.prepare:print(json.dumps(prepare(a.prepare)))
 elif a.run_arm:run_arm(a.run_arm)
 elif a.pair:supervise(a.pair)
 else:p.error('Explicit operation required')
