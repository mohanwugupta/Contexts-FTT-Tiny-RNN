"""Resume saved framing with an explicitly versioned remaining-time clock."""
import argparse,json,time,sqlite3,copy
from pathlib import Path
from research_search.common import read,write,sha
from experiments.cloud_open_research_v1 import role_recovery
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from .launch import task_configuration
from experiments.srn_behavior_discovery_v2 import baseline24

INSTRUCTION="Okay, um let's fix that issue so it doesn't block it again. And then like let's restart it from wherever it stopped at"

def prepare(root):
 root=Path(root).resolve();d=read(root/'definition.json');start=read(root/'START.json');blocked=read(root/'BLOCKED.json')
 if read(root/'state.json').get('status')!='blocked' or (root/'OWNER_CONTINUATION.json').exists():raise ValueError('One explicit blocked-arm continuation only')
 archive=root/'research_records/role_recovery_v1/original';archive.mkdir(parents=True,exist_ok=False)
 for name in ['definition.json','START.json','state.json','BLOCKED.json','HEARTBEAT.json','DURABLE_BACKUP.json']:
  (archive/name).write_bytes((root/name).read_bytes())
 store=open_usage_store(root/'data',d)
 try:
  with sqlite3.connect(archive/'campaign.sqlite') as saved:store.db.backup(saved)
  before={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in ['calls','cpu','open_jobs']}
  if store.get('open_next_round')!=14 or len([r for r in before['calls'] if r['status']=='unknown'])!=1:raise ValueError('Saved interruption changed')
  from experiments.cloud_open_research_v1.recovery_state import remaining_window
  now=time.time();window=remaining_window(start,blocked['at'],now)
  remaining=window['remaining_admission_seconds'];deadline=window['deadline']
  original_limits=copy.deepcopy(d['limits']);d['limits']['wall_seconds']=deadline-store.get('started')
  d['revision_protocol']='anchored-patch-v1';d['finish_active_grace_seconds']=900
  d['closed_output_continuation']=dict(user_authorized=True,user_instruction=INSTRUCTION,actual_tokens_unknown_retained=True)
  project=Path(__file__).resolve().parents[2]
  d['open_source_hashes']={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')}
  d['scaffolding_source_hashes']={str(p.relative_to(project)):sha(p) for p in Path(__file__).parent.glob('*') if p.suffix in ['.py','.json','.md']}
  if d.get('run_manifest'):
   from experiments.cloud_open_research_v1.manifest import save as save_manifest
   d['run_manifest']=save_manifest(root,d,filename='RUN_MANIFEST-owner-continuation-v1.json')
  role_recovery.validate(root,d,store)
  auth=dict(at=now,user_authorized=True,user_instruction=INSTRUCTION,original_started=store.get('started'),original_deadline=start['deadline'],original_limits=original_limits,remaining_admission_seconds=remaining,deadline=deadline,completion_grace_ends=deadline+900,next_round=14,original_start_sha256=sha(root/'START.json'),infrastructure_phase='owner-role-recovery-v1',comparison_scope='Continuation uses new patch routing and repaired delivery; not pooled as unchanged A/B treatment',definition_sha256=None)
  write(root/'definition.json',d);auth['definition_sha256']=sha(root/'definition.json');write(root/'OWNER_CONTINUATION.json',auth,True)
  with store.transaction():
   store.set('limits',d['limits']);store.set('definition',d)
   store.event('owner_remaining_time_continuation',auth)
  after={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in before}
  if before!=after:raise ValueError('Historical accounting/job rows changed')
  if sha(root/'START.json')!=auth['original_start_sha256']:raise ValueError('Original START changed')
  return auth
 finally:store.close()

def run(root):
 root=Path(root);d=read(root/'definition.json')
 from experiments.cloud_open_research_v1.tasks import scaffolding_task
 return baseline24.run(root,resume_owner=True,task=scaffolding_task(d))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--root',required=True);a=p.parse_args()
 print(json.dumps(prepare(a.root) if a.action=='prepare' else run(a.root),default=str))
