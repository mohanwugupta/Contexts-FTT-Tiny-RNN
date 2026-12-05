"""Owner-directed continuation after preserved turn/start size rejection."""
import argparse,copy,json,sqlite3,time
from pathlib import Path
from types import SimpleNamespace
from research_search.common import read,write,sha
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from experiments.cloud_open_research_v1.contract import digest
from experiments.cloud_open_research_v1 import records
PHASE='nested-input-repair-v1'
FAILED='round-0008-open_review_owner_afab48dbd15b_t2'


def resources(root,expected=None):
 from experiments.cloud_open_research_v1.role_recovery import validate
 root=Path(root).resolve();d=read(root/'definition.json')
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;db.execute('pragma query_only=ON')
  unknown=validate(root,d,SimpleNamespace(db=db))
  if any(r['id'] not in d.get('input_rejection_acknowledgements',{}) for r in unknown):raise ValueError('New unknown call stops next-arm launch')
  allowance=json.loads(db.execute("select value from meta where key='weekly_allowance'").fetchone()[0]);actual=db.execute("select coalesce(sum(actual),0) from cpu where status='reconciled'").fetchone()[0];holds=[dict(r) for r in db.execute("select * from cpu where status!='reconciled'")]
 return dict(root=str(root),allowance=allowance,actual_CPU_seconds=actual,holds=holds,ledger_sha256=sha(root/'data/campaign.sqlite'),acknowledged_model_usage_holds=[dict(call=r,acknowledgement=d['input_rejection_acknowledgements'][r['id']],actual_usage_unknown=True,reservation_is_not_spend=True) for r in unknown])


def prepare(root):
 from experiments.cloud_open_research_v1.input_rejection import inspect
 from experiments.cloud_open_research_v1.role_recovery import validate
 from experiments.cloud_open_research_v1.analysis_owner import read_question,save,base
 from experiments.cloud_open_research_v1.manifest import save as save_manifest
 root=Path(root).resolve();pair=root.parent;phase=pair/'input-repair-v1';phase.mkdir(exist_ok=False)
 from .pair import live
 if live(read(root/'HEARTBEAT.json')['pid']):raise ValueError('Old controller is still active')
 if read(root/'state.json').get('status')!='blocked':raise ValueError('Blocked saved run required')
 if (root/'INPUT_REPAIR_CONTINUATION.json').exists():raise ValueError('Explicit continuation already prepared')
 start=read(root/'START.json');d=read(root/'definition.json');original=copy.deepcopy(d)
 if time.time()>=start['deadline']:raise ValueError('Original deadline expired')
 instruction='please fix it; and then restart'
 write(phase/'OWNER_AUTHORIZATION.json',dict(at=time.time(),user_authorized=True,user_instruction=instruction,original_deadline=start['deadline'],no_new_time=True),True)
 archive=root/'research_records/nested_input_repair_v1/original';archive.mkdir(parents=True,exist_ok=False)
 for name in ['definition.json','START.json','HEARTBEAT.json','state.json','DURABLE_BACKUP.json','OWNER_CONTINUATION.json','OWNER_CONTINUATION_LAUNCH.json','OWNER_CONTINUATION_BLOCKED.json']:
  if (root/name).exists():(archive/name).write_bytes((root/name).read_bytes())
 store=open_usage_store(root/'data',d)
 try:
  with sqlite3.connect(archive/'campaign.sqlite') as saved:store.db.backup(saved)
  before={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in ['calls','cpu','open_jobs']}
  unknown=[r for r in before['calls'] if r['status']!='reconciled']
  if len(unknown)!=1 or unknown[0]['id']!=FAILED or unknown[0]['status']!='unknown' or unknown[0]['total'] is not None or store.get('open_next_round')!=8:raise ValueError('Unexpected saved interruption; no replay')
  failure=inspect(root,FAILED)
  ack=dict(at=time.time(),user_authorized=True,user_instruction=instruction,call_id=FAILED,call_row_sha256=digest(unknown[0]),actual_model_usage=None,reserved_estimate_retained=unknown[0]['reserved'],failure=failure,no_call_replayed=True)
  path=root/'research_records/nested_input_repair_v1/INPUT_REJECTION_ACK.json';write(path,ack,True)
  d['input_rejection_acknowledgements']={FAILED:dict(file=str(path.relative_to(root)),sha256=sha(path))}
  project=Path(__file__).resolve().parents[2];d['open_source_hashes']={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')};d['scaffolding_source_hashes']={str(p.relative_to(project)):sha(p) for p in Path(__file__).parent.glob('*') if p.suffix in ['.py','.md','.json']};d['infrastructure_phase']=PHASE
  d['run_manifest']=save_manifest(root,d,filename='RUN_MANIFEST-input-repair-v1.json')
  for key in original:
   if key not in ['open_source_hashes','scaffolding_source_hashes','infrastructure_phase','run_manifest'] and d[key]!=original[key]:raise ValueError('Protected definition changed')
  validate(root,d,store)
  # Consume only the rejected transport label; the next owner turn uses a fresh label.
  matching=[p for p in base(root).glob('*/CURRENT.json') if p.parent.name.endswith('afab48dbd15b')]
  if len(matching)!=1:raise ValueError('Exact interrupted owner question required')
  state=read_question(root,matching[0].parent.name)
  if state['turn']!=1 or state['status']!='working':raise ValueError('Interrupted question advanced unexpectedly')
  write(root/'research_records/nested_input_repair_v1/ORIGINAL_OWNER_CURRENT.json',read(matching[0]),True)
  state=dict(state,turn=2,working_notes=state['working_notes']+' Transport repair: turn2 was rejected before an answer due to the service hard input size. Its usage remains unknown and immutable; do not replay it. Continue this question with paged nested evidence and fresh turn3.',rejected_transport_turns=[dict(turn=2,call=FAILED,acknowledgement=str(path.relative_to(root)))])
  save(root,state)
  write(root/'definition.json',d)
  continuation=dict(at=time.time(),user_authorized=True,user_instruction=instruction,original_started=store.get('started'),deadline=start['deadline'],completion_grace_ends=start['completion_grace_ends'],START_sha256=sha(root/'START.json'),definition_sha256=sha(root/'definition.json'),next_round=8,controller_module='experiments.srn_scaffolding_ab_v1.input_repair',infrastructure_phase=PHASE,no_clock_extension=True)
  write(root/'INPUT_REPAIR_CONTINUATION.json',continuation,True)
  with store.transaction():store.set('definition',d);store.event('owner_nested_input_repair',continuation)
  if before!={t:[dict(r) for r in store.db.execute('select * from '+t)] for t in before}:raise ValueError('Accounting or numerical rows changed')
  write(phase/'HANDOFF.json',dict(at=time.time(),source_checkout=str(project),phase=PHASE,original_pair_sha256=sha(pair/'PAIR.json'),continuation=continuation,unknown_usage_retained=True,queued_arm_same_source=True),True)
  return continuation
 finally:store.close()


def run_arm(root):
 from experiments.cloud_open_research_v1.lifecycle import run
 return run(root,resume_input_repair=True)


def supervise(pair):
 from .analysis_repair import supervise as shared
 return shared(pair,phase_name=PHASE,phase_directory='input-repair-v1',resume_module='experiments.srn_scaffolding_ab_v1.input_repair',resume_finished='INPUT_REPAIR_FINISHED.json',authorization_file='INPUT_REPAIR_CONTINUATION.json',resources_fn=resources)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run-arm');parser.add_argument('--pair');a=parser.parse_args()
 if a.prepare:print(json.dumps(prepare(a.prepare)))
 elif a.run_arm:run_arm(a.run_arm)
 elif a.pair:supervise(a.pair)
 else:parser.error('Explicit operation required')
