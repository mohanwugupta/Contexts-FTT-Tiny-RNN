import json,time
from pathlib import Path
import pytest
from research_search.common import read,write,sha
from research_search.orchestration.store import Store
from experiments.cloud_open_research_v1 import engine,records
from experiments.cloud_open_research_v1.fixture import SOURCE

LIMITS=dict(tokens=10000,cpu_seconds=1000,optimizer_steps=100,wall_seconds=1000,proposals=48,active_branches=1)

def setup(root):
 s=Store(root/'data',LIMITS);engine.install(s);s.control('running')
 engine.register(s,dict(id='p',hypothesis='selectivity',alternative='shared learning',source=SOURCE))
 write(root/'TRAINING.json',[])
 return s

def plan(seed=1):
 return dict(action='pilot',program='p',parent=None,cpu_seconds=10,wall_seconds=20,
 request={'seed':seed,'width':8},reason='prior active gains were small',outcomes='a reduced active loss with stable inactive loss supports selectivity',
 research_log=dict(prior_observations=['previous A loss fell 0.1; B was stable'],changes='increase width to 8',rationale='test capacity',predictions=[dict(metric='A loss',effect='decrease',basis='capacity hypothesis')],interpretation_criteria='compare active and inactive loss changes'))

def test_prediction_is_sealed_before_execution_and_lookup_joins_failure(tmp_path,monkeypatch):
 s=setup(tmp_path);p=plan();eid=records.propose(tmp_path,s,p,1,0)
 pre=records.load(tmp_path,eid)['proposal'];assert pre['timing']=='prospective'
 def failed(root,definition,program,job,checkpoint=None):
  saved=records.load(root,eid)['proposal'];assert saved['recorded_at']<=time.time()
  assert saved['research_log']['predictions'][0]['metric']=='A loss'
  folder=root/'open_attempts'/job['id'];(folder/'artifacts').mkdir(parents=True)
  (folder/'artifacts/STDERR.log').write_text('intentional fixture failure')
  write(folder/'PROCESS.json',dict(cpu_seconds=.1,returncode=1,wall_seconds=.2))
  write(folder/'LIFECYCLE.json',dict(resources_removed=True))
  return dict(cpu_seconds=.1,passed=False)
 monkeypatch.setattr(engine,'execute',failed)
 result=engine.run_job(tmp_path,{'training_sha256':sha(tmp_path/'TRAINING.json')},s,p,time.time()+60)
 records.finish_proposal(tmp_path,eid,result)
 view=records.load(tmp_path,eid,verify=True)
 assert view['executions'][0]['observations']['execution_status']=='failed'
 assert view['executions'][0]['observations']['artifacts']['STDERR.log']['sha256']
 assert view['proposal']['research_log']['predictions'][0]['effect']=='decrease'
 assert not view['interpretations']
 s.close()

def test_immutable_records_cannot_be_replaced_and_tampering_detected(tmp_path):
 records.seal(tmp_path/'record.json',{'value':1})
 with pytest.raises(ValueError):records.seal(tmp_path/'record.json',{'value':2})
 obj=read(tmp_path/'record.json');obj['value']['value']=3;write(tmp_path/'record.json',obj)
 with pytest.raises(ValueError):records.unseal(tmp_path/'record.json')

def test_legacy_predictions_never_claim_prospective_timing_and_rejections_survive(tmp_path):
 s=setup(tmp_path);p=plan();p.pop('research_log')
 eid=records.propose(tmp_path,s,p,4,2,historical=True)
 records.finish_proposal(tmp_path,eid,{'status':'invalid_plan','error':'missing parent'})
 view=records.load(tmp_path,eid)
 assert view['proposal']['timing']=='historical_unverified'
 assert view['proposal']['missing_fields']
 assert view['outcomes'][0]['status']=='invalid_plan'
 s.close()

def test_assessment_is_separate_append_only_and_pending_context_is_bounded(tmp_path):
 s=setup(tmp_path);eid=records.propose(tmp_path,s,plan(),1,0)
 records.finish_proposal(tmp_path,eid,{'passed':True,'evaluation':{'scores':{'ce':.4}}})
 records.assess(tmp_path,[dict(experiment_id=eid,comparison='predicted lower loss; observed loss fell',interpretation='consistent with capacity',implications='inspect switching',verdict='partially_supported')],2,'open_critic')
 view=records.load(tmp_path,eid)
 assert view['interpretations'][0]['verdict']=='partially_supported'
 assert 'comparison' not in view['proposal']
 assert records.pending(tmp_path)==[]
 s.close()

def test_no_performance_based_checkpoint_deletion_and_exact_dedup(tmp_path):
 for job in ['low','high','unfinished']:
  folder=tmp_path/'open_attempts'/job/'artifacts';folder.mkdir(parents=True)
  (folder/'model.pt').write_bytes(b'identical checkpoint')
  write(folder.parent/'ARTIFACTS.json',{'model.pt':sha(folder/'model.pt')})
  write(folder.parent/'LIFECYCLE.json',{'resources_removed':job!='unfinished'})
 receipt=records.deduplicate(tmp_path)
 low=tmp_path/'open_attempts/low/artifacts/model.pt';high=tmp_path/'open_attempts/high/artifacts/model.pt'
 assert low.exists() and high.exists() and low.stat().st_ino==high.stat().st_ino
 assert (tmp_path/'open_attempts/unfinished/artifacts/model.pt').stat().st_ino!=low.stat().st_ino
 assert receipt['duplicate_bytes_reclaimed']>=len(b'identical checkpoint')
 assert receipt['discarded_artifacts']==[]


def test_interrupted_start_retains_available_source_and_usage(tmp_path,monkeypatch):
 s=setup(tmp_path);p=plan();eid=records.propose(tmp_path,s,p,1,0)
 def interrupted(root,definition,program,job,checkpoint=None):
  folder=root/'open_attempts'/job['id'];folder.mkdir(parents=True)
  write(folder/'LIFECYCLE.json',{'resources_removed':False})
  raise RuntimeError('interrupted transport')
 monkeypatch.setattr(engine,'execute',interrupted)
 with pytest.raises(RuntimeError,match='interrupted transport'):
  engine.run_job(tmp_path,{'training_sha256':sha(tmp_path/'TRAINING.json')},s,p,time.time()+60)
 view=records.load(tmp_path,eid,verify=True)
 assert view['executions'][0]['start']['program']['sha256']
 assert view['executions'][0]['observations']['execution_status']=='unknown'
 assert view['executions'][0]['observations']['cpu']['actual'] is None
 s.close()


def test_reused_work_is_not_a_new_prospective_replicate(tmp_path):
 s=setup(tmp_path);p=plan();job=engine.admit(tmp_path,s,p,time.time()+60)
 s.db.execute("UPDATE open_jobs SET status='completed',result='{}' WHERE id=?",(job['id'],))
 eid=records.propose(tmp_path,s,p,2,0)
 assert records.load(tmp_path,eid)['proposal']['timing']=='existing_execution'
 s.close()


def test_export_keeps_source_and_raw_outputs_and_no_auth(tmp_path):
 s=setup(tmp_path);p=plan();eid=records.propose(tmp_path,s,p,1,0)
 job=engine.admit(tmp_path,s,p,time.time()+60)
 records.start_job(tmp_path,s,{},job)
 folder=tmp_path/'open_attempts'/job['id']/'artifacts';folder.mkdir(parents=True)
 (folder/'model.pt').write_bytes(b'opaque checkpoint');write(folder/'RETURN.json',{'probabilities':[[.25]*4]})
 write(folder.parent/'LIFECYCLE.json',{'resources_removed':True})
 write(folder.parent/'ARTIFACTS.json',{n:sha(folder/n) for n in ['model.pt','RETURN.json']})
 s.db.execute("UPDATE open_jobs SET status='completed',result='{}' WHERE id=?",(job['id'],))
 records.observe_job(tmp_path,s,job['id'])
 (tmp_path/'auth.json').write_text('DO NOT EXPORT THIS')
 result=records.export(tmp_path,eid,tmp_path/'export')
 assert not result['credentials_included'] and not (tmp_path/'export/auth.json').exists()
 exported=list((tmp_path/'export/research_records/snapshots/programs').glob('*.json'))
 assert records.unseal(exported[0])['source']==SOURCE
 assert (tmp_path/'export/open_attempts'/job['id']/'artifacts/model.pt').read_bytes()==b'opaque checkpoint'
 (folder/'model.pt').write_bytes(b'changed')
 with pytest.raises(ValueError,match='hash mismatch'):records.load(tmp_path,eid,verify=True)
 s.close()


def test_real_loop_seals_proposals_and_assesses_them_without_extra_calls(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1 import manager
 out,_=prepared(tmp_path);seen=[]
 def call(role,context,number):
  seen.append((role,number))
  if role=='open_critic':
   pending=context['research_logging']['pending_assessments']
   assessments=[] if number==1 else [dict(experiment_id=pending[0]['experiment_id'],comparison='loss fell as predicted',interpretation='support in this pilot',implications='continue as already planned',verdict='supported')]
   return dict(assessment='same critic',next_test='same plan',uncertainties='pilot only',experiment_assessments=assessments)
  if role=='open_pi':return dict(plans=[dict(plan(),program='open_capacity')] if number==1 else [],stop=number==2,reason='same strategy',addressed_message_ids=[])
  return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
 def execute(p):
  pre=records.load(out,'exp-r000001-p00')['proposal']
  assert pre['research_log']['predictions'][0]['effect']=='decrease'
  return dict(passed=True,evaluation={'scores':{'ce':.3}})
 manager.run(out,None,call=call,execute=execute)
 assert len(seen)==8 # four existing authors plus critic/PI on each loop.
 assert records.load(out,'exp-r000001-p00')['interpretations'][0]['verdict']=='supported'


def test_historical_import_is_read_only_idempotent_and_preserves_bad_results(tmp_path):
 s=setup(tmp_path);p=plan();job=engine.admit(tmp_path,s,p,time.time()+60)
 s.db.execute("UPDATE open_jobs SET status='failed',result=? WHERE id=?",(json.dumps({'passed':False}),job['id']))
 s.close()
 write(tmp_path/'open_rounds/1/DECISION.json',{'plans':[p]})
 write(tmp_path/'open_rounds/1/RESULT.json',{'results':[{'passed':False,'job_id':job['id']}]})
 database=sha(tmp_path/'data/campaign.sqlite')
 records.import_history(tmp_path);records.import_history(tmp_path)
 assert sha(tmp_path/'data/campaign.sqlite')==database
 view=records.load(tmp_path,job['id'],verify=True)
 assert view['proposal']['timing']=='historical_unverified'
 assert view['executions'][0]['observations']['execution_status']=='failed'
 assert len(view['executions'][0]['observation_history'])==1
 assert len(view['round_records'])==1


def test_logging_schema_adds_documentation_without_changing_search_actions():
 from experiments.cloud_open_research_v1.planning import schema_for
 from experiments.cloud_open_research_v1.contract import PLAN_SCHEMA
 pi=schema_for('open_pi');items=pi['properties']['plans']['items']
 assert items['properties']['action']==PLAN_SCHEMA['properties']['action']
 assert 'research_log' in items['required']
 assert pi['properties']['experiment_assessments']['items']['properties']['verdict']['enum']==records.VERDICTS
 assert schema_for('open_critic')['properties']['experiment_assessments']


def test_dedup_rejects_changed_files_without_discarding_them(tmp_path):
 folder=tmp_path/'open_attempts/bad/artifacts';folder.mkdir(parents=True)
 (folder/'model.pt').write_bytes(b'original')
 write(folder.parent/'ARTIFACTS.json',{'model.pt':sha(folder/'model.pt')})
 write(folder.parent/'LIFECYCLE.json',{'resources_removed':True})
 (folder/'model.pt').write_bytes(b'changed')
 with pytest.raises(ValueError):records.deduplicate(tmp_path)
 assert (folder/'model.pt').read_bytes()==b'changed'
