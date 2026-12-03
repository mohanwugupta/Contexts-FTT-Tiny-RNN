import json,time,threading
from pathlib import Path
import pytest
from research_search.common import read,write,sha
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1 import manager
from experiments.cloud_open_research_v1.fixture import SOURCE
from experiments.cloud_open_research_v1.planning import schema_for
POLICY=dict(usage_budget_mode='weekly_percentage',aggregate_token_cap=None,percentage_budget_owner_approved=True,weekly_baseline=58,owner_weekly_limit=95,stop_dispatch_percent=93,weekly_max_percentage_points=37,weekly_cumulative_dispatch_stop=35)

def prepared(tmp,historical=False):
 old=tmp/'old';old.mkdir();write(old/'definition.json',POLICY)
 s=Store(old/'data',c.LIMITS);s.set('weekly_allowance',dict(reset=100,last_percent=2,spent=9))
 if historical:
  s.result('prior-negative',dict(classification='inconclusive',arms={'candidate':{'means':{'effect':-.25},'counts':{'seeds':2}}}))
  write(old/'communication/messages/owner-direction.json',dict(id='owner-direction',at=1,text='Pursue different mechanisms',target='coordinator',request_report=False,kind='guidance',persistent=True))
 s.close();old_hash=sha(old/'data/campaign.sqlite')
 runtime=tmp/'runtime.json';write(runtime,dict(source_hashes={'contract.py':sha(c.ROOT/'experiments/cloud_role_runner_v1/contract.py')}))
 deps=tmp/'deps';(deps/'torch').mkdir(parents=True)
 out=tmp/'new';manager.prepare(out,runtime,'sha256:'+'a'*64,deps,budget_from=old)
 assert sha(old/'data/campaign.sqlite')==old_hash
 return out,old

def test_prepare_preserves_allowance_and_does_not_import_historical_jobs(tmp_path):
 out,old=prepared(tmp_path);d=read(out/'definition.json')
 assert d['quota_provenance']['checkpoint']['spent']==9
 assert d['experiment_protocol']=='open-research-v1'
 s=Store(out/'data',c.LIMITS)
 assert s.get('weekly_allowance')['spent']==9 and s.db.execute('SELECT count(*) FROM jobs').fetchone()[0]==0
 s.close()

def test_no_implicit_budget_reset(tmp_path):
 with pytest.raises(ValueError):manager.prepare(tmp_path/'new','no-runtime','image','deps')
 assert not (tmp_path/'new').exists()

def test_prior_negative_evidence_and_owner_guidance_survive_preparation(tmp_path):
 out,old=prepared(tmp_path,historical=True)
 prior=read(out/'PRIOR_EVIDENCE.json')['historical_development_results']
 assert prior[0]['classification']=='inconclusive' and prior[0]['means']['effect']==-.25
 assert read(out/'communication/messages/owner-direction.json')['text']=='Pursue different mechanisms'
 assert sha(out/'PRIOR_EVIDENCE.json')==read(out/'definition.json')['prior_evidence_sha256']

def test_open_loop_four_pilots_and_saved_role_reuse(tmp_path):
 out,old=prepared(tmp_path);seen=[];barrier=threading.Barrier(4)
 def call(role,context,number):
  seen.append((number,role))
  if role.startswith('open_') and role not in ['open_pi','open_critic']:
   return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
  if role=='open_critic':return dict(assessment='try cheap pilots',next_test='pilot',uncertainties='unknown')
  plans=[dict(action='pilot',program='open_capacity',parent=None,cpu_seconds=10,wall_seconds=20,request_json=json.dumps({'seed':i}),reason='discriminate',outcomes='change decision') for i in range(4)] if number==1 else []
  return dict(plans=plans,reason='pilot first',stop=number==2,addressed_message_ids=[])
 def execute(plan):barrier.wait(timeout=5);return dict(passed=True,seed=plan['request']['seed'],status='fixture')
 result=manager.run(out,None,call=call,execute=execute)
 assert len(result['history'])==1 and len(result['history'][0]['results'])==4
 first=list(seen)
 result=manager.run(out,None,call=call,execute=execute)
 assert seen==first # completed phase replies reused; no new role calls


def test_plan_schema_uses_strict_json_string_for_flexible_experiment_settings():
 plan=schema_for('open_pi')['properties']['plans']['items']
 assert plan['additionalProperties'] is False and plan['properties']['request_json']['type']=='string'
 assert 'request' not in plan['properties']

def test_open_prompt_has_free_code_instead_of_old_fixed_grammar(tmp_path,monkeypatch):
 from experiments.cloud_development_search_v1 import native_auth
 class Captured(Exception):pass
 monkeypatch.setattr(c,'quarantine_saved_role',lambda *args:False)
 monkeypatch.setattr(c,'reuse_completed_role',lambda *args:None)
 monkeypatch.setattr(native_auth,'refresh_auth',lambda *args:b'fixture')
 monkeypatch.setattr(c,'quota_check',lambda *args:({},1))
 def capture(prompt,runtime):
  assert 'OPEN EXPERIMENT DEVELOPMENT' in prompt
  assert 'Keep prior.kind exactly P2' not in prompt
  assert 'Choose one registered configuration change versus DEFAULT' not in prompt
  assert 'request_json' in prompt and 'cheapest discriminating test' in prompt
  raise Captured()
 monkeypatch.setattr(c,'validate_complete_prompt',capture)
 monkeypatch.setattr(c,'launch',lambda *args,**kwargs:pytest.fail('No model call'))
 with pytest.raises(Captured):c.call_role(tmp_path,{'experiment_protocol':'open-research-v1'},None,{},tmp_path/'unused',1,'open_pi',{},time.time()+60)

def test_working_context_does_not_copy_unbounded_old_outputs():
 history=[dict(round=i,plans=[{'request':'x'*100000}],results=[dict(job_id=str(j),untrusted_claims='x'*20000,untrusted_log_tails='y'*20000) for j in range(4)]) for i in range(300)]
 view=manager.compact_history(history)
 assert view['total_rounds']==300 and view['older_rounds_retained']==292
 assert len(json.dumps(view))<40000


def test_new_roles_receive_owner_guidance():
 from experiments.cloud_development_search_v1.messaging import _matches
 assert _matches('coordinator','open_pi') and _matches('initialization','open_initialization') and _matches('learning','open_learning')


def test_public_run_api_routes_open_definitions_without_legacy_calls(tmp_path,monkeypatch):
 write(tmp_path/'definition.json',{'experiment_protocol':'open-research-v1'})
 monkeypatch.setattr(manager,'run',lambda out,auth:dict(open=True))
 assert c.run(tmp_path,None)=={'open':True}
 with pytest.raises(ValueError):c.run(tmp_path,None,recover_authorized=True)

@pytest.mark.parametrize('workflow',['legacy','deliberation'])
def test_cli_keeps_registered_prepare_arguments(workflow,tmp_path,monkeypatch):
 import runpy,sys
 def registered(out,runtime,image,dependencies,*,workflow,proposal_pool_size,numerical_workers):
  return dict(workflow=workflow)
 monkeypatch.setattr(c,'prepare',registered)
 monkeypatch.setattr(sys,'argv',['runner','prepare','--out',str(tmp_path/'out'),'--runtime','r','--numerical-image','i','--dependencies','d','--workflow',workflow])
 runpy.run_module('experiments.cloud_development_search_v1',run_name='__main__')

@pytest.mark.parametrize('source_program',['open_capacity','missing-source'])
def test_revision_with_new_id_receives_requested_original_or_explicit_failure(tmp_path,source_program):
 out,old=prepared(tmp_path);revision_contexts=[]
 def call(role,context,number):
  if role=='open_pi':
   plans=[dict(action='develop',program='new-revision',parent=None,cpu_seconds=15,wall_seconds=30,request_json=json.dumps({'source_program':source_program}),reason='repair actual source',outcomes='retain explicit original or report unavailable')] if number==1 else []
   return dict(plans=plans,reason='targeted repair',stop=number==2,addressed_message_ids=[])
  if role=='open_critic':return dict(assessment='inspect revision',next_test='pilot',uncertainties='unrun')
  if role.startswith('open_revision_'):
   revision_contexts.append(context)
   assert context['prior_program']['id']==source_program
   assert context['prior_program']['source']==SOURCE
   return dict(id='new-revision',hypothesis='revised h',alternative='a',source=SOURCE)
  return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
 result=manager.run(out,None,call=call,execute=lambda p:pytest.fail('No numerical job planned'))
 if source_program=='missing-source':
  assert revision_contexts==[]
  assert result['history'][0]['results'][0]['status']=='invalid_plan'
  assert 'source' in result['history'][0]['results'][0]['error'].lower()
 else:assert len(revision_contexts)==1 and result['history'][0]['results'][0]['program']=='new-revision'

def test_native_role_path_compacts_verified_snapshots_with_CPU_receipts(tmp_path,monkeypatch):
 out,old=prepared(tmp_path);definition=read(out/'definition.json');runtime_path=Path(definition['runtime'])
 runtime=read(runtime_path);source=tmp_path/'cli-source';source.mkdir();(source/'codex').write_bytes(b'fixture executable')
 runtime.update(source=str(source));runtime['source_hashes']['codex']=sha(source/'codex');write(runtime_path,runtime)
 definition['runtime_sha256']=sha(runtime_path);write(out/'definition.json',definition)
 def native(root,definition,store,runtime,auth,number,role,context,deadline):
  path=out/'calls'/role/'stage/source/codex';path.parent.mkdir(parents=True);path.write_bytes((source/'codex').read_bytes())
  write(out/'calls'/role/'RECEIPT.json',dict(resources_removed=True))
  if role=='open_pi':return dict(plans=[],reason='fixture complete',stop=True,addressed_message_ids=[])
  if role=='open_critic':return dict(assessment='fixture',next_test='none',uncertainties='not science')
  return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
 monkeypatch.setattr(c,'call_role',native)
 result=manager.run(out,tmp_path/'unused-auth')
 assert result['status']=='completed'
 paths=list((out/'calls').glob('*/stage/source/codex'))
 assert len(paths)==6 and len({p.stat().st_ino for p in paths})==1
 s=Store(out/'data',c.LIMITS)
 try:
  rows=s.db.execute("SELECT status,actual FROM cpu WHERE id LIKE 'open-storage-%'").fetchall()
  assert len(rows)==6 and all(r['status']=='reconciled' and r['actual']>=0 for r in rows)
  assert s.db.execute('SELECT count(*) FROM calls').fetchone()[0]==0
 finally:s.close()

def test_new_72_hour_run_with_fifty_percent_cap_preserves_saved_allowance(tmp_path):
 out,old=prepared(tmp_path)
 runtime=read(out/'definition.json')['runtime'];deps=tmp_path/'deps';new=tmp_path/'full'
 manager.prepare(new,runtime,'sha256:'+'a'*64,deps,budget_from=old,wall_hours=72,weekly_limit=50)
 d=read(new/'definition.json')
 assert d['limits']['wall_seconds']==72*3600 and c.LIMITS['wall_seconds']==48*3600
 assert d['owner_weekly_limit']==50 and d['stop_dispatch_percent']==48
 assert d['weekly_max_percentage_points']==9+(50-2)
 assert d['weekly_cumulative_dispatch_stop']==9+(48-2)
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 s=open_usage_store(new/'data',d)
 try:assert s.get('weekly_allowance')=={'reset':100,'last_percent':2,'spent':9}
 finally:s.close()
 assert read(new/'state.json')['deadline']-read(new/'state.json')['started']==72*3600

def test_patch_protocol_splits_bundled_revision_without_rewriting_whole_source(tmp_path):
 import hashlib
 out,old=prepared(tmp_path);d=read(out/'definition.json');d['revision_protocol']='anchored-patch-v1';write(out/'definition.json',d)
 def call(role,context,number):
  if role=='open_pi':
   plans=[dict(action='develop',program='small-revision',parent=None,cpu_seconds=15,wall_seconds=30,request_json=json.dumps({'source_program':'open_capacity','new_program_id':'small-revision','required_diagnostics':['large assay','another assay'],'checkpoint_requirements':'full continuation harness'}),reason='test mechanism',outcomes='one step then test')] if number==1 else []
   return dict(plans=plans,reason='bounded development',stop=number==2,addressed_message_ids=[])
  if role=='open_critic':return dict(assessment='fixture',next_test='pilot',uncertainties='none')
  if role.startswith('open_patch_'):
   assert context['prior_program']['source']==SOURCE
   assert 'required_diagnostics' in context['deferred_request_fields']
   assert 'required_diagnostics' not in context
   return dict(id='small-revision',hypothesis='small h',alternative='a',base_source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),edits=[dict(old='def run(request,output_dir):',new='def run(request,output_dir):\n # one narrowly scoped revision')],audit='Small revision only; no new assay claimed.',deferred_work=['new diagnostic','continuation harness'])
  assert not role.startswith('open_revision_')
  return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
 result=manager.run(out,None,call=call,execute=lambda p:pytest.fail('No numerical job planned'))
 revised=read(out/'open_programs/small-revision.json')
 assert '# one narrowly scoped revision' in revised['source']
 assert result['history'][0]['results'][0]['deferred_work']==['new diagnostic','continuation harness']
 assert (out/'open_rounds/1/REVISION_BACKLOG_0.json').is_file()
 assert (out/'open_rounds/1/open_patch_0.json').is_file()

def test_fresh_open_thousand_round_cap_is_pinned_with_mixed_evaluation(tmp_path):
 out,old=prepared(tmp_path);prior=read(out/'definition.json');new=tmp_path/'thousand'
 manager.prepare(new,prior['runtime'],'sha256:'+'a'*64,tmp_path/'deps',budget_from=old,round_cap=1000)
 d=read(new/'definition.json')
 assert d['max_rounds']==1000 and c.execution_limits(d)[0]==1000
 assert d['evaluation_version']=='five-context-development-v2'
 assert len(read(new/'EVALUATION.json'))==140

def test_metered_plan_role_failure_is_feedback_not_global_halt(tmp_path):
 out,old=prepared(tmp_path)
 def call(role,context,number):
  if role=='open_pi':
   plan=dict(action='develop',program='open_capacity',parent=None,cpu_seconds=10,wall_seconds=20,request_json='{}',reason='small change',outcomes='inspect')
   return dict(plans=[plan] if number==1 else [],reason='test',stop=number==2,addressed_message_ids=[])
  if role=='open_critic':return dict(assessment='fixture',next_test='next',uncertainties='unknown')
  if role.startswith('open_revision_'):raise c.RecoverableRoleError('Known metered invalid reply')
  return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
 result=manager.run(out,None,call=call,execute=lambda p:pytest.fail('No numerical plan'))
 assert result['history'][0]['results'][0]['status']=='metered_output_unavailable'
 assert result['status']=='completed'


def test_prepared_evaluation_contract_is_shown_without_other_study_probes(tmp_path):
 out,_=prepared(tmp_path);d=read(out/'definition.json');d['evaluation_contract']='Only matched A/B prefixes; no other probes';write(out/'definition.json',d)
 def call(role,context,number):
  assert context['evaluation_contract']==d['evaluation_contract']
  if role in ['open_critic','open_pi']:
   return dict(assessment='fixture',next_test='none',uncertainties='none') if role=='open_critic' else dict(plans=[],reason='fixture',stop=True,addressed_message_ids=[])
  return dict(id=role,hypothesis='fixture',alternative='fixture',source=SOURCE)
 manager.run(out,None,call=call)


def test_custom_role_transport_can_share_snapshots_after_phase_is_saved(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import storage
 out,_=prepared(tmp_path);d=read(out/'definition.json');d['custom_role_snapshot_maintenance']=True;write(out/'definition.json',d);seen=[]
 def maintain(root,definition,store):
  assert list((root/'open_rounds/1').glob('open_*.json'))
  seen.append(True)
 monkeypatch.setattr(storage,'maintain',maintain)
 def call(role,context,number):
  if role=='open_critic':return dict(assessment='fixture',next_test='none',uncertainties='none')
  if role=='open_pi':return dict(plans=[],reason='fixture',stop=True,addressed_message_ids=[])
  return dict(id=role,hypothesis='fixture',alternative='fixture',source=SOURCE)
 manager.run(out,None,call=call)
 assert len(seen)==6
