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
