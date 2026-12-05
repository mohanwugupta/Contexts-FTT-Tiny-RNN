import pytest
from experiments.srn_scaffolding_ab_v1.launch import budget_policy, known_resources, role_context

def test_75_total_and_equal_arm_slice_not_75_each():
 previous=dict(spent=77,last_percent=25,reset=2000000000)
 p=budget_policy(previous,allocation=24)
 assert p['owner_weekly_limit']==75 and p['stop_dispatch_percent']==73
 assert p['weekly_max_percentage_points']==127
 assert p['weekly_cumulative_dispatch_stop']==101
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 from experiments.cloud_development_search_v1.controller import LIMITS
 import tempfile
 with tempfile.TemporaryDirectory() as d:
  s=open_usage_store(d,dict(p,limits=LIMITS));s.close()
 with pytest.raises(ValueError):budget_policy(previous,allocation=50)

def test_nested_context_gets_same_arm_and_library():
 d={'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':'framing'}}
 for role in ['open_pi','open_critic','open_patch_x','open_review_x','open_revision_x']:
  c=role_context(d,{'question':'q'},role)
  assert c['research_scaffolding']['arm']=='framing' and c['literature_access']['scope']=='shared_bounded_reference_library'
  assert c['research_scaffolding']['catalogue'] is None

def test_preparation_literature_and_every_role_prompt_without_model_execution(tmp_path):
 from experiments.srn_scaffolding_ab_v1.launch import prepare_arm,task_configuration
 from experiments.srn_scaffolding_ab_v1.literature import search
 from experiments.srn_behavior_discovery_v2 import baseline24 as b
 from research_search.common import write,read,sha
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 resources=dict(allowance=dict(spent=77,last_percent=25,reset=2000000000),actual_CPU_seconds=3,holds=[dict(id='historical',reserved=200,actual=None,status='reserved')])
 d=prepare_arm(tmp_path/'a','framing',resources,24,tmp_path/'backup','unused',runtime_path=runtime)
 before=sha(tmp_path/'a/data/campaign.sqlite')
 r=search(tmp_path/'a',{'query':'recurrent gradient dynamics','limit':1})
 assert len(r['rows'])==1 and r['rows'][0]['url'].startswith('https:')
 assert sha(tmp_path/'a/data/campaign.sqlite')==before
 with task_configuration(d):
  for role in ['open_initialization','open_critic','open_pi','open_patch_0','open_review_x','open_revision_0']:
   prompt=b.make_prompt(role,{},[])
   assert 'shared_bounded_reference_library' in prompt
   assert 'SRN intervention catalogue v1' not in prompt
   assert 'Investigate contextual encoding/presentation mechanisms' not in prompt
 assert read(tmp_path/'a/AUTHORIZATION.json')['credits_or_reset_authorized'] is False
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 s=open_usage_store(tmp_path/'a/data',d)
 try:
  assert not s.db.execute('select 1 from calls').fetchone()
  assert not s.db.execute('select 1 from open_jobs').fetchone()
  assert s.totals()['reserved_cpu_seconds']==200
 finally:s.close()

def test_literature_query_reaches_existing_companion_inbox_without_models(tmp_path):
 from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
 from experiments.cloud_open_research_v1.table_companion import cycle
 from research_search.common import write,read,sha
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 resources=dict(allowance=dict(spent=77,last_percent=25,reset=2000000000),actual_CPU_seconds=0,holds=[])
 prepare_arm(tmp_path/'run','catalogue',resources,24,tmp_path/'backup','unused',runtime_path=runtime)
 root=tmp_path/'run';before=sha(root/'data/campaign.sqlite')
 write(root/'open_rounds/1/DECISION.json',{'plans':[dict(action='defer',reason='Inspect primary literature on context-dependent computation',request_json='{"literature_query":{"query":"context-dependent computation","limit":1}}')]})
 result=cycle(root)
 assert result['queries_completed']==1 and not result['errors']
 assert sha(root/'data/campaign.sqlite')==before
 answer=next((root/'research_records/evidence_tables_v1/query_results').glob('*.json'))
 from experiments.cloud_open_research_v1.records import unseal
 value=unseal(answer)
 assert value['result']['table']=='literature' and value['result']['rows']
 assert value['model_calls']==0 and value['numerical_jobs']==0
 assert any('literature' in p.read_text() for p in (root/'communication').rglob('*.json'))
