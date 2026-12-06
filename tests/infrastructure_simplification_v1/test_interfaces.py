import json
import pytest
from experiments.cloud_open_research_v1.evidence_service import execute_query
from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy
from experiments.cloud_open_research_v1.tasks import scaffolding_task

def test_pair_policy_roundtrip():
 p=ResourcePolicy.pair({'last_percent':25,'spent':77,'reset':2000000000},24,'owner approval')
 d=p.definition();assert d['owner_weekly_limit']==75 and d['weekly_cumulative_dispatch_stop']==101
 assert ResourcePolicy.from_definition(d)==p
 with pytest.raises(ValueError):ResourcePolicy.pair({'last_percent':25,'spent':77,'reset':2000000000},49,'owner approval')

def test_distinct_tasks_do_not_change_globals():
 from experiments.srn_behavior_discovery_v2 import baseline24
 original=baseline24.make_prompt('open_critic',{},[])
 catalogue=scaffolding_task({'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':'catalogue'}})
 framing=scaffolding_task({'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':'framing'}})
 a=catalogue.prompt('open_critic',{},[]);b=framing.prompt('open_critic',{},[])
 assert 'catalogue' in a and 'framing' in b
 assert original==baseline24.make_prompt('open_critic',{},[])
 assert 'Investigate competing computational explanations' in a

def test_one_query_route_keeps_negative_values():
 data={'job':{'job_id':'job','identity':'abc','tables':{'trials':[{'seed':1,'condition':'A','final_A':-.125}]},'warnings':[],'coverage':{},'sources':{},'provenance':'fixture'}}
 q={'job_id':'job','table':'trials','columns':['seed','final_A'],'limit':None}
 x=execute_query(None,data,{'table_query':q},None)
 assert x['rows']==[{'seed':1,'final_A':-.125}]

def test_prompt_bytes_match_frozen_pre_refactor_roles():
 import hashlib
 from pathlib import Path
 expected=json.loads((Path(__file__).parents[2]/'docs/infrastructure_simplification_v1/PROMPT_PARITY.json').read_text())
 for arm,roles in expected.items():
  # This fixture verifies the retained legacy layout; future preparations
  # intentionally opt in to focused-v1 under the new owner request.
  from dataclasses import replace
  task=replace(scaffolding_task({'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':arm}}),prompt_organization='legacy-v1')
  for role,identity in roles.items():
   prompt=task.prompt(role,{'sample_saved_evidence':{'signed':-.125,'missing':None}},[])
   # Owner-authorized absolute-primary reporting instruction is the only
   # intentional change to this frozen pre-refactor prompt comparison.
   from experiments.srn_human_matched_v1.protocol import TRANSITION_GUIDANCE
   normalized=prompt.replace('\n'+TRANSITION_GUIDANCE,'')
   assert hashlib.sha256(normalized.encode()).hexdigest()==identity

def test_manifest_pins_task_and_quota_without_running(tmp_path):
 from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
 from experiments.cloud_open_research_v1.manifest import validate
 from research_search.common import write
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 d=prepare_arm(tmp_path/'run','framing',dict(allowance=dict(spent=77,last_percent=25,reset=2000000000),actual_CPU_seconds=0,holds=[]),24,tmp_path/'backup','unused',runtime_path=runtime)
 assert validate(tmp_path/'run',d)['lifecycle']=='experiments.cloud_open_research_v1.lifecycle'
 (tmp_path/'run/TASK.json').write_text('{}')
 with pytest.raises(ValueError,match='input changed'):validate(tmp_path/'run',d)

@pytest.mark.parametrize('version,previous',[('pair',dict(last_percent=25,spent=77,reset=123)),('total',dict(last_percent=7,spent=59,reset=123))])
def test_changed_approval_rejected(version,previous):
 p=ResourcePolicy.pair(previous,24,'owner') if version=='pair' else ResourcePolicy.total(previous)
 d=p.definition();d['owner_weekly_limit']+=1
 with pytest.raises(ValueError):ResourcePolicy.from_definition(d)

def test_status_requires_process_not_old_running_state(tmp_path):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1.engine import install
 from experiments.cloud_open_research_v1.status import project
 from research_search.common import write,sha
 s=Store(tmp_path/'data',LIMITS);install(s);s.close()
 write(tmp_path/'state.json',dict(status='running',round=9))
 write(tmp_path/'HEARTBEAT.json',dict(pid=999999999,at=100))
 before=sha(tmp_path/'data/campaign.sqlite')
 v=project(tmp_path,now=500)
 assert not v['controller']['verified'] and not v['drained']
 assert before==sha(tmp_path/'data/campaign.sqlite')

def test_one_memory_preserves_sources_and_interpretations(tmp_path):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1.engine import install
 from experiments.cloud_open_research_v1.memory import packet
 from experiments.cloud_open_research_v1.records import seal,unseal
 from research_search.common import write,sha
 s=Store(tmp_path/'data',LIMITS);install(s)
 write(tmp_path/'open_rounds/1/DECISION.json',dict(plans=[dict(action='defer',reason='Does negative transfer persist?',program='p',research_log={'predictions':[{'metric':'inactive gain','effect':'negative'}]})]))
 seal(tmp_path/'research_records/interpretations/a.json',dict(experiment_id='exp-r000001-p00',verdict='inconclusive',comparison='negative gain',implications='inspect controls'))
 before=sha(tmp_path/'data/campaign.sqlite');value=packet(tmp_path,s,[])
 q=value['questions'][0];assert q['assessments'][0]['verdict']=='inconclusive'
 assert q['scientific_resolution']=='agent_assessment_available'
 assert sha(tmp_path/q['source']['path'])==q['source']['sha256']
 full=unseal(tmp_path/value['source']);assert full['questions']==value['questions']
 assert before==sha(tmp_path/'data/campaign.sqlite');s.close()

def test_failure_classifier_does_not_replay_or_ignore_cleanup():
 from experiments.cloud_open_research_v1.recovery_state import classify
 r=dict(resources_removed=False,effective_configuration_verified=True,isolation={'passed':True},CPU_seconds=1,relay_CPU_seconds=.1)
 e=[{'type':'turn.failed','error':{'message':'max_output_tokens'}}]
 assert classify(r,e).kind=='containment_or_cleanup_unknown' and not classify(r,e).recoverable(False)
 r['resources_removed']=True
 assert classify(r,e).kind=='output_limit' and not classify(r,e).replay_allowed

def test_timing_keeps_unknowns_and_cpu_separate():
 from experiments.cloud_open_research_v1.timing import summarize
 value=summarize({'exec':dict(wall_seconds=4,CPU_seconds=.2,relay_CPU_seconds=.1,setup_wall_seconds=1,execution_wall_seconds=2,cleanup_wall_seconds=1)},10,3)
 assert value['unattributed_wall_seconds']==3
 assert value['operations']['exec']['CPU_seconds']==.2
 assert summarize({},5)['authentication_wall_seconds'] is None

@pytest.mark.parametrize("owner_enabled",[False,True])
def test_manager_publishes_one_memory_interface(tmp_path,owner_enabled):
 from research_search.orchestration.store import Store
 from research_search.common import write,read
 from experiments.cloud_development_search_v1 import controller as c
 from experiments.cloud_open_research_v1 import manager
 from experiments.cloud_open_research_v1.fixture import SOURCE
 old=tmp_path/'old';old.mkdir()
 policy=dict(usage_budget_mode='weekly_percentage',aggregate_token_cap=None,percentage_budget_owner_approved=True,weekly_baseline=58,owner_weekly_limit=95,stop_dispatch_percent=93,weekly_max_percentage_points=37,weekly_cumulative_dispatch_stop=35)
 write(old/'definition.json',policy);s=Store(old/'data',c.LIMITS);s.set('weekly_allowance',dict(reset=100,last_percent=2,spent=9));s.close()
 runtime=tmp_path/'runtime.json';write(runtime,dict(source_hashes={'contract.py':__import__('research_search.common',fromlist=['sha']).sha(c.ROOT/'experiments/cloud_role_runner_v1/contract.py')}));deps=tmp_path/'deps';(deps/'torch').mkdir(parents=True)
 root=tmp_path/'new';manager.prepare(root,runtime,'sha256:'+'a'*64,deps,budget_from=old)
 d=read(root/'definition.json');d.update(infrastructure_version='consolidated-lab-v1',evidence_throughput_version='evidence-throughput-v1');write(root/'definition.json',d)
 if owner_enabled:
  from experiments.cloud_open_research_v1.analysis_owner import assign
  d['analysis_owner_version']='analysis-owner-v1';write(root/'definition.json',d)
  assign(root,dict(program='fixture',parent=None,request={'question':'Are controls present?'},reason='interpret'),{})
 seen=[]
 def call(role,context,number):
  if role.startswith('open_review_owner_'):
   seen.append(role)
   return dict(status='concluded',verdict='unresolved',assessment='No matched control evidence',next_test='PI decides',uncertainties='missing controls',claims=[],missing_evidence=['matched controls'],commands=[])
  assert 'research_memory' in context
  assert not set(['review_memory','evidence_brief','evidence_board','empirical_flow'])&set(context)
  seen.append(role)
  if role=='open_critic':return dict(assessment='No execution requested',next_test='none',uncertainties='unassessed')
  if owner_enabled and role in ['open_pi','open_critic']:
   assert context['research_memory']['analysis_ownership']['questions'][0]['status']=='concluded'
   assert any(r.startswith('open_review_owner_') for r in seen)
  if role=='open_pi':return dict(plans=[],reason='fixture complete',stop=True,addressed_message_ids=[])
  return dict(id=role,hypothesis='fixture',alternative='other',source=SOURCE)
 assert manager.run(root,None,call=call)['status']=='completed'
 assert 'open_pi' in seen
