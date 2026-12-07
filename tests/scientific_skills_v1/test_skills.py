import copy,json
from dataclasses import replace
from pathlib import Path
import pytest
from experiments.cloud_open_research_v1 import scientific_skills as s
from experiments.cloud_open_research_v1.tasks import Task
from experiments.cloud_open_research_v1.prompt_transport import assemble
from experiments.cloud_open_research_v1 import records, decision_loop


def task():
 return Task('synthetic','Explain the hidden dynamical phenomenon','Predict held-out interventions','Limits unchanged',(),prompt_organization='focused-v1',scientific_skills=s.snapshot())


def setup(root,t=None):
 t=t or task();ref=t.save(root)
 (root/'definition.json').write_text(json.dumps({'task_manifest':ref,'decision_loop_version':decision_loop.VERSION}))
 return t,ref


def test_exact_registry_and_pinned_task(tmp_path):
 t,ref=setup(tmp_path);loaded=Task.load(tmp_path,ref)
 assert loaded.scientific_skills==s.snapshot()
 assert len(s.snapshot()['skills'])==6
 for item in s.snapshot()['skills']:
  assert item['content']==(s.PROJECT/item['source']).read_text()
  assert s.text_hash(item['content'])==item['sha256']
 bad=copy.deepcopy(t.scientific_skills);bad['skills'][0]['content']+='changed'
 with pytest.raises(ValueError,match='skill'):s.validate(bad)


@pytest.mark.parametrize('role,expected',[
 ('open_pi',{'frame-question','update-research-direction','reflect-on-research'}),
 ('open_initialization',{'generate-explanations','design-informative-experiment'}),
 ('open_patch_p',{'generate-explanations','design-informative-experiment'}),
 ('open_review_owner_q_t1',{'frame-question','evaluate-evidence'}),
 ('open_critic',{'frame-question','evaluate-evidence'})])
def test_routing_archive_and_objective(tmp_path,role,expected):
 t,_=setup(tmp_path);context={'analysis_owner':{'id':'q','question':'same probe across updates','missing_evidence':['reciprocal']},'negative_finding':'reversal retained'}
 before=copy.deepcopy(context);messages=[{'id':'owner','text':'Preserve original objective'}]
 text=assemble(tmp_path,'round-0001-'+role,t,role,context,messages)
 audit=records.unseal(tmp_path/'research_records/prompt_transport_v1'/('round-0001-'+role+'-ORGANIZATION.json'))
 g=audit['scientific_skills']
 assert {x['name'] for x in g['presented']}==expected
 assert g['skill_set_sha256']==s.snapshot()['sha256']
 assert context==before and 'reversal retained' in text and 'reciprocal' in text
 archived=records.unseal(tmp_path/g['input_source']['source'])
 assert archived['context']['scientific_reasoning']==g['guidance']
 for p in g['presented']:
  full=next(x for x in t.scientific_skills['skills'] if x['name']==p['name'])
  assert p['text'] in full['content'] and p['text'] in text
 if role=='open_pi':
  assert text.count(t.patterns)==1
  assert 'ORIGINAL RESEARCH OBJECTIVE' in text
  assert 'ordinary_planning_boundary' in text


def test_help_uses_run_snapshot_and_existing_interfaces(tmp_path):
 from experiments.cloud_open_research_v1.tool_registry import help_for
 from experiments.cloud_open_research_v1.analysis_owner import execute_command
 from experiments.cloud_open_research_v1.evidence_service import execute_query
 setup(tmp_path)
 assert len(help_for('scientific-skills',tmp_path)['skills'])==6
 r=help_for('skill:reflect-on-research',tmp_path)
 assert r['content']==next(x for x in s.snapshot()['skills'] if x['name']=='reflect-on-research')['content']
 assert 'scientific-skills' in json.dumps(help_for('index',tmp_path))
 a=execute_command(tmp_path,{'id':'q','evidence':[]},{'kind':'help','payload_json':'{"topic":"skill:reflect-on-research"}'},0)
 assert a['retained_source']
 assert execute_query(tmp_path,{}, {'help_query':{'topic':'skill:frame-question'}})['total_rows']==1
 with pytest.raises(ValueError):help_for('skill:../../secret',tmp_path)


def test_reflection_cues_are_advisory_and_cover_successful_progress():
 t=task()
 ordinary=s.guidance(t,'open_pi',{})
 assert ordinary['reflection']['triggers']==['ordinary_planning_boundary']
 context={'decision_loop':{'pending':[{'handoff':{'reason':'unchanged_synthesis'}}], 'outstanding_actions':[{'status':'failed_pending'}], 'research_direction_history':[{'plans':[{'action':'analyze'}]},{'plans':[{'action':'analyze'}]}]},'critique':{'experiment_assessments':[{'verdict':'supported','interpretation':'proxy improves'}]}}
 cue=s.guidance(t,'open_pi',context)['reflection']
 assert set(cue['triggers'])>={'stagnation_handoff','outstanding_followups','successive_analysis_followups','new_assessments','ordinary_planning_boundary'}
 assert 'continue' in cue['instruction'] and 'redirect' in cue['instruction'] and 'defer' in cue['instruction']
 assert 'reason' in cue['instruction'] and 'alternative' in cue['instruction']
 assert 'score' not in cue and 'stop' not in cue


def test_legacy_no_automatic_migration(tmp_path):
 from experiments.cloud_open_research_v1.tool_registry import help_for
 t=Task('old','p','i','g',(),prompt_organization='focused-v1');setup(tmp_path,t)
 text=assemble(tmp_path,'legacy',t,'open_pi',{},[])
 assert 'scientific_reasoning' not in text
 assert not help_for('scientific-skills',tmp_path)['enabled']
 assert Task.load(tmp_path,json.loads((tmp_path/'definition.json').read_text())['task_manifest']).scientific_skills is None


def test_all_direction_judgments_use_existing_reason_and_loop(tmp_path):
 setup(tmp_path)
 for n,choice in enumerate(['continue','redirect','defer'],1):
  decision={'plans':[],'reason':f'{choice}: original goal remains explanatory; alternative is a discriminating intervention','stop':False}
  decision_loop.record(tmp_path,n,{'analysis_checks':[]},decision)
 history=decision_loop.packet(tmp_path)['research_direction_history']
 assert [x['reason'].split(':')[0] for x in history]==['continue','redirect','defer']
 assert all('source' in x and 'sha256' in x for x in history)


def test_manifest_pins_skill_identity_and_rejects_definition_drift(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1.manifest import save,validate
 from research_search.common import read,write
 out,_=prepared(tmp_path);definition=read(out/'definition.json')
 definition['task_manifest']=task().save(out)
 definition['run_manifest']=save(out,definition)
 assert validate(out,definition)['scientific_skills']==s.identity(task().scientific_skills)
 definition['scientific_skills']['sha256']='wrong'
 with pytest.raises(ValueError,match='skills'):validate(out,definition)


def test_real_manager_existing_turns_and_retained_direction(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1 import manager
 from experiments.cloud_open_research_v1.fixture import SOURCE
 from research_search.common import read,write
 out,_=prepared(tmp_path);definition=read(out/'definition.json');t=task()
 definition.update(task_manifest=t.save(out),decision_loop_version=decision_loop.VERSION)
 write(out/'definition.json',definition);seen=[]
 def call(role,context,number):
  seen.append((number,role));prompt=assemble(out,f'round-{number:04d}-{role}',t,role,context,[])
  if role in manager.PROPOSERS:return dict(id=role,hypothesis='candidate',alternative='other',source=SOURCE)
  if role=='open_critic':return dict(assessment='negative result is informative',next_test='saved analysis',uncertainties='mechanism',experiment_assessments=[],analysis_checks=[])
  assert 'original objective' in prompt
  if number==2:assert context['decision_loop']['research_direction_history'][0]['reason']=='continue: saved evidence can distinguish alternatives'
  return dict(plans=[],reason='continue: saved evidence can distinguish alternatives' if number==1 else 'defer: evidence remains inconclusive',stop=number==2,addressed_message_ids=[],experiment_assessments=[],analysis_dispositions=[])
 manager.run(out,None,call=call,execute=lambda *a:pytest.fail('No numerical work'))
 assert seen==[(1,r) for r in manager.PROPOSERS]+[(1,'open_critic'),(1,'open_pi'),(2,'open_critic'),(2,'open_pi')]
 assert 'defer:' in decision_loop.packet(out)['research_direction_history'][-1]['reason']


def test_future_human_and_scaffolding_tasks_pin_skills():
 from experiments.cloud_open_research_v1.tasks import human_task,scaffolding_task
 assert human_task().scientific_skills==s.snapshot()
 for arm in ("framing","catalogue"):
  t=scaffolding_task({'research_scaffolding':{'arm':arm},'limits':{'wall_seconds':7200}})
  assert t.scientific_skills==s.snapshot()


def test_run_help_does_not_reload_current_source(tmp_path,monkeypatch):
 t,_=setup(tmp_path)
 monkeypatch.setattr(s,'snapshot',lambda:pytest.fail('Run help must use immutable TASK, not current source'))
 answer=s.help_for('skill:reflect-on-research',tmp_path)
 assert answer['content']==next(x for x in t.scientific_skills['skills'] if x['name']=='reflect-on-research')['content']


def test_legacy_manifest_has_no_implicit_skill_pin(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1.manifest import save,validate
 from research_search.common import read
 out,_=prepared(tmp_path);definition=read(out/'definition.json')
 definition['task_manifest']=Task('old','p','i','g',()).save(out)
 definition['run_manifest']=save(out,definition)
 assert 'scientific_skills' not in definition
 assert 'scientific_skills' not in validate(out,definition)


def test_new_branch_cue_does_not_force_a_pivot():
 t=task();context={'decision_loop':{'research_direction_history':[{'plans':[{'action':'develop','reason':'informative new branch'}]}]}}
 view=s.guidance(t,'open_pi',context)
 assert 'branch_planning' in view['reflection']['triggers']
 assert 'no forced pivot' in view['reflection']['instruction']


def test_reflection_stays_inline_when_entire_context_is_paged(tmp_path):
 t,_=setup(tmp_path)
 context={f'evidence_{i}':'x'*2000 for i in range(140)}
 context['decision_loop']={'pending':[{'handoff':{'reason':'unchanged_synthesis'}}]}
 text=assemble(tmp_path,'wide-pi',t,'open_pi',context,[])
 assert 'stagnation_handoff' in text
 assert 'Within this existing PI turn' in text


def test_catalogue_successor_defaults_to_one_hour_without_pair(tmp_path,monkeypatch):
 from experiments.srn_scaffolding_ab_v1 import launch
 (tmp_path/'prior').mkdir();(tmp_path/'prior/state.json').write_text('{"status":"completed"}')
 resources={'allowance':{'last_percent':70,'spent':122,'reset':1796888287},'holds':[{'id':'inherited_unknown_preflight_CPU','reserved':200,'actual':None}],'actual_CPU_seconds':10}
 monkeypatch.setattr(launch,'known_resources',lambda *a,**k:resources)
 seen=[]
 monkeypatch.setattr(launch,'prepare_arm',lambda *a,**k:seen.append((a,k)) or {'prepared':True})
 launch.prepare_catalogue(tmp_path/'new',tmp_path/'prior',tmp_path/'backup','archive',owner_instruction='one hour, catalogue only',runtime_path=tmp_path/'runtime.json')
 args,kwargs=seen[0]
 assert args[1]=='catalogue' and args[3]==3
 assert kwargs['window_seconds']==3600
 assert len(seen)==1


def test_catalogue_successor_cannot_bypass_unknown_usage(tmp_path,monkeypatch):
 from experiments.srn_scaffolding_ab_v1 import launch
 def held(*a,**k):raise ValueError('Unresolved model usage; no next arm')
 monkeypatch.setattr(launch,'known_resources',held)
 monkeypatch.setattr(launch,'prepare_arm',lambda *a,**k:pytest.fail('No launchable preparation from unknown resources'))
 with pytest.raises(ValueError,match='Unresolved model usage'):
  launch.prepare_catalogue(tmp_path/'new',tmp_path/'prior',tmp_path/'backup','archive',owner_instruction='one hour, catalogue only',runtime_path=tmp_path/'runtime.json')
 assert not (tmp_path/'new').exists()
