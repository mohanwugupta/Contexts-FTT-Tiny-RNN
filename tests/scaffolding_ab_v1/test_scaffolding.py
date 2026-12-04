import copy,json
from pathlib import Path
from experiments.srn_scaffolding_ab_v1.protocol import payload, review, prepare

def event(n,question='q',**kw):
 return dict(round=n,plans=[dict(action='defer',reason=question,request_json=json.dumps({'decision_question':{'uncertainty':question}}))],results=[],errors=[],**kw)

def test_same_permissions_and_shared_frame_only_catalogue_differs():
 a=payload('catalogue');b=payload('framing')
 assert a['shared']==b['shared'] and a['review_policy']==b['review_policy']
 assert a['permissions']==b['permissions']
 assert a['catalogue'] and b['catalogue'] is None
 assert 'initialization' in a['catalogue'].lower()
 assert 'initialization' not in b['shared'].lower()

def test_repeated_unresolved_question_triggers_advisory_not_gate():
 r=review([event(1),event(2),event(3),event(4)])
 assert r['due'] and r['advisory_only'] and not r['block_dispatch']
 assert 'repeated_question' in r['signals']
 assert r['review_kind']=='hypothesis_and_literature'
 assert review([event(1)]*8)['due'] is False

def test_access_errors_route_to_access_diagnosis_without_scientific_failure():
 h=[event(i) for i in range(1,5)]
 h[-1]['errors']=['table query missing columns']
 r=review(h)
 assert r['due'] and r['review_kind']=='access_and_execution_first'
 assert r['scientific_verdict']=='unassessed'

def test_new_successful_measurements_prevent_no_measurement_trigger():
 h=[event(i,question=str(i)) for i in range(1,5)]
 h[-1]['results']=[dict(job_id='new',status='completed',artifact_files=['report.json'])]
 assert not review(h)['due']

def test_response_does_not_mutate_history_and_review_cooldown():
 h=[event(i) for i in range(1,5)];before=copy.deepcopy(h)
 assert review(h,last_review_round=3)['due'] is False
 assert h==before

def test_prepare_is_exclusive_and_has_no_launch_or_resource_authorization(tmp_path):
 out=tmp_path/'study';prepare(out)
 m=json.loads((out/'STUDY.json').read_text())
 assert m['launched'] is False and m['resource_allocation'] is None
 assert m['experimental_unit']=='independent_lab_run'
 assert len(list((out/'agent_packets').glob('*.json')))==2
 import pytest
 with pytest.raises(FileExistsError):prepare(out)

def test_context_disabled_by_default_and_selected_arm_survives_prompt():
 from experiments.srn_scaffolding_ab_v1.protocol import context,neutralize
 assert context({},[]) is None
 for arm in ('framing','catalogue'):
  packet=context({'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':arm}},[])
  text='Investigate contextual encoding/presentation mechanisms within a minimal shared SRN; other fixed task text.'
  result=neutralize(text,{'research_scaffolding':packet})
  assert 'Investigate contextual encoding/presentation' not in result
  assert 'other fixed task text' in result
 assert neutralize(text,{})==text

def test_informative_saved_review_is_evidence_even_without_training():
 h=[event(i,question=str(i)) for i in range(1,5)]
 h[-1]['results']=[dict(action='analyze',review={'assessment':'negative result excludes an account'})]
 assert not review(h)['due']

def test_actual_human_prompt_has_only_opted_in_catalogue_and_neutral_objective():
 from experiments.srn_behavior_discovery_v2 import baseline24
 from experiments.srn_human_matched_v1.runner import task_configuration
 from experiments.srn_scaffolding_ab_v1.protocol import context
 with task_configuration():
  original=baseline24.make_prompt('open_pi',{},[])
  assert 'Investigate contextual encoding/presentation mechanisms' in original
  for arm in ('framing','catalogue'):
   c={'research_scaffolding':context({'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':arm}},[])}
   prompt=baseline24.make_prompt('open_pi',c,[])
   assert 'Investigate contextual encoding/presentation mechanisms' not in prompt
   assert ('SRN intervention catalogue v1' in prompt)==(arm=='catalogue')
   assert 'Primary boundary discontinuity is ABS' in prompt
   assert 'No published mechanism, network recipe, winning settings' in prompt
