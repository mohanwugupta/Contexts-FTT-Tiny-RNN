import copy,json
import jsonschema,pytest
from experiments.cloud_open_research_v1.planning import schema_for,normalize_review_reply
from experiments.cloud_open_research_v1.prompt_organization import render
from experiments.cloud_open_research_v1.tasks import Task

@pytest.mark.parametrize('role,key',[('open_critic','analysis_checks'),('open_pi','analysis_dispositions')])
def test_empty_review_field_is_host_fact_not_model_wire_requirement(role,key):
 schema=schema_for(role,decision_loop=True,question_fidelity=True,review_packets=[])
 assert key not in schema['properties'] and key not in schema['required']
 assert '__no_pending_reports__' not in json.dumps(schema)
 raw={'assessment':'synthetic','next_test':'synthetic','uncertainties':'synthetic','experiment_assessments':[]} if role=='open_critic' else {'plans':[],'reason':'synthetic','stop':False,'addressed_message_ids':[],'experiment_assessments':[]}
 jsonschema.validate(raw,schema)
 before=copy.deepcopy(raw);normal=normalize_review_reply(role,raw,[])
 assert raw==before and normal==dict(raw,**{key:[]})
 # Canonical form also satisfies unchanged legacy schema; saved legacy reply remains readable.
 jsonschema.validate(normal,schema_for(role,decision_loop=True,question_fidelity=True))
 assert normalize_review_reply(role,normal,[])==normal
 with pytest.raises(ValueError):normalize_review_reply(role,dict(raw,**{key:[{'invented':True}]}),[])


def test_pending_reports_keep_bound_reviews_and_legacy_schema_unchanged():
 packet={'report_handle':'report-real'}
 s=schema_for('open_critic',decision_loop=True,question_fidelity=True,review_packets=[packet])
 assert s['properties']['analysis_checks']['items']['properties']['report_handle']['enum']==['report-real']
 assert 'analysis_checks' in s['required']
 s=schema_for('open_critic',decision_loop=True,question_fidelity=True)
 assert 'question_id' in s['properties']['analysis_checks']['items']['required']


@pytest.mark.parametrize('role',['open_critic','open_pi'])
def test_assessment_turn_does_not_get_author_output_imperative(role):
 text='Operational contract (not a proposed scientific mechanism): return executable Python with run(request, output_dir) and predict(request, checkpoint_dir). Use CPU PyTorch/numpy and standard Python already installed.'
 task=Task('synthetic','objective',text,'guidance',(),prompt_organization='focused-v1')
 prompt=render(task,role,{},[])
 assert 'return executable Python' not in prompt and 'Candidate implementation requirements' in prompt
 assert 'run(request, output_dir)' in prompt and 'Use CPU PyTorch/numpy' in prompt
 assert text==task.interface
 assert 'return executable Python' in render(task,'open_initialization',{},[])


def test_full_author_contract_remains_exact_in_retained_task(tmp_path):
 from experiments.cloud_open_research_v1.prompt_transport import assemble
 from experiments.cloud_open_research_v1 import records
 interface='Operational contract (not a proposed scientific mechanism): return executable Python with run(request, output_dir) and predict(request, checkpoint_dir). Scientific requirements stay fixed.'
 task=Task('synthetic','objective',interface,'fixed guidance',(),prompt_organization='focused-v1')
 messages=[{'id':'owner','text':'Retain adverse evidence'}]
 prompt=assemble(tmp_path,'critic',task,'open_critic',{'adverse':'negative'},messages)
 record=next((tmp_path/'research_records/prompt_transport_v1').glob('*-organized-*.json'))
 full=records.unseal(record)
 assert full['task']['interface']==interface and full['owner_messages']==messages
 assert full['context']['adverse']=='negative' and 'Scientific requirements stay fixed.' in prompt


def test_missing_review_packet_is_not_an_empty_fact():
 raw={'assessment':'missing review metadata'}
 assert normalize_review_reply('open_critic',raw,None) is raw
 schema=schema_for('open_critic',decision_loop=True,question_fidelity=True,review_packets=None)
 assert 'analysis_checks' in schema['properties']
 assert 'question_id' in schema['properties']['analysis_checks']['items']['required']
