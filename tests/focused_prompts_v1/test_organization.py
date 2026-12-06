import json
from experiments.cloud_open_research_v1.tool_registry import tools, help_for
from experiments.cloud_open_research_v1.prompt_organization import prepare
from experiments.cloud_open_research_v1.tasks import Task


def test_registry_help_matches_schema():
    from experiments.cloud_open_research_v1.analysis_owner import COMMAND
    assert set(COMMAND['properties']['kind']['enum'])==set(tools())
    for name in tools():
        h=help_for(name)
        assert h['name']==name and h['example'] and h['payload_schema']


def test_analyst_routing_preserves_human_and_negative_results(tmp_path):
    task=Task('test','patterns','interface','guidance',(),prompt_organization='focused-v1')
    context={'analysis_owner':{'id':'q','question':'inspect job-a','parent':'job-a','instructions':'DUPLICATE','initial_context':{'all_trials':[1,2,3]},'prior_notes':'Gain reversed; no support','missing_evidence':['late controls'],'uncertainties':'mechanism unresolved','evidence':[]}}
    messages=[{'id':'human','text':'Keep adverse results','target':'all'}, {'id':'evtbl-answer-a','text':'query answer','structured_evidence':{'query':{'job_id':'job-a'},'rows':[[1]]}}, {'id':'evtbl-answer-b','text':'query answer','structured_evidence':{'query':{'job_id':'job-b'},'rows':[[999]]}}]
    local,selected=prepare(tmp_path,'label',task,'open_review_owner_q_t1',context,messages)
    assert [m['id'] for m in selected]==['human','evtbl-answer-a']
    assert 'instructions' not in local['analysis_owner']
    assert local['analysis_owner']['prior_notes']=='Gain reversed; no support'
    assert local['analysis_owner']['missing_evidence']==['late controls']
    from experiments.cloud_open_research_v1.prompt_transport import load_page
    ref=local['prompt_documents']['full_context']
    page=load_page(tmp_path,dict(ref,json_path=['owner_messages',2],offset=0))
    assert '999' in json.dumps(page)
    assert messages[2]['structured_evidence']['rows']==[[999]]


def test_pi_packet_unchanged(tmp_path):
    t=Task('test','p','i','g',(),prompt_organization='focused-v1')
    messages=[{'id':'page','structured_evidence':{'rows':[[1]]},'delivery_page_id':'id'}]
    _,selected=prepare(tmp_path,'label',t,'open_pi',{},messages)
    assert selected==messages


def test_decision_record_retains_adverse_and_unresolved(tmp_path):
    task=Task('test','p','i','g',(),prompt_organization='focused-v1')
    q={'id':'q','working_notes':'Opposite effect observed','verdict':'unresolved','missing_evidence':['late controls'],'latest_report':{'assessment':'negative result'},'evidence_index':[{'id':'e','data':[1]*100}],'reports':[{'source':'old'}]}
    context={'research_memory':{'analysis_ownership':{'questions':[q]}}}
    local,_=prepare(tmp_path,'memory',task,'open_pi',context,[])
    summary=local['research_memory']['analysis_ownership']['questions'][0]
    assert summary['working_notes']=='Opposite effect observed' and summary['missing_evidence']==['late controls']
    assert 'evidence_index' not in summary and summary['retained_evidence_items']==1
    assert 'evidence_index' in context['research_memory']['analysis_ownership']['questions'][0]


def test_help_is_callable_in_analyst_and_query_interfaces(tmp_path):
    from experiments.cloud_open_research_v1.analysis_owner import execute_command
    from experiments.cloud_open_research_v1.evidence_service import execute_query
    result=execute_command(tmp_path,{'id':'q','evidence':[]},{'kind':'help','payload_json':'{"topic":"assay-summary"}'},0)
    assert result['retained_source']
    assert execute_query(tmp_path,{}, {'help_query':{'topic':'saved-compare'}})['table']=='tool_help'


def test_old_task_loads_legacy_and_new_task_selects_focused(tmp_path):
    from research_search.common import sha
    from experiments.cloud_open_research_v1.tasks import human_task
    value={'version':'explicit-task-v1','name':'old','patterns':'p','interface':'i','guidance':'g','roles':[]}
    path=tmp_path/'TASK.json';path.write_text(json.dumps(value))
    old=Task.load(tmp_path,{'file':'TASK.json','sha256':sha(path)})
    assert old.prompt_organization=='legacy-v1'
    assert human_task(scaffolding=True).prompt_organization=='focused-v1'


def test_matching_explicit_scope_and_unknown_scope(tmp_path):
    task=Task('test','p','i','g',(),prompt_organization='focused-v1')
    context={'analysis_owner':{'id':'q','parent':'job-a'}}
    messages=[{'id':'evtbl-answer-explicit','question_id':'q','structured_evidence':{'rows':[[1]]}}, {'id':'evtbl-answer-unknown','structured_evidence':{'rows':[[2]]}}]
    local,selected=prepare(tmp_path,'scope',task,'open_review_owner_q_t1',context,messages)
    assert len(selected)==1 and selected[0]['id']=='evtbl-answer-explicit'
    assert local['prompt_documents']['deferred_messages'][0]['id']=='evtbl-answer-unknown'


def test_analyst_instructions_not_duplicated(tmp_path):
    from experiments.cloud_open_research_v1.prompt_transport import assemble
    from experiments.cloud_open_research_v1.prompt_organization import ANALYST
    t=Task('test','p','i','g',(),prompt_organization='focused-v1')
    c={'analysis_owner':{'id':'q','question':'q','instructions':ANALYST,'initial_context':{'payload':'large retained data'}}}
    text=assemble(tmp_path,'analyst',t,'open_review_owner_q_t1',c,[])
    assert text.count(ANALYST)==1
    assert 'large retained data' not in text


def test_adaptation_preserves_exact_pi_message_for_acknowledgement(tmp_path):
    from experiments.cloud_open_research_v1.prompt_transport import assemble
    t=Task('test','p','i','g',(),prompt_organization='focused-v1')
    messages=[{'id':'evtbl-answer-a','delivery_page_id':'page','structured_evidence':{'rows':[['x'*200000]]}}]
    text=assemble(tmp_path,'pi-big',t,'open_pi',{'history':'y'*200000},messages)
    actual=json.JSONDecoder().raw_decode(text.split('OWNER MESSAGES ',1)[1])[0]
    assert actual==messages


def test_registry_unknown_help_fails_with_actionable_index():
    import pytest
    with pytest.raises(ValueError,match='index'):help_for('not-a-tool')


def test_focused_task_version_and_task_help_roundtrip(tmp_path):
    from experiments.cloud_open_research_v1.tool_registry import help_for
    t=Task('test','scientific patterns','full method contract','budgets',(),prompt_organization='focused-v1')
    manifest=t.save(tmp_path)
    (tmp_path/'definition.json').write_text(json.dumps({'task_manifest':manifest}))
    loaded=Task.load(tmp_path,manifest)
    assert loaded.prompt_organization=='focused-v1'
    doc=help_for('task',tmp_path)
    assert doc['task']['interface']=='full method contract'
    assert doc['task']['guidance']=='budgets'


def test_deferred_help_is_served_by_existing_companion(tmp_path):
    import runpy
    from pathlib import Path
    fixture=runpy.run_path(str(Path(__file__).parents[1]/'lab_tools_v1/test_tools.py'))['fixture']
    root=fixture(tmp_path/'run')
    path=root/'open_rounds/1/DECISION.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'plans':[{'action':'defer','request_json':'{"help_query":{"topic":"behavior-summary"}}'}]}))
    from experiments.cloud_open_research_v1.table_companion import cycle
    from experiments.cloud_open_research_v1 import records
    state=cycle(root)
    assert state['queries_completed']==1
    answer=records.unseal(root/next(iter(state['queries'].values()))['path'])
    assert answer['result']['table']=='tool_help'
    assert answer['model_calls']==0 and answer['numerical_jobs']==0


def test_related_jobs_and_adverse_measurements_stay_inline(tmp_path):
    t=Task('test','p','i','g',(),prompt_organization='focused-v1')
    context={'analysis_owner':{'id':'q','parent':'enabled','related_job_ids':['disabled']}}
    messages=[{'id':'evtbl-answer-control','structured_evidence':{'query':{'job_id':'disabled'},'rows':[[-.25]]}}]
    _,selected=prepare(tmp_path,'control',t,'open_review_owner_q_t1',context,messages)
    assert selected==messages
