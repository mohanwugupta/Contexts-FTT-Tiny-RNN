import json,copy
from pathlib import Path
import pytest
from research_search.common import write
from experiments.cloud_open_research_v1 import records


def enable(root):write(root/'definition.json',{'deterministic_analysis_version':'deterministic-analysis-v1','decision_loop_version':'decision-loop-v1','question_fidelity_version':'question-fidelity-v1'})

def test_trial_identity_aliases_and_conflicts():
 from experiments.cloud_open_research_v1.trial_identity import normalize
 from experiments.cloud_open_research_v1.evidence_tables import setting_metadata
 from experiments.lab_tools_v1.saved_analysis import config_identity
 item={'trial_id':'arbitrary','config_index':6,'configuration':{'hidden_size':8}}
 n=normalize(item)
 assert n['configuration_id']==6 and n['parameters']=={'hidden_size':8} and not n['issues']
 assert setting_metadata(item)['setting_index']==config_identity(item)==6
 bad=normalize(dict(item,setting_index=7));assert bad['issues'] and bad['configuration_id'] is None


def test_equivalent_explicit_windows_and_reject_noncontiguous():
 from experiments.lab_tools_v1.behavior_query import windows
 assert windows({'early':[2,3,4,5],'late':[6,7,8,9,10]})==windows({'early':[2,5],'late':[6,10]})
 with pytest.raises(ValueError,match='contiguous'):windows({'early':[2,4,5]})


def test_delivered_citations_are_scoped_and_content_bound(tmp_path):
 from experiments.cloud_open_research_v1.evidence_registry import register,entries
 enable(tmp_path);owner={'id':'analysis-fixture','parent':'job-a','related_job_ids':[]}
 good={'id':'evtbl-answer-valid','structured_evidence':{'query':{'job_id':'job-a'},'rows':[[1]]}}
 other={'id':'evtbl-answer-other','structured_evidence':{'query':{'job_id':'job-b'},'rows':[[2]]}}
 register(tmp_path,owner,[good,other]);found=entries(tmp_path,owner['id'])
 assert [x['id'] for x in found]==[good['id']]
 register(tmp_path,owner,[good]);assert entries(tmp_path,owner['id'])==found
 with pytest.raises(ValueError,match='identity'):
  register(tmp_path,owner,[dict(good,structured_evidence={'query':{'job_id':'job-a'},'rows':[[99]]})])


def test_help_does_not_pause_question_or_lose_next_operation(tmp_path):
 from experiments.cloud_open_research_v1 import analysis_owner as o
 enable(tmp_path);q=o.assign(tmp_path,dict(program='p',parent=None,request={'question':'locate'},reason='test'),{})
 calls=[]
 def ask(role,context,number):
  calls.append(context)
  base=dict(status='working',verdict='unresolved',assessment='Need values',next_test='read',uncertainties='missing',claims=[],missing_evidence=['values'],observations='',interpretation='',coverage='none',competing_explanations=[],adverse_findings=[],answered_comparison_sha256='unspecified')
  return dict(base,commands=[{'kind':'help','payload_json':'{"topic":"source"}'}]) if len(calls)<3 else dict(base,status='concluded',commands=[])
 result=o.run_question(tmp_path,q['id'],1,ask)
 assert len(calls)==3 and result['status']=='concluded' and not result.get('handoff')
 assert calls[-1]['analysis_owner']['tool_arguments']


def test_host_report_binding_rejects_conflicting_or_stale_identity(tmp_path):
 from tests.decision_loop_v1.test_loop import ready
 from experiments.cloud_open_research_v1 import decision_loop as d
 q,p=ready(tmp_path);enable(tmp_path);p=d.packet(tmp_path)['pending'][0];handle=p['report_handle']
 check=dict(report_handle=handle,assessment='partial',controls='missing',alternatives='unknown',coverage='partial',conclusion_follows='unknown')
 pi=dict(report_handle=handle,disposition='defer',reason='missing',claim_change='unknown',next_action='retain',remaining_uncertainty='controls',decision_key='x',outcome='no_demonstrated_progress',followup_plan_indices=[],resolves_action_ids=[])
 value=d.record(tmp_path,2,{'analysis_checks':[check]},{'plans':[],'analysis_dispositions':[pi]})
 assert len(value['accepted'])==1 and value['accepted'][0]['question_id']==q['id']
 # Supplying a correct handle never excuses contradictory manually supplied identities.
 check['question_id']='different'
 value=d.record(tmp_path,3,{'analysis_checks':[check]},{'plans':[],'analysis_dispositions':[]},context={'pending':[p]})
 assert value['issues'] and not value['validated_checks']


def fixture_query():
 from tests.question_fidelity_v1.test_fidelity import data
 from experiments.srn_human_matched_v1.protocol import score_trace
 trace=data('trace.json');audit=score_trace(trace,data('protocol.json'))
 metadata={t['trial_id']:t for t in trace['trials']}
 design=dict(configurations=[trace['trials'][0]['configuration']],seeds=sorted({t['seed'] for t in trace['trials']}),conditions=['alternating_A','alternating_B','A_only','B_only','NoContext'])
 spec=dict(job_id='saved-job',selection={'configurations':[0]},windows={'early':[2,3,4,5],'late':[6,10]},metrics=['identity','learning','boundaries','trajectories'])
 return audit['trials'],metadata,design,spec


def test_exact_selected_saved_calculation_preserves_signs_windows_and_controls():
 from experiments.lab_tools_v1.behavior_query import compute
 trials,metadata,design,spec=fixture_query();r=compute(trials,metadata,design,spec)
 assert r['coverage']['complete'] and r['coverage']['expected_trials']==15 and len(r['rows'])==30
 row=r['rows'][0];trial=next(t for t in trials if t['trial_id']==row['trial_id'])
 bounds=[b['signed'] for b in trial['boundaries'] if 2<=b['block']<=5]
 assert row['boundaries']['absolute']['mean']==pytest.approx(sum(abs(v) for v in bounds)/4)
 assert row['boundaries']['signed']['mean']==pytest.approx(sum(bounds)/4)
 assert row['learning']['starting_active_CE']['available']==4
 assert r['coverage']['matched_control_contrasts']==36
 # Synthetic adverse control contrasts must stay negative, never be dropped or clipped.
 adverse=copy.deepcopy(trials)
 for t in adverse:
  if t['condition']=='A_only':
   for b in t['boundaries']:b['signed']=10.0
 negative=compute(adverse,metadata,design,spec)
 assert any(c['absolute_mean_difference']<0 for x in negative['rows'] for c in x['boundaries']['matched_controls'])
 assert all(len(x['trajectories'])==(x['blocks'][1]-x['blocks'][0]+1) for x in r['rows'])


def test_missing_duplicate_and_unequal_initialization_never_become_complete():
 from experiments.lab_tools_v1.behavior_query import compute
 trials,metadata,design,spec=fixture_query()
 missing=[t for t in trials if t['condition']!='NoContext'];r=compute(missing,metadata,design,spec)
 assert not r['coverage']['complete'] and len(r['coverage']['missing_trials'])==3
 assert any(c['status']=='missing_or_ambiguous_control' and c['absolute_mean_difference'] is None for x in r['rows'] for c in x['boundaries']['matched_controls'])
 bad=copy.deepcopy(trials);bad[0]['initial_parameter_sha256']='different'
 r=compute(bad,metadata,design,spec);assert not r['coverage']['complete']
 r=compute(trials+[copy.deepcopy(trials[0])],metadata,design,spec)
 assert not r['coverage']['complete'] and r['coverage']['duplicate_identities']
 spec['selection']['configurations']=[999];r=compute(trials,metadata,design,spec)
 assert not r['coverage']['complete'] and not r['rows'] and len(r['coverage']['missing_trials'])==15


def test_delivered_message_citation_completes_actual_owner_loop(tmp_path):
 from experiments.cloud_open_research_v1 import analysis_owner as o
 from experiments.cloud_open_research_v1.evidence_registry import register
 from experiments.cloud_open_research_v1.prompt_transport import load_page
 enable(tmp_path);q=o.assign(tmp_path,dict(program='p',parent='job-a',request={'question':'observation'},reason='test'),{})
 msg={'id':'evtbl-answer-supplied','structured_evidence':{'query':{'job_id':'job-a'},'rows':[[1]]}}
 def ask(role,ctx,n):
  refs=register(tmp_path,dict(id=q['id'],parent='job-a'),[msg])
  page=load_page(tmp_path,dict(source=refs[0]['retained_source'],sha256=refs[0]['retained_sha256'],json_path=['message','structured_evidence']))
  assert page['complete']
  return dict(status='concluded',verdict='supported',assessment='observed only',next_test='control',uncertainties='causal interpretation',claims=[{'claim':'value observed','evidence_ids':[msg['id']]}],missing_evidence=[],commands=[],observations='1',interpretation='descriptive',coverage='one packet',competing_explanations=[],adverse_findings=[],answered_comparison_sha256='unspecified')
 result=o.run_question(tmp_path,q['id'],1,ask)
 assert result['status']=='concluded' and not records.unseal(tmp_path/result['reports'][0]['source'])['unverified_evidence_ids']


def test_explicit_query_precomputed_and_durable_across_help_and_followup(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import analysis_owner as o
 from experiments.lab_tools_v1 import saved_analysis
 from experiments.cloud_open_research_v1.contract import digest
 enable(tmp_path);trials,meta,design,spec=fixture_query();spec['job_id']='job-a'
 invocations=[]
 def execute(root,kind,payload):
  from experiments.lab_tools_v1.behavior_query import compute
  invocations.append(payload);return compute(trials,meta,design,payload)
 monkeypatch.setattr(saved_analysis,'execute',execute)
 plan=dict(program='p',parent='job-a',request={'question':'explicit query','saved_behavior_query':spec},reason='compare')
 q=o.assign(tmp_path,plan,{})
 def ask(role,ctx,n):
  state=ctx['analysis_owner']['analysis_state'];assert state['operations'] and state['requested_operation']==dict(spec,windows={'early':[2,5],'late':[6,10]})
  return dict(status='concluded',verdict='unresolved',assessment='await interpretation',next_test='review',uncertainties='causal inference',claims=[],missing_evidence=['interpretation'],commands=[],observations='calculated',interpretation='unresolved',coverage='selected',competing_explanations=[],adverse_findings=[],answered_comparison_sha256='unspecified')
 done=o.run_question(tmp_path,q['id'],1,ask);assert len(invocations)==1
 follow=dict(program='p',parent='job-a',request={'question':'specific followup','followup_owner_id':q['id']},reason='interpret')
 linked=o.assign(tmp_path,follow,{})
 assert linked['analysis_steps']==done['analysis_steps'] and linked['evidence']==done['evidence']
 with pytest.raises(ValueError,match='scope'):o.assign(tmp_path,dict(follow,parent='other-job'),{})


def test_review_schema_uses_only_offered_handles_and_rejects_stale(tmp_path):
 import jsonschema
 from tests.decision_loop_v1.test_loop import ready
 from experiments.cloud_open_research_v1 import decision_loop as d
 from experiments.cloud_open_research_v1.planning import schema_for
 q,p=ready(tmp_path);enable(tmp_path);p=d.packet(tmp_path)['pending'][0]
 schema=schema_for('open_critic',decision_loop=True,question_fidelity=True,review_packets=[p])['properties']['analysis_checks']['items']
 assert schema['properties']['report_handle']['enum']==[p['report_handle']]
 assert 'report_sha256' not in schema['properties']
 bad=dict(report_handle='stale',assessment='partial',controls='missing',alternatives='unknown',coverage='partial',conclusion_follows='unknown')
 with pytest.raises(jsonschema.ValidationError):jsonschema.validate(bad,schema)
 value=d.record(tmp_path,2,{'analysis_checks':[bad]},{'analysis_dispositions':[]})
 assert not value['validated_checks'] and value['issues']


def test_absent_numeric_measurements_remain_unknown_not_complete():
 from experiments.lab_tools_v1.behavior_query import compute
 trials,metadata,design,spec=fixture_query();trials=copy.deepcopy(trials)
 trial=trials[0];trial['block_learning'][2]['gains']['A']=None
 trial['boundaries'][0]['signed']=None
 result=compute(trials,metadata,design,spec)
 assert not result['coverage']['complete']
 row=next(r for r in result['rows'] if r['trial_id']==trial['trial_id'] and r['window']=='early')
 assert row['learning']['A_gain']['missing']==1
 assert row['boundaries']['absolute']['missing']==1
 assert all(c['absolute_mean_difference'] is None for c in row['boundaries']['matched_controls'])


def test_new_interfaces_reach_focused_PI_and_analyst_prompts(tmp_path):
 from experiments.cloud_open_research_v1.tasks import Task
 from experiments.cloud_open_research_v1.prompt_organization import prepare
 enable(tmp_path);task=Task('fixture','objective','contract','guidance',(('open_pi','choose'),),prompt_organization='focused-v1')
 pi,messages=prepare(tmp_path,'pi',task,'open_pi',{},[])
 assert pi['saved_analysis_interface']['payload_schema']['required']==['job_id','selection','windows','metrics']
 assert 'report_handle' in pi['saved_analysis_interface']['followups']
 context={'analysis_owner':{'id':'analysis-prompt','parent':'job-a','evidence_index':[]}}
 msg={'id':'evtbl-real','structured_evidence':{'query':{'job_id':'job-a'},'rows':[[1]]}}
 analyst,messages=prepare(tmp_path,'analyst',task,'open_review_owner_fixture',context,[msg])
 assert analyst['analysis_owner']['delivered_citations'][0]['id']=='evtbl-real'
 assert messages==[msg]


def test_cpu_metering_reconciles_success_and_error_and_blocks_blind_retry(tmp_path):
 from experiments.cloud_open_research_v1.analysis_state import metered
 from research_search.orchestration.store import Store
 limits=dict(tokens=1000,cpu_seconds=10,wall_seconds=100,optimizer_steps=0,proposals=0)
 store=Store(tmp_path/'data',limits);state=dict(id='analysis-meter',turn=1);command={'kind':'help','payload_json':'{}'}
 try:
  assert metered(tmp_path,state,command,0,store,lambda *a:{'value':1})=={'value':1}
  row=store.db.execute('select status,actual from cpu').fetchone();assert row['status']=='reconciled' and row['actual']>=0
  with pytest.raises(ValueError,match='no blind retry'):metered(tmp_path,state,command,0,store,lambda *a:pytest.fail('No repeat'))
  with pytest.raises(ValueError,match='failed operation'):
   metered(tmp_path,dict(state,turn=2),command,0,store,lambda *a:(_ for _ in ()).throw(ValueError('failed operation')))
  assert not store.db.execute("select 1 from cpu where status!='reconciled'").fetchone()
 finally:store.close()


def test_no_pending_reports_and_evidence_schema_cannot_invent_handles():
 import jsonschema
 from experiments.cloud_open_research_v1.planning import schema_for
 schema=schema_for('open_critic',decision_loop=True,question_fidelity=True,review_packets=[])
 jsonschema.Draft202012Validator.check_schema(schema)
 assert 'analysis_checks' not in schema['properties'] and 'analysis_checks' not in schema['required']
 schema=schema_for('open_review_owner_fixture',decision_loop=True,question_fidelity=True,evidence_ids=['q1','evtbl-known'])
 prop=schema['properties']['claims']['items']['properties']['evidence_ids']
 jsonschema.validate(['evtbl-known'],prop)
 with pytest.raises(jsonschema.ValidationError):jsonschema.validate(['invented'],prop)


def test_same_index_with_different_parameters_is_not_a_matched_control():
 from experiments.lab_tools_v1.behavior_query import compute
 trials,metadata,design,spec=fixture_query();metadata=copy.deepcopy(metadata)
 control=next(t for t in trials if t['condition']=='A_only')
 metadata[control['trial_id']]['configuration']['hidden_size']=999
 result=compute(trials,metadata,design,spec)
 assert not result['coverage']['complete']
 assert any(c['status']=='unverified_identity_or_incomplete' and c['absolute_mean_difference'] is None for r in result['rows'] for c in r['boundaries']['matched_controls'])


def test_query_returns_complete_compact_tables_before_full_precision_drilldown():
 from experiments.lab_tools_v1.behavior_query import compute
 from experiments.lab_tools_v1.saved_analysis import compact
 from experiments.cloud_open_research_v1.prompt_transport import page
 trials,metadata,design,spec=fixture_query();full=compute(trials,metadata,design,spec)
 result=compact(full)
 assert len(result['rows'])==len(full['rows'])==30
 assert 'mean_absolute_boundary' in result['columns']
 assert result['coverage']==full['coverage']
 assert page(result,'retained-source','retained-hash')['complete']
 assert len(result['trajectories'])==135


def test_full_request_computation_delivered_evidence_review_and_followup(tmp_path):
 from tests.question_fidelity_v1.test_fidelity import data
 from experiments.cloud_open_research_v1 import engine,evidence,decision_loop as d
 from experiments.cloud_open_research_v1.evidence_registry import entries
 from experiments.cloud_open_research_v1.prompt_organization import prepare
 from experiments.cloud_open_research_v1.tasks import Task
 from experiments.cloud_open_research_v1.fixture import SOURCE
 from research_search.orchestration.store import Store
 from research_search.common import sha
 root=tmp_path/'fixture';root.mkdir();trace=data('trace.json')
 protocol=root/'HUMAN_PROTOCOL.json';write(protocol,data('protocol.json'))
 design=dict(configurations=[trace['trials'][0]['configuration']],seeds=sorted({x['seed'] for x in trace['trials']}),conditions=['alternating_A','alternating_B','A_only','B_only','NoContext'])
 enable(root);definition=json.loads((root/'definition.json').read_text());write(root/'definition.json',dict(definition,analysis_owner_version='analysis-owner-v1',human_protocol_file='HUMAN_PROTOCOL.json',human_protocol_sha256=sha(protocol)))
 folder=root/'open_attempts/saved-job/artifacts';folder.mkdir(parents=True)
 write(folder/'human_sequence_trace.json',trace);write(folder/'RESEARCH_METADATA.json',design)
 write(folder.parent/'ARTIFACTS.json',{p.name:sha(p) for p in folder.iterdir()})
 limits=dict(tokens=100000,cpu_seconds=30,wall_seconds=600,optimizer_steps=0,proposals=10)
 store=Store(root/'data',limits);engine.install(store);evidence.install(store)
 engine.register(store,dict(id='fixture-srn',hypothesis='fixture',alternative='unknown',source=SOURCE))
 store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',('saved-job','fixture-srn','pilot',None,'completed','fixture-only','{}',None))
 query=dict(job_id='saved-job',selection={'configurations':[0]},windows={'early':[2,3,4,5],'late':[6,10]},metrics=['identity','learning','boundaries','trajectories'])
 plan=dict(program='fixture-srn',parent='saved-job',action='analyze',request={'question':'Exact saved comparison','saved_behavior_query':query},reason='interpret the saved result')
 task=Task('fixture','objective','contract','guidance',(('open_pi','choose'),),prompt_organization='focused-v1');seen=[]
 def ask(role,context,number):
  seen.append(role);owner=context['analysis_owner'];assert owner['analysis_state']['operations']
  assert owner['evidence'][0]['data']['complete']
  message=dict(id='evtbl-scoped-real',structured_evidence={'query':{'job_id':'saved-job'},'rows':[[1]]})
  local,_=prepare(root,'fixture-'+str(number),task,role,context,[message]);assert local['analysis_owner']['delivered_citations']
  return dict(status='concluded',verdict='unresolved',assessment='Computed coverage is complete; mechanism remains unresolved',next_test='independent interpretation',uncertainties='mechanism',claims=[{'claim':'Selected saved measurements are available','evidence_ids':['q0','evtbl-scoped-real']}],missing_evidence=['mechanistic interpretation'],commands=[],observations='complete selected computation',interpretation='descriptive only',coverage='15 trials and36controls',competing_explanations=['shared learning'],adverse_findings=[],answered_comparison_sha256='unspecified')
 try:
  result=evidence.analyze(root,store,plan,1,0,ask,[])
  assert result['review']['analysis_status']=='concluded' and len(seen)==1
  packet=d.packet(root)['pending'][0];handle=packet['report_handle']
  assert packet['analysis_state']['requested_operation']['windows']['early']==[2,5]
  assert packet['analysis_state']['operations'][0]['computation_coverage']['matched_control_contrasts']==36
  check=dict(report_handle=handle,assessment='descriptive',controls='matched',alternatives='remain',coverage='complete selected data',conclusion_follows='partly')
  pi=dict(report_handle=handle,disposition='defer',reason='causal interpretation unresolved',claim_change='no mechanism established',next_action='retain uncertainty',remaining_uncertainty='mechanism',decision_key='fixture',outcome='no_demonstrated_progress',followup_plan_indices=[],resolves_action_ids=[])
  reviewed=d.record(root,2,{'analysis_checks':[check]},{'plans':[],'analysis_dispositions':[pi]})
  assert len(reviewed['accepted'])==1 and not reviewed['issues'] and not d.packet(root)['pending']
  assert store.db.execute('select count(*) from calls').fetchone()[0]==0
  assert not store.db.execute("select 1 from cpu where status!='reconciled'").fetchone()
  from experiments.cloud_open_research_v1.analysis_owner import assign
  follow=assign(root,dict(program='fixture-srn',parent='saved-job',request={'question':'Interpret this exact result','followup_owner_id':packet['question_id']},reason='followup'),{})
  assert follow['analysis_steps'] and {x['id'] for x in follow['evidence']}=={'q0','evtbl-scoped-real'}
 finally:store.close()
