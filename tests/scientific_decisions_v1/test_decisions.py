def test_design_reports_overlap_without_blocking():
 from experiments.lab_tools_v1.science import design
 v=design({'predictions':[{'hypothesis_id':'a','metric':'mean_absolute_boundary','unit':'CE','expected':[0,.1]},{'hypothesis_id':'b','metric':'mean_absolute_boundary','unit':'CE','expected':[.05,.2]}]})
 assert v['comparisons'][0]['overlap'] is True and v['block_dispatch'] is False


def test_forecasts_keep_residual_missing_ambiguity_and_signed_differences():
 from experiments.lab_tools_v1.science import check
 p=dict(hypothesis_id='h',metric='mean_signed_boundary',unit='CE',selector={'condition':'A'},expected=[-.2,-.1])
 rows=[dict(trial_id='t',condition='A',mean_signed_boundary=.1)]
 assert check(p,rows)['status']=='outside_declared_range'
 assert check(p,[])['status']=='missing'
 assert check(p,rows+rows)['status']=='ambiguous'
 assert check(dict(p,reference_job='old'),rows)['status']=='missing_reference'
 v=check(dict(p,reference_job='old'),rows,[dict(rows[0],mean_signed_boundary=.25)])
 assert v['status']=='within_declared_range' and abs(v['observation']['value']+.15)<1e-12
 assert check(dict(p,unit='ms'),rows)['status']=='uncheckable'


def test_unit_bootstrap_never_counts_duplicate_measurements_as_subjects():
 from experiments.lab_tools_v1.human_comparison import summarize
 base=dict(domain='model',metric='learning',unit='CE',condition='A',block=1,configuration='c')
 v=summarize([dict(base,unit_id='weights1',value=1),dict(base,unit_id='weights1',value=1)])[0]
 assert v['identified_units']==1 and v['bootstrap_95_CI'] is None
 v=summarize([dict(base,unit_id=None,value=1,n=20,uncertainty={'SEM':.1})])[0]
 assert v['bootstrap_95_CI'] is None and v['reported_n']==[20]
 v=summarize([dict(base,unit_id=None,value=1),dict(base,unit_id=None,value=2)])[0]
 assert v['mean'] is None and v['aggregation_status']=='ambiguous_unidentified_units'


def test_human_schema_preserves_units_and_provenance(tmp_path):
 import json,pytest
 from experiments.lab_tools_v1.human_comparison import load_human
 p=tmp_path/'human.json';v=dict(schema='human-comparison-v1',data_kind='digitized_aggregate',source_url='https://example.org/paper',measurement_description='Digitized RT, not raw participant data',rows=[dict(metric='learning',unit='ms',condition='A',block=1,value=500,n=20)])
 p.write_text(json.dumps(v));data,rows=load_human(p)
 assert rows[0]['unit']=='ms' and rows[0]['unit_id'] is None
 v['rows'][0]['unit']='CE';p.write_text(json.dumps(v))
 with pytest.raises(ValueError):load_human(p)


def test_matrix_retains_contradictions_and_marks_retrospective(tmp_path):
 import json
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1 import engine,records
 from experiments.lab_tools_v1.science import project
 from research_search.common import write,sha
 store=Store(tmp_path/'data',LIMITS);engine.install(store);store.control('running')
 candidate=dict(id='p',hypothesis='account',alternative='other',source='def run(r,o):pass\ndef predict(r,p):pass\n');engine.register(store,candidate)
 store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',('job','p','pilot',None,'completed','cpu','{}','{}'));store.db.commit();store.close()
 p=dict(experiment_id='e',job_id='job',program='p',timing='historical_unverified',design={'forecasts':[dict(hypothesis_id='h',metric='mean_signed_boundary',unit='CE',expected=[-.2,-.1])]},predictions=[],source='saved')
 b=dict(programs=[candidate],experiments=[dict(job_id='job',status='completed',proposal_ids=['e'])],proposals=[p],assessments=[])
 # Supply a trusted synthetic cached audit through the public helper for unit test.
 import unittest.mock
 with unittest.mock.patch('experiments.lab_tools_v1.science.cached_rows',return_value=[dict(trial_id='t',mean_signed_boundary=.1)]):v=project(tmp_path,b)
 assert len(v['contradictions'])==1 and not v['contradictions'][0]['prospective']
 assert v['matrix'] and v['matrix'][0]['scientific_verdict']=='unassessed'


def test_benchmark_replay_does_not_read_withheld_data(tmp_path):
 import json
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1 import engine,records
 from experiments.lab_tools_v1.benchmark_replay import replay
 from research_search.common import write,sha
 root=tmp_path/'run';store=Store(root/'data',LIMITS);engine.install(store);store.control('running')
 source=dict(id='p',hypothesis='account',alternative='other',source='def run(r,o):pass\ndef predict(r,p):pass\n');engine.register(store,source)
 for jid,condition in [('dev','candidate'),('secret','heldout-selected')]:
  plan=dict(action='pilot',program='p',parent=None,request={'condition':condition},cpu_seconds=5,wall_seconds=10,reason='test',outcomes='measure')
  store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',(jid,'p','pilot',None,'completed','cpu-'+jid,json.dumps(plan),'{}'))
  folder=root/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)
  if jid=='dev':write(folder/'report.json',{'measurement':1});write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
  else:(folder/'report.json').write_text('INVALID PRIVATE DATA, never parse')
 store.db.commit();store.close()
 records.seal(root/'research_records/proposals/dev.json',dict(experiment_id='e',job_id='dev',timing='prospective',raw_plan=dict(program='p',request={'condition':'candidate'}),research_log={}))
 before=sha(root/'data/campaign.sqlite');v=replay(root,tmp_path/'out');assert v['development_jobs']==1 and not v['withheld_read']
 data=json.loads((tmp_path/'out/DEVELOPMENT_REPLAY.json').read_text())
 assert data['development_measurements'][0]['reported_measurements']=={'measurement':1}
 assert sha(root/'data/campaign.sqlite')==before


def test_live_context_includes_decision_memory_without_promoting_hypothesis(tmp_path):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1 import engine,research_cycle
 s=Store(tmp_path/'data',LIMITS);engine.install(s);s.control('running')
 board=research_cycle.build(tmp_path,s,[]);context=research_cycle.context(board)
 assert 'scientific_decisions' in board and 'scientific_decisions' in context
 assert board['scientific_decisions']['block_dispatch'] is False
 assert board['full_target_status']=='unassessed';s.close()


def test_future_preparation_pins_decision_helpers_without_launching(tmp_path,monkeypatch):
 import pytest
 from pathlib import Path
 from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
 from experiments.cloud_open_research_v1 import manifest
 from research_search.common import write
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 d=prepare_arm(tmp_path/'run','framing',dict(allowance=dict(spent=77,last_percent=25,reset=2000000000),actual_CPU_seconds=0,holds=[]),24,tmp_path/'backup','unused',runtime_path=runtime)
 assert 'experiments/lab_tools_v1/science.py' in d['toolkit_source_hashes']
 manifest.validate(tmp_path/'run',d);original=manifest.sha
 monkeypatch.setattr(manifest,'sha',lambda p:'changed' if Path(p).name=='science.py' else original(p))
 with pytest.raises(ValueError,match='toolkit source changed'):manifest.validate(tmp_path/'run',d)


def test_cli_pattern_report_uses_model_only_panels_when_no_human_data(tmp_path,monkeypatch):
 from experiments.lab_tools_v1.human_comparison import report
 import json
 data=dict(source={},trials=[dict(trial_id='t',condition='alternating_A',seed=0,initial_parameter_sha256='weights',reset_policy='zero',schedule_complete=True,probe_coverage=0,errors=[],probe_errors=[],block_learning=[],boundaries=[dict(block=2,absolute=.1,signed=-.1)],analyzed_sequences=[dict(block=1,sequence=2,loss=1.),dict(block=10,sequence=10,loss=.3)])],raw_trial_metadata={})
 monkeypatch.setattr('experiments.lab_tools_v1.api.observations',lambda r,j:data)
 value=report(tmp_path/'run',['j'],tmp_path/'out')
 assert value['human_status']=='missing'
 text=(tmp_path/'out/REPORT.md').read_text()
 assert 'mirror human behavioral patterns' in text and 'not fit CE numerically' in text
 patterns=json.loads((tmp_path/'out/PATTERNS.json').read_text());assert patterns['trials'][0]['observations']['signed_boundary']==-.1


def test_malformed_optional_forecast_and_trace_do_not_block_science(tmp_path):
 from experiments.lab_tools_v1.science import design
 from experiments.srn_human_matched_v1.audit import audit_job
 from research_search.common import write,sha
 value=design({'forecasts':None});assert value['warnings'] and not value['block_dispatch']
 write(tmp_path/'HUMAN_PROTOCOL.json',{'id':'p'})
 folder=tmp_path/'open_attempts/job/artifacts';folder.mkdir(parents=True);write(folder/'human_sequence_trace.json',[])
 value=audit_job(tmp_path,{'human_protocol_file':'HUMAN_PROTOCOL.json','human_protocol_sha256':sha(tmp_path/'HUMAN_PROTOCOL.json')},'job',{'human_sequence_trace.json':sha(folder/'human_sequence_trace.json')})
 assert value['status']=='incomplete_protocol'
