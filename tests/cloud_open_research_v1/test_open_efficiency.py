import json,time
from pathlib import Path
import pytest
from research_search.common import write,sha
from research_search.orchestration.store import Store
from experiments.cloud_open_research_v1 import engine,manager
from experiments.cloud_open_research_v1.fixture import SOURCE
from experiments.cloud_development_search_v1 import controller as c

def saved(tmp):
 s=Store(tmp/'data',c.LIMITS);engine.install(s);s.control('running');engine.register(s,dict(id='p',hypothesis='h',alternative='a',source=SOURCE))
 folder=tmp/'open_attempts/job/artifacts';folder.mkdir(parents=True);write(folder/'report.json',{'value':7});write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 return s,folder

def test_mixed_is_a_real_distinct_cue_and_is_not_added_to_training():
 from experiments.cloud_development_search_v1.controller import HERE
 cases,training=manager.default_cases(json.loads((HERE/'assets/development.json').read_text()))
 mixed=[x for x in cases if x['input']['context']=='Mixed']
 assert len(mixed)==28 and all(x['input']['cue']==[.5,.5,0] for x in mixed)
 assert {x['input']['context'] for x in training}=={'A','B'}
 assert all(x['input']['cue']==[0,0,0] for x in cases if x['input']['context']=='NoContext')

def test_review_conclusion_and_revision_audit_survive_history_compression():
 h=[dict(round=1,results=[dict(action='analyze',review={'assessment':'finding','next_test':'specific next action','uncertainties':'unknown'}),dict(action='develop',program='p',audit='source checked',deferred_work=['pending assay'])])]
 v=json.dumps(manager.compact_history(h))
 assert 'finding' in v and 'specific next action' in v and 'source checked' in v and 'pending assay' in v

def test_diagnostic_without_checkpoint_never_dispatches_prediction(tmp_path,monkeypatch):
 s,folder=saved(tmp_path);monkeypatch.setattr(engine,'run_job',lambda *a,**k:pytest.fail('No checkpoint: no prediction call'))
 result=engine.evaluate(tmp_path,{},s,dict(program='p',job_id='job'),time.time()+60)
 assert result['status']=='not_applicable_no_prediction_artifacts'
 assert s.totals()['reserved_cpu_seconds']==0
 s.close()

def test_review_cache_reuses_same_bytes_but_allows_justified_new_question(tmp_path):
 from experiments.cloud_open_research_v1.evidence import analyze,install
 s,folder=saved(tmp_path);install(s);seen=[]
 def ask(role,context,number):seen.append(number);return dict(assessment='finding',next_test='next',uncertainties='unknown')
 plan=dict(program='p',parent='job',request={'artifact':'report.json','question':'What does this show?'},reason='review')
 a=analyze(tmp_path,s,plan,1,0,ask,[]);b=analyze(tmp_path,s,plan,2,0,ask,[])
 assert len(seen)==1 and b['review_reused'] and b['review']==a['review']
 plan['request'].update(question='Is the estimator identifiable?',reanalysis_reason='Prior summary did not test identification')
 c2=analyze(tmp_path,s,plan,3,0,ask,[])
 assert len(seen)==2 and not c2['review_reused']
 s.close()

def test_full_report_beyond_old_preview_limit_is_visible(tmp_path):
 from experiments.cloud_open_research_v1.evidence import artifact_view
 write(tmp_path/'report.json',dict(long_field='x'*17000,tail_finding='critical measurement'))
 view,_=artifact_view(tmp_path,'report.json',{})
 assert view['complete'] and view['content']['tail_finding']=='critical measurement'

def test_large_json_coverage_and_section_selection_are_explicit(tmp_path):
 from experiments.cloud_open_research_v1.evidence import artifact_view
 write(tmp_path/'report.json',dict(large=['x'*2000]*30,summary='measured result'))
 view,_=artifact_view(tmp_path,'report.json',{})
 assert not view['complete'] and view['content']['summary']=='measured result'
 page,_=artifact_view(tmp_path,'report.json',{'json_path':['large'],'offset':10,'limit':2})
 assert page['page']['returned_items']==2 and page['page']['total_items']==30

def test_five_context_report_preserves_old_four_context_report(tmp_path,monkeypatch):
 s,folder=saved(tmp_path);(folder/'checkpoint.pt').write_bytes(b'checkpoint')
 write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json'),'checkpoint.pt':sha(folder/'checkpoint.pt')})
 cases,_=manager.default_cases({'tasks':[{'path':[0,1]}]});write(tmp_path/'EVALUATION_MIXED_v2.json',cases)
 d=dict(evaluation_file='EVALUATION_MIXED_v2.json',evaluation_sha256=sha(tmp_path/'EVALUATION_MIXED_v2.json'),evaluation_version='five-context-development-v2',evaluation_output_directory='open_evaluations_v2')
 old=tmp_path/'open_evaluations/job.json';write(old,{'old_report':True});old_bytes=old.read_bytes()
 def predict(root,definition,store,plan,deadline,mode=None):
  assert mode=='evaluate' and len(plan['request']['inputs'])==5
  assert next(x for x in plan['request']['inputs'] if x['context']=='Mixed')['cue']==[.5,.5,0]
  pred=root/'open_attempts/pred/artifacts';pred.mkdir(parents=True);write(pred/'RETURN.json',{'probabilities':[[.1,.7,.1,.1]]*4+[[.7,.1,.1,.1]]});write(pred.parent/'ARTIFACTS.json',{'RETURN.json':sha(pred/'RETURN.json')})
  return {'passed':True,'job_id':'pred'}
 monkeypatch.setattr(engine,'run_job',predict)
 report=engine.evaluate(tmp_path,d,s,dict(program='p',job_id='job'),time.time()+60)
 assert set(report['by_context'])=={'A','B','C','NoContext','Mixed'}
 assert report['scores']['n']==5 and report['legacy_four_context_scores']['n']==4
 assert report['legacy_four_context_scores']['accuracy']==1 and report['by_context']['Mixed']['accuracy']==0
 assert old.read_bytes()==old_bytes and (tmp_path/'open_evaluations_v2/job.json').is_file()
 s.close()

def test_thousand_round_cap_requires_owner_approved_open_version():
 d=dict(max_rounds=1000,experiment_protocol='open-research-v1',extended_round_cap_owner_approved=True)
 assert c.execution_limits(d)[0]==1000
 with pytest.raises(ValueError):c.execution_limits(dict(d,extended_round_cap_owner_approved=False))

def test_declared_custom_prediction_file_is_supported_and_missing_one_is_not(tmp_path):
 s,folder=saved(tmp_path);(folder/'custom.weights').write_bytes(b'opaque model state')
 write(folder/'RETURN.json',{'prediction_artifacts':['custom.weights']})
 write(folder.parent/'ARTIFACTS.json',{n:sha(folder/n) for n in ['report.json','custom.weights','RETURN.json']})
 assert engine.prediction_readiness(tmp_path,dict(job_id='job'))['ready']
 write(folder/'RETURN.json',{'prediction_artifacts':['absent.weights']})
 write(folder.parent/'ARTIFACTS.json',{n:sha(folder/n) for n in ['report.json','custom.weights','RETURN.json']})
 assert not engine.prediction_readiness(tmp_path,dict(job_id='job'))['ready']
 s.close()

def test_historical_partial_review_is_not_seeded_as_complete(tmp_path):
 from experiments.cloud_open_research_v1.evidence import install,prime_historical_reviews
 s,folder=saved(tmp_path);install(s);write(folder/'report.json',{'large':'x'*17000,'finding':'tail'})
 write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')});raw=(folder/'report.json').read_text()
 program={'id':'p','hypothesis':'h','alternative':'a','source':SOURCE};reply={'assessment':'a','next_test':'n','uncertainties':'u'}
 plan={'program':'p','parent':'job','request':{'artifact':'report.json'}}
 context={'plan':plan,'program':program,'saved_artifact_untrusted':raw[:12000]}
 request=tmp_path/'calls/round-01-open_review_0-request.json';write(request,{'context':context})
 write(tmp_path/'replies/round-01-open_review_0.json',reply);write(tmp_path/'open_rounds/1/open_review_0.json',{'reply':reply})
 assert prime_historical_reviews(tmp_path,s)==0
 context['saved_artifact_untrusted']=raw;write(request,{'context':context})
 assert prime_historical_reviews(tmp_path,s)==1
 s.close()

def test_partial_source_audit_is_not_claimed_complete(tmp_path):
 from experiments.cloud_open_research_v1.evidence import analyze,install
 s,folder=saved(tmp_path);install(s);source=SOURCE+'\n#'+'x'*40000
 engine.register(s,dict(id='big',hypothesis='h',alternative='a',source=source))
 def ask(role,context,number):
  assert not context['program']['source_complete']
  assert len(context['program']['source'])==32000
  return dict(assessment='partial source',next_test='fetch section',uncertainties='rest unavailable')
 result=analyze(tmp_path,s,dict(program='big',parent=None,request={},reason='source'),1,0,ask,[])
 assert not result['evidence_complete']
 s.close()

def test_compact_prior_keeps_inherited_negative_evidence_index():
 value={'historical_development_results':[],'inherited_evidence':{'historical_development_results':[{'candidate':'negative','classification':'inconclusive'}]},'interpretation':'not confirmation'}
 view=manager.prior_view(value)
 assert view['historical_result_count']==1 and view['historical_result_index'][0]['candidate']=='negative'
 assert view['interpretation']=='not confirmation'
