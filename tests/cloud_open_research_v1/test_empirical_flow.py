from experiments.cloud_open_research_v1 import empirical_flow,evidence,revisions
from experiments.cloud_open_research_v1.fixture import SOURCE

def test_source_bundle_includes_called_helpers_and_honest_coverage():
 source='def measure(x):\n return x+1\ndef run(request,output_dir):\n return measure(1)\ndef predict(request,checkpoint_dir):\n return {}\n'
 view=evidence._program_view(dict(id='p',hypothesis='h',alternative='a',source=source),{'source_symbols':['run'],'include_helpers':True},True)
 assert set(view['source_sections'])=={'run','measure'}
 assert view['source_sections']['measure']['complete']
 assert view['source_bundle_complete']

def test_soft_progress_signal_preserves_actions_and_retains_deferred_tasks():
 history=[dict(round=i,plans=[{'action':'analyze'}],results=[dict(action='analyze',review={'next_test':'measure paired losses'})]) for i in range(1,7)]
 view=empirical_flow.summarize(history)
 assert view['rounds_since_new_execution']==6 and view['advisories']
 assert 'measure paired losses' in str(view['followups'])
 assert view['force_execution'] is False
 history.append(dict(round=7,plans=[{'action':'pilot'}],results=[dict(job_id='fresh',mode='pilot',passed=True)]))
 assert empirical_flow.summarize(history)['rounds_since_new_execution']==0
 history.append(dict(round=8,plans=[{'action':'pilot'}],results=[dict(job_id='fresh',mode='pilot',passed=True,reused=True)]))
 assert empirical_flow.summarize(history)['rounds_since_new_execution']==1

def test_requested_assay_reaches_patch_author_instead_of_correctness_only_default():
 context=revisions.patch_context(dict(program='p2',reason='Implement paired CE probe',request={'required_diagnostics':['paired loss before and after A update']}),dict(id='p',source=SOURCE),[],[])
 assert 'paired CE probe' in context['patch_task']
 assert context['implementation_request']['required_diagnostics']
 assert 'Defer new diagnostics' not in context['patch_task']


def test_large_bundle_reports_omitted_code_instead_of_false_completion():
 source='def run(request,output_dir):\n x='+repr('x'*33000)+'\n return {}\ndef predict(request,checkpoint_dir):\n return {}\n'
 view=evidence._program_view(dict(id='p',hypothesis='h',alternative='a',source=source),{'source_symbols':['run']},True)
 assert not view['source_bundle_complete'] and view['omitted_symbols']==['run']
 assert view['source_index'][0]['characters']>32000


def test_artifact_review_receives_actual_catalog_and_parent_request(tmp_path):
 import json
 from research_search.common import write,sha
 from research_search.orchestration.store import Store
 from experiments.cloud_open_research_v1 import engine
 limits=dict(tokens=10000,cpu_seconds=1000,optimizer_steps=100,wall_seconds=1000,proposals=48,active_branches=1)
 s=Store(tmp_path/'data',limits);engine.install(s);s.control('running');evidence.install(s)
 engine.register(s,dict(id='p',hypothesis='h',alternative='a',source=SOURCE))
 folder=tmp_path/'open_attempts/job/artifacts';folder.mkdir(parents=True)
 write(folder/'actual.json',{'loss':.2});write(folder.parent/'ARTIFACTS.json',{'actual.json':sha(folder/'actual.json')})
 s.db.execute('INSERT INTO open_jobs VALUES(?,?,?,?,?,?,?,?)',('job','p','pilot','parent','completed','cpu',json.dumps({'request':{'seed':7}}),'{}'))
 def ask(role,context,number):
  assert context['saved_execution']['job']['parent']=='parent'
  assert context['saved_execution']['artifact_catalog'][0]['name']=='actual.json'
  assert 'seed' in context['saved_execution']['request_untrusted_preview']
  return dict(assessment='observed saved loss',next_test='paired losses',uncertainties='switching unknown')
 evidence.analyze(tmp_path,s,dict(program='p',parent='job',request={'artifact':'actual.json'},reason='retrieve'),2,0,ask,[])
 s.close()


def test_complete_small_assay_patch_is_allowed_but_total_text_remains_bounded():
 import hashlib,pytest
 base=dict(id='p',hypothesis='h',alternative='a',source=SOURCE)
 patch=dict(id='new',hypothesis='h',alternative='a',base_source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),edits=[{'old':'def run(request,output_dir):','new':'def run(request,output_dir):\n # paired-loss assay hook'}],audit='coherent assay',deferred_work=[])
 assert 'paired-loss' in revisions.apply_revision(base,patch)['source']
 patch['edits']=[{'old':'x'*4000,'new':'y'*8000}]*3
 with pytest.raises(ValueError,match='headroom'):revisions.apply_revision(base,patch)


def test_source_bundle_preserves_wrapped_run_alias_before_redefinition():
 source='def run(request,output_dir):\n return {"original":True}\nprior_run=run\ndef run(request,output_dir):\n return prior_run(request,output_dir)\ndef predict(request,checkpoint_dir):\n return {}\n'
 v=evidence._program_view(dict(id='p',hypothesis='h',alternative='a',source=source),{'source_symbols':['run'],'include_helpers':True},True)
 assert 'prior_run' in v['source_sections']
 assert 'original' in v['source_sections']['prior_run']['source']
 assert 'prior_run(request' in v['source_sections']['run']['source']
 assert 'unverified' in v['coverage']


def test_multifile_review_reads_actual_parent_artifacts_and_does_not_reuse_source(tmp_path):
 import json
 from research_search.common import write,sha
 from research_search.orchestration.store import Store
 from experiments.cloud_open_research_v1 import engine
 s=Store(tmp_path/'data',dict(tokens=10000,cpu_seconds=1000,optimizer_steps=100,wall_seconds=1000,proposals=48,active_branches=1));engine.install(s);evidence.install(s);s.control('running')
 engine.register(s,dict(id='p',hypothesis='h',alternative='a',source=SOURCE));seen=[]
 for jid,loss in [('job1',.2),('job2',.7)]:
  folder=tmp_path/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)
  write(folder/'report.json',{'loss':loss});write(folder/'diagnostics.json',{'signed':-loss});write(folder.parent/'ARTIFACTS.json',{n:sha(folder/n) for n in ['report.json','diagnostics.json']})
  s.db.execute('INSERT INTO open_jobs VALUES(?,?,?,?,?,?,?,?)',(jid,'p','pilot',None,'completed','cpu-'+jid,json.dumps({'request':{'seed':7}}),'{}'))
  def ask(role,context,number):
   view=context['saved_artifact_untrusted'];assert view['kind']=='artifact_bundle'
   assert view['complete'];assert view['artifacts']['report.json']['content']['loss']==loss
   assert context['review_purpose']['question']=='Read signed results'
   seen.append(context['saved_execution']['job']['id'])
   return dict(assessment='actual data',next_test='none',uncertainties='causality')
  result=evidence.analyze(tmp_path,s,dict(program='p',parent=jid,request={'files':['report.json','diagnostics.json'],'analysis_task':'Read signed results','artifact_directory':'open_attempts/'+jid+'/artifacts'},reason='retrieve'),2,0,ask,[])
  assert not result['review_reused']
 assert seen==['job1','job2'];s.close()


def test_multifile_review_rejects_escape_and_honestly_indexes_large_data(tmp_path):
 import pytest
 from research_search.common import write,sha
 folder=tmp_path/'artifacts';folder.mkdir();write(tmp_path/'outside.json',{'secret':'not available'})
 write(folder/'report.json',{'large':[{'value':'x'*1800}]*100});write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 with pytest.raises(ValueError):evidence.artifact_bundle(folder,{'files':['../outside.json']})
 view,_=evidence.artifact_bundle(folder,{'files':['report.json']})
 assert not view['complete'];assert 'fetch_json_path' in str(view)
 (folder/'report.json').write_text('{}')
 with pytest.raises(ValueError,match='hash'):evidence.artifact_bundle(folder,{'files':['report.json']})
