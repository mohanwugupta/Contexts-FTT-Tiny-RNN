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
