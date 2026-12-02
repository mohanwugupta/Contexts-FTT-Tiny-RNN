import copy,json,pytest
from research_search.common import read
from experiments.cloud_open_research_v1 import revisions
from experiments.cloud_open_research_v1.fixture import SOURCE

def base():return dict(id='base',hypothesis='h',alternative='a',source=SOURCE)
def patch(b):return dict(id='new',hypothesis='h',alternative='a',base_source_sha256=__import__('hashlib').sha256(b['source'].encode()).hexdigest(),edits=[],audit='unchanged',deferred_work=[])

def test_patch_repairs_once_against_exact_base_and_retains_negative_attempt(tmp_path):
 b=base();bad=patch(b);bad['base_source_sha256']='0'*64;seen=[]
 def ask(role,context,number):
  seen.append((role,context));return bad if len(seen)==1 else patch(b)
 p,reply= revisions.develop(tmp_path,8,0,b,{'prior_program':b},ask)
 assert p==b and len(seen)==2 and seen[1][0]=='open_patch_0_repair_1'
 assert seen[1][1]['failed_patch']==bad and 'hash differs' in seen[1][1]['validation_failure']['error']
 assert read(tmp_path/'open_rounds/8/REVISION_VALIDATION_0_0.json')['passed'] is False
 assert read(tmp_path/'open_rounds/8/REVISION_VALIDATION_0_1.json')['passed'] is True

def test_repair_is_bounded_and_transport_failure_never_retried(tmp_path):
 b=base();bad=patch(b);bad['base_source_sha256']='0'*64;seen=[]
 def ask(*a):seen.append(a);return bad
 with pytest.raises(ValueError):revisions.develop(tmp_path,1,0,b,{},ask)
 assert len(seen)==2
 def offline(*a):raise RuntimeError('quota unavailable')
 with pytest.raises(RuntimeError,match='quota'):revisions.develop(tmp_path,2,0,b,{},offline)
 assert not (tmp_path/'open_rounds/2/REVISION_VALIDATION_0_0.json').exists()

def test_static_interface_check_never_executes_generated_top_level_code():
 good=base();good['source']='raise RuntimeError("must never execute")\n'+good['source']
 revisions.static_interface(good)
 good['source']='def run(): pass\ndef predict(request, checkpoint_dir): pass\n'
 with pytest.raises(ValueError,match='two positional'):revisions.static_interface(good)

def test_evidence_brief_retains_links_partial_coverage_and_uncertainty():
 from experiments.cloud_open_research_v1.productivity import brief
 history=[dict(round=2,results=[dict(action='analyze',evidence_id='review-id',evidence_sha256='hash',evidence_complete=False,review={'assessment':'zero mean; raw pairs missing','uncertainties':'partial','next_test':'retrieve missing pair'})])]
 b=brief(history)
 assert b['findings'][0]['evidence_complete'] is False
 assert b['findings'][0]['evidence_id']=='review-id' and 'raw pairs missing' in b['findings'][0]['assessment']
 assert b['findings'][0]['source']=='open_rounds/2/RESULT.json'
 assert b['scientific_success'] is None

def test_metrics_separate_reuse_failures_training_evaluation_and_diagnostics(tmp_path):
 from tests.cloud_open_research_v1.test_open_efficiency import saved
 from experiments.cloud_open_research_v1.productivity import metrics
 s,_=saved(tmp_path)
 def add(id,mode,result,status='completed',request=None):
  s.db.execute('INSERT INTO open_jobs VALUES(?,?,?,?,?,?,?,?)',(id,'p',mode,None,status,id,json.dumps(request or {}),json.dumps(result)))
 add('train','pilot',{'optimizer_updates':240});add('diag','pilot',{'optimizer_updates':0});add('eval','evaluate',{});add('failed','pilot',{},'failed')
 s.db.execute("INSERT INTO calls VALUES('call','pilot_agent',10,'reconciled',100,0,'{}')")
 h=[dict(round=1,plans=[{'action':'analyze'}],results=[{'action':'analyze','review_reused':True}])]
 m=metrics(s,h)
 assert m['completed_by_kind']=={'training':1,'diagnostic':1,'evaluation':1,'unknown':0}
 assert m['failed_jobs']==1 and m['reused_reviews']==1 and m['agent_tokens_per_completed_non_evaluation_job']==50
 assert m['scientifically_informative_jobs'] is None
 s.close()

def test_manager_repairs_inside_same_round_and_preserves_roles_and_worker_limit(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from research_search.common import write
 from experiments.cloud_open_research_v1 import manager
 out,_=prepared(tmp_path);d=read(out/'definition.json');d.update(evidence_throughput_version='evidence-throughput-v1',revision_protocol='anchored-patch-v1');write(out/'definition.json',d)
 seen=[]
 def call(role,ctx,n):
  seen.append((role,n))
  if role in manager.PROPOSERS:return dict(base(),id=role)
  if role=='open_critic':
   assert 'evidence_brief' in ctx and 'research_efficiency' in ctx
   return dict(assessment='test',next_test='develop',uncertainties='unknown')
  if role=='open_pi':return dict(plans=[dict(action='develop',program='p',parent=None,cpu_seconds=5,wall_seconds=10,request_json=json.dumps({'source_program':'open_capacity'}),reason='new assay',outcomes='testable')] if n==1 else [],stop=n==2,reason='done',addressed_message_ids=[])
  p=patch(ctx['prior_program'])
  if role=='open_patch_0':p['base_source_sha256']='0'*64
  return p
 manager.run(out,None,call=call)
 assert ('open_patch_0_repair_1',1) in seen
 assert read(out/'open_rounds/1/RESULT.json')['results'][0]['action']=='develop'
 assert read(out/'open_rounds/1/EFFICIENCY.json')['static_validation_failures']==1
 assert read(out/'RESEARCH_EFFICIENCY.json')['repair_attempts']==1

def test_first_success_latency_excludes_failed_execution(tmp_path):
 from tests.cloud_open_research_v1.test_open_efficiency import saved
 from experiments.cloud_open_research_v1.productivity import metrics
 s,_=saved(tmp_path);s.set('started',100)
 for at,passed in [(105,False),(112,True)]:s.db.execute('INSERT INTO events(at,kind,data) VALUES(?,?,?)',(at,'open_job_finished',json.dumps({'passed':passed})))
 assert metrics(s,[])['seconds_to_first_completed_execution']==12
 s.close()
