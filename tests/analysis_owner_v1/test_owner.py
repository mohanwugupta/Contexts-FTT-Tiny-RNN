import pytest
from experiments.cloud_open_research_v1.analysis_owner import assign,run_question,read_question

def test_question_persists_until_explicit_conclusion(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import analysis_owner as o
 q=assign(tmp_path,dict(program='p',parent='job',request={'question':'Does preference persist?'},reason='choose next test'),{'source':'fixture','sha256':'abc'})
 replies=[dict(status='working',assessment='Need matched data',next_test='read',uncertainties='unknown',verdict='unresolved',claims=[],missing_evidence=['matched data'],commands=[dict(kind='query',payload_json='{"table_query":{"job_id":"job","table":"human_learning"}}')]),dict(status='concluded',assessment='Preference persists in this example',next_test='PI chooses follow-up',uncertainties='seed generality',verdict='supported',claims=[dict(claim='positive gain',evidence_ids=['q0'])],missing_evidence=['independent seeds'],commands=[])]
 monkeypatch.setattr(o,'execute_command',lambda *a,**k:dict(id='q0',data={'rows':[[.1,-.2]]},source_identity='fixture'))
 calls=[]
 def ask(role,context,number):calls.append((role,context));return replies.pop(0)
 value=run_question(tmp_path,q['id'],1,ask)
 assert value['verdict']=='supported' and len(calls)==2
 assert calls[1][1]['analysis_owner']['evidence'][0]['id']=='q0'
 assert read_question(tmp_path,q['id'])['status']=='concluded'
 run_question(tmp_path,q['id'],2,lambda *a:pytest.fail('No repeated concluded review'))

def test_pending_ownership_resumes_without_new_assignment(tmp_path):
 q=assign(tmp_path,dict(program='p',parent=None,request={'question':'Missing controls?'},reason='interpret'),{})
 reply=dict(status='working',assessment='Await controls',next_test='await',uncertainties='missing',verdict='unresolved',claims=[],missing_evidence=['control job'],commands=[])
 run_question(tmp_path,q['id'],1,lambda *a:reply)
 value=read_question(tmp_path,q['id']);assert value['status']=='working' and value['turn']==1
 value=run_question(tmp_path,q['id'],2,lambda *a:dict(reply,status='concluded',assessment='Unresolved: no control job',verdict='unresolved'))
 assert value['turn']==2 and value['verdict']=='unresolved'

def saved_job(root):
 import sqlite3
 from research_search.common import write,sha
 folder=root/'open_attempts/job/artifacts';folder.mkdir(parents=True)
 write(folder/'report.json',dict(trial_id='t',config={'seed':0},initial_losses={'A':1,'B':1},final_losses={'A':.4,'B':.7},segments=[]))
 write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 (root/'data').mkdir()
 c=sqlite3.connect(root/'data/campaign.sqlite');c.execute('create table open_jobs(id text,status text,program text)');c.execute("insert into open_jobs values('job','completed','p')");c.commit();c.close()

def test_direct_query_paging_and_plot_do_not_write_ledger(tmp_path):
 from experiments.cloud_open_research_v1.analysis_owner import execute_command
 from research_search.common import sha
 saved_job(tmp_path)
 state=assign(tmp_path,dict(program='p',parent='job',request={'question':'How much learning?'},reason='interpret'),{})
 before=sha(tmp_path/'data/campaign.sqlite')
 cmd=dict(kind='query',payload_json='{"table_query":{"job_id":"job","table":"trials","columns":["seed","final_A","final_B"],"limit":null}}')
 item=execute_command(tmp_path,state,cmd,0)
 assert item['data']['rows']==[[0,.4,.7]]
 state['evidence']=[item]
 page=execute_command(tmp_path,state,dict(kind='page',payload_json='{"query_id":"q0","offset":0}'),0)
 assert page['data']['rows']==[[0,.4,.7]]
 plot=execute_command(tmp_path,state,dict(kind='plot',payload_json='{"query_id":"q0","x":"seed","y":"final_A"}'),0)
 assert (tmp_path/plot['figure']).is_file()
 assert sha(tmp_path/'data/campaign.sqlite')==before
 with pytest.raises(ValueError):execute_command(tmp_path,state,dict(kind='artifact',payload_json='{"job_id":"../private","artifact":"auth.json"}'),0)

def test_unknown_citation_does_not_create_supported_conclusion(tmp_path):
 q=assign(tmp_path,dict(program='p',parent=None,request={'question':'Unknown?'},reason='interpret'),{})
 reply=dict(status='concluded',verdict='supported',assessment='claim',next_test='none',uncertainties='',claims=[dict(claim='fabricated',evidence_ids=['not-delivered'])],missing_evidence=[],commands=[])
 v=run_question(tmp_path,q['id'],1,lambda *a:reply)
 assert v['status']=='working'

def test_changed_evidence_gets_versioned_reanalysis(tmp_path):
 plan=dict(program='p',parent=None,request={'question':'Question'},reason='interpret')
 q=assign(tmp_path,plan,{},evidence_identity='old')
 run_question(tmp_path,q['id'],1,lambda *a:dict(status='concluded',verdict='unresolved',assessment='missing',next_test='data',uncertainties='unknown',claims=[],missing_evidence=['data'],commands=[]))
 new=assign(tmp_path,plan,{},evidence_identity='new')
 assert new['id']!=q['id'] and read_question(tmp_path,q['id'])['status']=='concluded'

def test_owned_reviewer_is_wired_into_existing_analyze_path(tmp_path):
 import json
 from experiments.cloud_open_research_v1 import evidence,engine
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1.fixture import SOURCE
 from research_search.common import write
 s=Store(tmp_path/'data',LIMITS);engine.install(s);evidence.install(s);s.control('running');engine.register(s,dict(id='p',hypothesis='h',alternative='a',source=SOURCE));write(tmp_path/'definition.json',{'analysis_owner_version':'analysis-owner-v1'})
 plan=dict(program='p',parent=None,request={'question':'What is missing?'},reason='interpret')
 replies=[dict(status='working',verdict='unresolved',assessment='await controls',next_test='controls',uncertainties='unknown',claims=[],missing_evidence=['control data'],commands=[]),dict(status='concluded',verdict='unresolved',assessment='Control evidence unavailable',next_test='PI decides',uncertainties='unknown',claims=[],missing_evidence=['control data'],commands=[])]
 seen=[]
 def ask(role,context,number):seen.append(role);return replies.pop(0)
 first=evidence.analyze(tmp_path,s,plan,1,0,ask,[])
 assert first['review']['analysis_status']=='working'
 second=evidence.analyze(tmp_path,s,plan,2,0,ask,[])
 assert second['review']['analysis_status']=='concluded'
 third=evidence.analyze(tmp_path,s,plan,3,0,lambda *a:pytest.fail('Already concluded'),[])
 assert third['review_reused'] and all(x.startswith('open_review_owner_') for x in seen)
 s.close()


def test_paging_preserves_aggregation_columns():
 from experiments.cloud_open_research_v1.analysis_owner import _page
 result=dict(rows=[{'mean_loss':.25,'seed':0}],query={'columns':['loss','seed']},table='aggregate',total_rows=1,offset=0,complete=True,source_identity='fixture')
 page=_page(result)
 assert page['columns']==['seed','mean_loss'] and page['rows']==[[0,.25]]
