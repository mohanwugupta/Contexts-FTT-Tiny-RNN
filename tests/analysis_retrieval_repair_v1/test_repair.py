import json
from pathlib import Path
from experiments.cloud_open_research_v1 import analysis_owner as o
from research_search.common import write,sha
from tests.analysis_owner_v1.test_owner import saved_job

def test_large_artifact_pages_reconstruct_every_row_without_ledger_write(tmp_path):
 saved_job(tmp_path)
 folder=tmp_path/'open_attempts/job/artifacts';rows=[dict(i=i,text='x'*900) for i in range(120)]
 write(folder/'report.json',{'trials':rows});write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 s=o.assign(tmp_path,dict(program='p',parent='job',request={'question':'read all'},reason='audit'),{})
 before=sha(tmp_path/'data/campaign.sqlite');command=dict(kind='artifact',payload_json=json.dumps(dict(job_id='job',artifact='report.json',json_path=['trials'],offset=0,limit=120)))
 seen=[]
 while command:
  e=o.execute_command(tmp_path,s,command,0);s['evidence'].append(e);seen+=e['data']['content'];command=e['data'].get('next_command')
 assert seen==rows and sha(tmp_path/'data/campaign.sqlite')==before
 assert e['retained_source'] and (tmp_path/e['retained_source']).exists()

def test_evidence_ids_never_collide_across_variable_batches(tmp_path):
 saved_job(tmp_path);s=o.assign(tmp_path,dict(program='p',parent='job',request={'question':'read'},reason='audit'),{})
 command=dict(kind='artifact',payload_json='{"job_id":"job","artifact":"report.json"}')
 for count in [3,2,4,1]:
  for i in range(count):s['evidence'].append(o.execute_command(tmp_path,s,command,i))
 assert len({e['id'] for e in s['evidence']})==len(s['evidence'])

def test_duplicate_read_yields_to_pi_without_turn_cap(tmp_path,monkeypatch):
 s=o.assign(tmp_path,dict(program='p',parent=None,request={'question':'read'},reason='audit'),{})
 reply=dict(status='working',verdict='unresolved',assessment='Need more',next_test='read',uncertainties='missing',claims=[],missing_evidence=['comparison'],commands=[dict(kind='artifact',payload_json='{}')])
 count=[]
 def ask(*args):
  count.append(1)
  if len(count)>2:raise AssertionError('Repeated evidence must yield to PI')
  return reply
 monkeypatch.setattr(o,'execute_command',lambda root,state,*args:dict(id='q'+str(len(state['evidence'])),data={'content':[1]},source_identity='same',request_identity='same',content_identity='same'))
 v=o.run_question(tmp_path,s['id'],1,ask)
 assert len(count)==2 and v['status']=='working' and v['handoff']['reason']=='no_new_evidence'
 assert not o.pending(tmp_path)
 assert o.view(tmp_path)['questions'][0]['handoff']['reason']=='no_new_evidence'

def test_large_single_object_keeps_values_instead_of_replacing_with_index(tmp_path):
 saved_job(tmp_path);folder=tmp_path/'open_attempts/job/artifacts';value={'details':list(range(20000)),'negative':-.4}
 write(folder/'report.json',{'trial':value});write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 s=o.assign(tmp_path,dict(program='p',parent='job',request={'question':'read'},reason='audit'),{})
 e=o.execute_command(tmp_path,s,dict(kind='artifact',payload_json='{"job_id":"job","artifact":"report.json","json_path":["trial"]}'),0)
 from experiments.cloud_open_research_v1.records import unseal
 assert unseal(tmp_path/e['retained_source'])['value']==value
 assert e['data']['representation']=='lossless-json-fragments-v1' and not e['data']['complete'] and e['data']['next_command']

def test_maintenance_handoff_preserves_original_clock_budget_and_accounting(tmp_path):
 import sqlite3,time
 from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
 from experiments.srn_scaffolding_ab_v1.analysis_repair import prepare
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 from research_search.common import read
 pair=tmp_path/'pair';pair.mkdir();(pair/'analysis-repair-v1').mkdir()
 write(pair/'analysis-repair-v1/OWNER_AUTHORIZATION.json',{'user_instruction':'Apply retrieval repair to current run'})
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 root=pair/'catalogue';resources=dict(allowance=dict(spent=89,last_percent=37,reset=2000000000),actual_CPU_seconds=100,holds=[dict(id='old',reserved=200,actual=None,status='reserved')])
 d=prepare_arm(root,'catalogue',resources,18,tmp_path/'backup','unused',runtime_path=runtime,owner_instruction='24 hours each75total',window_seconds=86400,closed_output_continuation=True)
 now=time.time();start=dict(started_at=now-10,deadline=now-10+86400,completion_grace_ends=now-10+87300,pid=999999999)
 write(root/'START.json',start);write(root/'HEARTBEAT.json',dict(pid=999999999,at=now));write(root/'state.json',dict(status='completed',phase='open_stopped',round=4));write(root/'FINISHED.json',dict(status='completed'));write(root/'DURABLE_BACKUP.json',{});write(root/'open_rounds/4/DECISION.json',dict(stop=True,plans=[]))
 s=open_usage_store(root/'data',d)
 try:
  s.set('started',start['started_at']);s.set('open_next_round',4);s.control('stopped')
  before={t:[dict(r) for r in s.db.execute('select * from '+t)] for t in ['calls','cpu','open_jobs']}
 finally:s.close()
 protected={name:sha(root/name) for name in ['START.json','TASK.json','TRAINING.json','EVALUATION.json','HUMAN_PROTOCOL.json']}
 auth=prepare(root);new=read(root/'definition.json')
 assert auth['deadline']==start['deadline'] and auth['next_round']==5
 assert new['limits']==d['limits'] and new['weekly_cumulative_dispatch_stop']==d['weekly_cumulative_dispatch_stop']
 assert all(sha(root/n)==h for n,h in protected.items())
 s=open_usage_store(root/'data',new)
 try:assert before=={t:[dict(r) for r in s.db.execute('select * from '+t)] for t in before}
 finally:s.close()


def test_semantic_progress_ignores_preview_and_cursor_wrapping():
 a=dict(source_identity='saved',data=dict(content=[1,2],page=dict(offset=0,json_path=['trials']),next_command={'limit':100}))
 b=dict(source_identity='saved',data=dict(content=[1,2],page=dict(offset=0,json_path=['trials']),next_command={'limit':120}))
 assert o.content_identity(a)==o.content_identity(b)
