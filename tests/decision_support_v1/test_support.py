import json,sqlite3
import pytest
from pathlib import Path
from research_search.common import write,sha


def test_diagnostics_keep_signed_missing_and_kind_separation():
 from experiments.cloud_open_research_v1.decision_support import diagnose
 base=dict(job_id='j',trial_id='t',seed=2,step=0,incoming_context='A',kind='matched',signed_effect=-.2)
 data=dict(identity='source',job_id='j',sources={'a':'hash'},warnings=[],tables=dict(trials=[dict(trial_id='t',seed=2,status='completed',initial_A=1.,final_A=.5,initial_B=None,final_B=.4)],blocks=[],phases=[],controls=[],interventions=[],switches=[base,dict(base),dict(base,kind='context_contrast',signed_effect=2.)]))
 result=diagnose(data)
 assert result['losses'][0]['gain_A']==.5 and result['losses'][0]['gain_B'] is None
 assert len(result['switching'])==2
 matched=next(x for x in result['switching'] if x['kind']=='matched')
 assert matched['signed']['mean']==-.2 and matched['raw_rows']==2 and matched['unique_rows']==1
 assert result['independent_seed_ids']==[2]


def test_question_board_links_full_result_without_claiming_resolution(tmp_path):
 from experiments.cloud_open_research_v1.decision_support import questions
 plan=dict(action='defer',program='p',parent='j',reason='Compare histories',research_log={'rationale':'Choose reset policy'},request_json=json.dumps({'table_query':{'job_id':'j','table':'switches'},'decision_question':{'uncertainty':'Does history matter?','if_supported':'test history control','if_contradicted':'test another account'}}))
 write(tmp_path/'open_rounds/1/DECISION.json',{'plans':[plan]})
 board=questions(tmp_path,{})
 assert len(board)==1 and board[0]['scientific_resolution']=='unassessed'
 assert board[0]['decision']['if_supported']=='test history control'
 assert board[0]['source']['sha256']==sha(tmp_path/'open_rounds/1/DECISION.json')
 assert board[0]['missing_advisory_fields']


def test_private_heldout_freeze_is_immutable_and_overlap_rejected(tmp_path):
 from experiments.cloud_open_research_v1.heldout import freeze,load
 root=tmp_path/'run';root.mkdir();vault=tmp_path/'vault'
 write(root/'TRAINING.json',[{'input':{'x':0},'label':0}]);write(root/'EVALUATION.json',[])
 folder=root/'open_attempts/open-one/artifacts';folder.mkdir(parents=True);(folder/'checkpoint.bin').write_bytes(b'model')
 write(folder.parent/'ARTIFACTS.json',{'checkpoint.bin':sha(folder/'checkpoint.bin')})
 program={'id':'p','source':'def predict(request,checkpoint_dir): return {}'}
 cases=[{'input':{'x':1},'label':1}]
 commitment=freeze(root,vault,'test',program,'open-one',cases,{'scope':'endpoint_loss','sequence_seed':99})
 assert load(root,vault,'test')['cases']==cases
 assert 'label' not in json.dumps(commitment) and 'cases' not in commitment
 with pytest.raises(ValueError):freeze(root,vault,'test',program,'open-one',[{'input':{'x':2},'label':2}],{})
 with pytest.raises(ValueError,match='overlap'):freeze(root,vault,'overlap',program,'open-one',[{'input':{'x':0},'label':0}],{})
 (folder/'checkpoint.bin').write_bytes(b'changed')
 with pytest.raises(ValueError,match='changed'):load(root,vault,'test')


def test_four_query_answers_fit_existing_inbox_and_ledger_unchanged(tmp_path):
 from experiments.cloud_open_research_v1.table_companion import cycle
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evidence_tables_v1'))
 from test_tables import fixture
 jid,_=fixture(tmp_path,3);write(tmp_path/'definition.json',dict(version='cloud-development-search-v1',new_run=True,output_root=str(tmp_path)))
 (tmp_path/'data').mkdir();db=sqlite3.connect(tmp_path/'data/campaign.sqlite')
 db.executescript('create table open_jobs(id,program,mode,status); create table calls(status,total,cached); create table cpu(status,actual,reserved);')
 db.execute('insert into open_jobs values(?,?,?,?)',(jid,'p','full','completed'));db.commit();db.close()
 plans=[dict(action='defer',parent=jid,reason='Question '+str(i),request_json=json.dumps({'table_query':dict(job_id=jid,table='trials',columns=['trial_id','final_A'],offset=i,limit=1)})) for i in range(4)]
 write(tmp_path/'open_rounds/1/DECISION.json',dict(plans=plans));before=sha(tmp_path/'data/campaign.sqlite')
 state=cycle(tmp_path);assert state['decision_support']['source'] and state['queries_completed']==4
 messages=[json.loads(p.read_text()) for p in (tmp_path/'communication/messages').glob('*.json')]
 assert len([m for m in messages if m['id'].startswith('evtbl-answer')])==4
 assert sum(len(m['text']) for m in messages)<=5000
 assert sha(tmp_path/'data/campaign.sqlite')==before
 from experiments.cloud_development_search_v1.messaging import freeze_guidance
 packet=freeze_guidance(tmp_path,'fixture-pi','open_pi');assert len(packet)==len(messages)


def test_heldout_uses_restricted_engine_once_and_withholds_feedback(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import heldout as h
 root=tmp_path/'run';root.mkdir();vault=tmp_path/'private';write(root/'TRAINING.json',[]);write(root/'EVALUATION.json',[])
 parent=root/'open_attempts/open-parent/artifacts';parent.mkdir(parents=True);(parent/'model').write_text('frozen');write(parent.parent/'ARTIFACTS.json',{'model':sha(parent/'model')})
 program={'id':'p','source':'frozen code'};h.freeze(root,vault,'test',program,'open-parent',[{'input':{'prefix':[1]},'label':1}],{'scope':'endpoint'})
 (root/'data').mkdir();db=sqlite3.connect(root/'data/campaign.sqlite');db.executescript('create table open_programs(id,value);create table calls(status);create table open_jobs(status);');db.execute('insert into open_programs values(?,?)',('p',json.dumps(program)));db.commit();db.row_factory=sqlite3.Row
 class Store:pass
 store=Store();store.db=db;deadline=__import__('time').time()+100;write(root/'START.json',{'deadline':deadline});write(root/'state.json',{'status':'running'})
 calls=[]
 def execute(r,d,s,plan,t,mode):
  calls.append(plan);assert mode=='evaluate' and t==deadline and 'label' not in json.dumps(plan['request'])
  folder=root/'open_attempts/open-eval/artifacts';folder.mkdir(parents=True);write(folder/'RETURN.json',{'probabilities':[[.1,.7,.1,.1]]});write(folder.parent/'ARTIFACTS.json',{'RETURN.json':sha(folder/'RETURN.json')});return {'passed':True,'job_id':'open-eval'}
 monkeypatch.setattr(h.engine,'run_job',execute)
 assert h.evaluate(root,vault,'test',{},store,deadline)['feedback_withheld']
 with pytest.raises(FileExistsError):h.evaluate(root,vault,'test',{},store,deadline)
 assert len(calls)==1
 with pytest.raises(ValueError,match='completion'):h.release(root,vault,'test')
 write(root/'state.json',{'status':'completed'});write(root/'FINISHED.json',{'status':'completed'})
 report=h.release(root,vault,'test');assert report['scores']['ce']>0 and report['full_behavioral_target_verified'] is False
 db.close()


def test_packet_width_failure_is_explicit_and_diagnostic_query_keeps_signs():
 from experiments.cloud_open_research_v1.table_companion import packed
 from experiments.cloud_open_research_v1.decision_support import diagnostic_query
 result=dict(table='trials',rows=[{'wide_'+str(i)+'x'*50:i for i in range(20)}],total_rows=1,offset=0,complete=True,source_identity='a'*64)
 packet=json.loads(packed(result,300));assert packet['returned_rows']==0 and 'notice' in packet and 'packet_error' not in packet
 row=dict(trial_id='t',seed=1,kind='history',incoming_context='A',step=2,signed_effect=-.25)
 data=dict(job_id='j',identity='a'*64,sources={},warnings=[],provenance='fixture',tables=dict(trials=[],phases=[],blocks=[],controls=[],interventions=[],switches=[row]))
 answer=diagnostic_query(data,dict(section='switching',columns=['trial_id','signed_mean']))
 assert answer['rows'][0]['signed_mean']==-.25
 with pytest.raises(ValueError):diagnostic_query(data,dict(section='../../auth.json'))


def test_heldout_rejects_symlink_vault_and_changed_protocol(tmp_path):
 from experiments.cloud_open_research_v1.heldout import vault_path
 (tmp_path/'private').mkdir();(tmp_path/'link').symlink_to(tmp_path/'private')
 with pytest.raises(ValueError,match='vault'):vault_path(tmp_path/'run',tmp_path/'link','x')
