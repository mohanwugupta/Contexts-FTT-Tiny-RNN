import json,sqlite3
from pathlib import Path
from research_search.common import write,sha
from test_tables import fixture


def test_live_adapter_answers_deferred_query_without_editing_ledger_or_old_messages(tmp_path):
 from experiments.cloud_open_research_v1.table_companion import cycle
 jid,_=fixture(tmp_path,3)
 write(tmp_path/'definition.json',dict(version='cloud-development-search-v1',new_run=True,output_root=str(tmp_path)))
 (tmp_path/'data').mkdir();db=sqlite3.connect(tmp_path/'data/campaign.sqlite');db.execute('create table open_jobs(id,program,mode,status)');db.execute('insert into open_jobs values(?,?,?,?)',(jid,'p','full','completed'));db.commit();db.close()
 write(tmp_path/'communication/messages/owner-original.json',dict(id='owner-original',at=1,text='Original owner guidance',target='coordinator',request_report=False,kind='guidance',persistent=True))
 write(tmp_path/'open_rounds/1/DECISION.json',dict(plans=[dict(action='defer',request_json=json.dumps({'table_query':{'job_id':jid,'table':'trials','columns':['trial_id','final_A'],'limit':2}}))]))
 before=sha(tmp_path/'data/campaign.sqlite');owner=sha(tmp_path/'communication/messages/owner-original.json')
 state=cycle(tmp_path);assert state['queries_completed']==1 and state['model_calls']==0
 assert sha(tmp_path/'data/campaign.sqlite')==before and sha(tmp_path/'communication/messages/owner-original.json')==owner
 state2=cycle(tmp_path);assert state2['queries_completed']==1
 assert list((tmp_path/'communication/messages').glob('evtbl-*.json'))
 assert len(list((tmp_path/'research_records/evidence_tables_v1/query_results').glob('*.json')))==1
 assert all(len(json.loads(p.read_text())['text'])<=3000 for p in (tmp_path/'communication/messages').glob('evtbl-*.json'))


def test_cached_source_changes_are_not_silently_served(tmp_path):
 import pytest
 from experiments.cloud_open_research_v1.evidence_tables import build,save
 from experiments.cloud_open_research_v1.table_companion import cached
 jid,folder=fixture(tmp_path,2);data=build(tmp_path,jid);p=save(tmp_path,data)
 assert cached(tmp_path,p.relative_to(tmp_path))['identity']==data['identity']
 (folder/'all_reports.json').write_text('[]')
 with pytest.raises(ValueError,match='hash changed'):cached(tmp_path,p.relative_to(tmp_path))
