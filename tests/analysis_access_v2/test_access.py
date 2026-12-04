import pytest,json


def dataset(n=600):
 return dict(identity='source',provenance='fixture',tables={'trials':[dict(trial_id=str(i),seed=i%2,wide='x'*100,**{'v'+str(k):float(i) for k in range(25)}) for i in range(n)]})


def test_full_request_is_neither_rejected_nor_byte_truncated():
 from experiments.cloud_open_research_v1.evidence_tables import query
 r=query(dataset(),{'table':'trials','limit':600})
 assert r['returned_rows']==600 and r['rows'][-1]['trial_id']=='599' and r['complete'] and not r['size_limited']
 assert len(json.dumps(r['rows']))>20000
 for limit in [None,'all',10000000000000]:assert query(dataset(),{'limit':limit})['returned_rows']==600
 assert query(dataset(),{})['returned_rows']==600


def test_ordinary_dimensions_are_not_arbitrarily_capped():
 from experiments.cloud_open_research_v1.evidence_tables import query
 d=dataset(130)
 r=query(d,{'columns':['v'+str(i) for i in range(25)],'where':[{'field':'seed','op':'in','value':list(range(150))}]*13})
 assert len(r['rows'][0])==25 and r['returned_rows']==130
 aggs=[{'field':'v0','op':'mean','as_name':'m'+str(i)} for i in range(10)]
 assert query(d,{'group_by':['seed','v1','v2','v3','v4'],'aggregates':aggs})['returned_rows']==130
 for req in [{'table':'../../auth.json'},{'where':[{'field':'seed','op':'eval','value':0}]},{'limit':-1}]:
  with pytest.raises(ValueError):query(d,req)


def test_profile_describes_full_result_and_keeps_negative_values():
 from experiments.cloud_open_research_v1.evidence_tables import query
 d=dataset(600);d['tables']['trials'][599]['v0']=-99
 r=query(d,{'columns':['trial_id','v0']})
 assert r['analysis_summary']['rows_analyzed']==600
 assert r['analysis_summary']['numeric']['v0']['min']==-99


def test_old_readonly_failure_is_repaired_without_overwriting_receipt(tmp_path):
 from pathlib import Path
 import sqlite3,sys
 from research_search.common import write,sha
 from experiments.cloud_open_research_v1 import records
 from experiments.cloud_open_research_v1.contract import digest
 from experiments.cloud_open_research_v1.table_companion import cycle,QUERY_VERSION
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evidence_tables_v1'))
 from test_tables import fixture
 jid,_=fixture(tmp_path,72);write(tmp_path/'definition.json',dict(version='cloud-development-search-v1',new_run=True,output_root=str(tmp_path)))
 (tmp_path/'data').mkdir();db=sqlite3.connect(tmp_path/'data/campaign.sqlite');db.executescript('create table open_jobs(id,program,mode,status); create table calls(status,total,cached); create table cpu(status,actual,reserved);');db.execute('insert into open_jobs values(?,?,?,?)',(jid,'p','full','completed'));db.commit();db.close()
 decision=tmp_path/'open_rounds/1/DECISION.json';write(decision,dict(plans=[dict(action='defer',parent=jid,request_json=json.dumps({'table_query':{'job_id':jid,'table':'trials','limit':600}}))]))
 key=digest(dict(decision_sha256=sha(decision),plan_index=0));base=tmp_path/'research_records/evidence_tables_v1';old=base/'query_results'/(key+'.json');records.seal(old,{'error':'Invalid bounded page'});before=sha(old)
 write(base/'COMPANION.json',dict(jobs={},queries={key:{'path':str(old.relative_to(tmp_path)),'job_id':jid,'at':1}},errors={}))
 ledger=sha(tmp_path/'data/campaign.sqlite');state=cycle(tmp_path);entry=state['queries'][key];new=records.unseal(tmp_path/entry['path'])
 assert entry['engine_version']==QUERY_VERSION and new['result']['returned_rows']==73
 assert new['result']['complete'] and new['supersedes']['path']==str(old.relative_to(tmp_path))
 assert sha(old)==before and sha(tmp_path/'data/campaign.sqlite')==ledger
 assert (tmp_path/new['exports']['csv']).exists()


def test_human_setting_metadata_comes_from_explicit_trace_fields(tmp_path):
 from research_search.common import write,sha
 from experiments.srn_human_matched_v1.protocol import protocol,SEQUENCE
 from experiments.cloud_open_research_v1.evidence_tables import build
 jid='open-test';folder=tmp_path/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)
 p=protocol();write(tmp_path/'HUMAN_PROTOCOL.json',p);write(tmp_path/'definition.json',{'human_protocol_file':'HUMAN_PROTOCOL.json','human_protocol_sha256':sha(tmp_path/'HUMAN_PROTOCOL.json')})
 probabilities=[[.25]*4 for _ in SEQUENCE[1:]]
 write(folder/'human_sequence_trace.json',{'protocol_id':p['id'],'trials':[{'trial_id':'opaque-name','seed':9,'condition':'A_only','setting_index':4,'model_spec':{'learning_rate':.15},'sequences':[{'block':1,'sequence':2,'context':'A','probabilities':probabilities}]}]})
 write(folder.parent/'ARTIFACTS.json',{'human_sequence_trace.json':sha(folder/'human_sequence_trace.json')})
 row=build(tmp_path,jid)['tables']['human_sequences'][0]
 assert row['setting_index']==4 and row['config_learning_rate']==.15 and row['trial_id']=='opaque-name'


def test_published_answer_survives_interrupted_rolling_index(tmp_path):
 # Reuse the live adapter fixture while intentionally losing only its index.
 from pathlib import Path
 import sqlite3,sys
 from research_search.common import write,sha,read
 from experiments.cloud_open_research_v1.table_companion import cycle
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evidence_tables_v1'))
 from test_tables import fixture
 jid,_=fixture(tmp_path,2);write(tmp_path/'definition.json',dict(version='cloud-development-search-v1',new_run=True,output_root=str(tmp_path)))
 (tmp_path/'data').mkdir();db=sqlite3.connect(tmp_path/'data/campaign.sqlite');db.executescript('create table open_jobs(id,program,mode,status);create table calls(status,total,cached);create table cpu(status,actual,reserved);');db.execute('insert into open_jobs values(?,?,?,?)',(jid,'p','full','completed'));db.commit();db.close()
 write(tmp_path/'open_rounds/1/DECISION.json',dict(plans=[dict(action='defer',parent=jid,request_json=json.dumps({'table_query':{'job_id':jid,'limit':'all'}}))]))
 state=cycle(tmp_path);entry=next(iter(state['queries'].values()));path=tmp_path/entry['path'];before=sha(path)
 state['queries']={};write(tmp_path/'research_records/evidence_tables_v1/COMPANION.json',state)
 repaired=cycle(tmp_path)
 assert next(iter(repaired['queries'].values()))['path']==entry['path'] and sha(path)==before


def test_unambiguous_filter_and_projection_shorthand_is_normalized():
 from experiments.cloud_open_research_v1.evidence_tables import query
 d=dataset(10)
 assert query(d,{'where':{'seed':1},'columns':'trial_id'})['returned_rows']==5
 assert query(d,{'where':{'field':'seed','op':'eq','value':0}})['returned_rows']==5
 assert query(d,{'where':None})['returned_rows']==10
 r=query(d,{'group_by':'seed','aggregates':{'field':'v0','op':'mean','as_name':'mean'}})
 assert r['returned_rows']==2


def test_large_preview_search_does_not_serialize_every_prefix(monkeypatch):
 from experiments.cloud_open_research_v1.table_companion import packed
 from experiments.cloud_open_research_v1.evidence_tables import query
 import json
 result=query(dataset(1024),{'columns':['trial_id','v0']});original=json.dumps;calls=[]
 def counted(*a,**k):calls.append(1);return original(*a,**k)
 monkeypatch.setattr(json,'dumps',counted)
 packet=json.loads(packed(result,600))
 assert packet['full_result_rows']==1024 and len(calls)<=16
