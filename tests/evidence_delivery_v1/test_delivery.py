import json,sqlite3
from pathlib import Path
from research_search.common import write,sha
from experiments.cloud_open_research_v1 import records
from experiments.cloud_open_research_v1.contract import digest
from experiments.cloud_open_research_v1.structured_delivery import pack_result,deliver

def result(n=45):
 rows=[dict(trial_id='configuration_000_seed_123_alternating_A_'+str(i),block=i%10+1,signed=-.0123456789012345 if i%2 else .1,absolute=.0123456789012345) for i in range(n)]
 return dict(identity=digest(rows),table='human_boundaries',rows=rows,total_rows=n,offset=0,complete=True,source_identity='verified-source',query={'columns':list(rows[0])},analysis_summary={})

def setup(root,r):
 write(root/'definition.json',dict(version='cloud-development-search-v1',new_run=True,output_root=str(root)))
 (root/'data').mkdir();db=sqlite3.connect(root/'data/campaign.sqlite');db.execute('create table calls(id,status)');db.commit();db.close()
 p=root/'research_records/evidence_tables_v1/query_results/q.json';records.seal(p,dict(query_id='q',result=r,job_id='open-saved',at=1))
 return {'q':dict(path=str(p.relative_to(root)),at=1)}

def acknowledge(root,message,*,address=True,reconciled=True,prompt_contains=True):
 from experiments.cloud_development_search_v1.messaging import _atomic
 label='round-0001-open_pi'
 write(root/'communication/packets'/(label+'.json'),dict(messages=[message]))
 prompt='OWNER MESSAGES '+json.dumps([message] if prompt_contains else [])+'\nCONTEXT {}'
 import hashlib
 write(root/'requests'/(label+'.json'),dict(label=label,prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
 write(root/'replies'/(label+'.json'),dict(reply={'addressed_message_ids':[message['id']] if address else []},usage={'input_tokens':1,'output_tokens':1}))
 with sqlite3.connect(root/'data/campaign.sqlite') as db:db.execute('insert or replace into calls values(?,?)',(label,'reconciled' if reconciled else 'unknown'))

def test_full_requested_numbers_replace_zero_row_preview():
 from experiments.cloud_open_research_v1.table_companion import packed
 r=result();assert json.loads(packed(r,220))['returned_rows']==0
 p=pack_result(r,target_bytes=32000)
 assert len(p['rows'])==45 and p['requested_slice_complete']
 assert p['rows'][1][2]==-.0123456789012345

def test_nested_and_oversize_records_are_not_silently_omitted():
 r=result(1);r['rows'][0]['nested']={'probabilities':[[.1,.2,.3,.4]],'long':'x'*5000}
 p=pack_result(r,target_bytes=100)
 assert len(p['rows'])==1 and p['soft_target_exceeded']
 assert p['rows'][0][p['columns'].index('nested')]==r['rows'][0]['nested']

def test_inclusion_without_ack_never_advances_page(tmp_path):
 q=setup(tmp_path,result(100));batch=deliver(tmp_path,q,target_bytes=1500);m=batch['messages']['answer0'];m=dict(m,id='evtbl-test')
 acknowledge(tmp_path,m,address=False)
 second=deliver(tmp_path,q,target_bytes=1500)
 assert second['messages']['answer0']['structured_evidence']['slice_row_offset']==0
 assert batch['messages']['answer0']['delivery_page_id']==second['messages']['answer0']['delivery_page_id']

def test_actual_ack_advances_automatically_without_new_query_or_ledger_write(tmp_path):
 q=setup(tmp_path,result(100));one=deliver(tmp_path,q,target_bytes=1500);m=dict(one['messages']['answer0'],id='evtbl-test')
 count=len(m['structured_evidence']['rows']);acknowledge(tmp_path,m)
 before=sha(tmp_path/'data/campaign.sqlite')
 two=deliver(tmp_path,q,target_bytes=1500)
 assert two['messages']['answer0']['structured_evidence']['slice_row_offset']==count
 assert sha(tmp_path/'data/campaign.sqlite')==before
 assert two['scientific_resolution']=='unassessed'

def test_declared_ack_without_actual_prompt_payload_does_not_advance(tmp_path):
 q=setup(tmp_path,result(100));one=deliver(tmp_path,q,target_bytes=1500);m=dict(one['messages']['answer0'],id='evtbl-test')
 acknowledge(tmp_path,m,prompt_contains=False)
 assert deliver(tmp_path,q,target_bytes=1500)['messages']['answer0']['structured_evidence']['slice_row_offset']==0

def test_complete_requested_page_is_not_confused_with_complete_dataset():
 r=result(45);r.update(total_rows=900,offset=100,complete=False)
 p=pack_result(r)
 assert p['requested_slice_complete'] and not p['dataset_complete']
 assert p['dataset_next_offset']==145

def test_existing_frozen_message_path_preserves_full_structured_results(tmp_path):
 from experiments.cloud_open_research_v1.table_companion import publish
 from experiments.cloud_development_search_v1.messaging import freeze_guidance
 r=result(100);q=setup(tmp_path,r);batch=deliver(tmp_path,q,target_bytes=64000)
 publish(tmp_path,batch['messages'])
 selected=freeze_guidance(tmp_path,'round-0001-open_pi','open_pi')
 assert len(selected)==1 and len(selected[0]['text'])<3000
 data=selected[0]['structured_evidence']
 assert len(data['rows'])==100 and len(json.dumps(data))>6000
 from experiments.srn_scaffolding_ab_v1.launch import task_configuration
 from experiments.srn_behavior_discovery_v2 import baseline24 as baseline
 with task_configuration({'research_scaffolding':{'version':'srn-scaffolding-ab-v1','arm':'framing'}}):
  prompt=baseline.make_prompt('open_pi',{},selected)
 messages=json.JSONDecoder().raw_decode(prompt.split('OWNER MESSAGES ',1)[1].lstrip())[0]
 assert messages[0]['structured_evidence']==data

def test_unknown_usage_never_counts_as_an_acknowledgement(tmp_path):
 q=setup(tmp_path,result(100));one=deliver(tmp_path,q,target_bytes=1500);m=dict(one['messages']['answer0'],id='evtbl-test')
 acknowledge(tmp_path,m,reconciled=False)
 assert deliver(tmp_path,q,target_bytes=1500)['messages']['answer0']['structured_evidence']['slice_row_offset']==0

def test_complete_slice_stays_delivered_across_service_restart(tmp_path):
 q=setup(tmp_path,result(2));one=deliver(tmp_path,q);m=dict(one['messages']['answer0'],id='evtbl-test')
 acknowledge(tmp_path,m)
 before=sha(tmp_path/'data/campaign.sqlite')
 assert deliver(tmp_path,q)['messages']=={}
 assert deliver(tmp_path,q)['messages']=={}
 assert sha(tmp_path/'data/campaign.sqlite')==before

def test_duplicate_pending_queries_share_one_delivery_stream(tmp_path):
 q=setup(tmp_path,result(100))
 answer=records.unseal(tmp_path/q['q']['path'])
 records.seal(tmp_path/'research_records/evidence_tables_v1/query_results/q2.json',dict(answer,query_id='q2'))
 q['q2']=dict(path='research_records/evidence_tables_v1/query_results/q2.json',at=2)
 batch=deliver(tmp_path,q,target_bytes=1500)
 assert len(batch['messages'])==1 and batch['pending_streams']==1
