import json
from experiments.cloud_open_research_v1 import owned_artifacts as a
from experiments.cloud_open_research_v1 import analysis_owner as o
from tests.analysis_owner_v1.test_owner import saved_job
from research_search.common import write,sha

def test_nested_object_has_lossless_pages_and_explicit_cursor(tmp_path):
 saved_job(tmp_path);folder=tmp_path/'open_attempts/job/artifacts';value={'trials':[{'i':i,'values':list(range(2000))} for i in range(120)]}
 write(folder/'report.json',value);write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 state=o.assign(tmp_path,dict(program='p',parent='job',request={'question':'all'},reason='audit'),{})
 e=o.execute_command(tmp_path,state,dict(kind='artifact',payload_json='{"job_id":"job","artifact":"report.json"}'),0)
 assert len(json.dumps(e['data']))<100000 and e['data']['complete'] is False and e['data']['next_command']
 assert e['retained_source']

def test_assembled_prompt_adapts_without_losing_retained_input(tmp_path):
 from experiments.cloud_open_research_v1.prompt_transport import assemble,load_page,HARD_CHARACTERS
 from experiments.cloud_open_research_v1.tasks import Task
 task=Task('fixture','patterns','interface','guidance',())
 context={'analysis_owner':{'evidence':[{'data':{'a':list(range(250000))}}]},'small':{'sign':-.5}}
 prompt=assemble(tmp_path,'new-call',task,'open_review_owner_fixture',context,[])
 assert len(prompt)<=HARD_CHARACTERS and 'retained' in prompt and '"sign":-0.5' in prompt
 records=list((tmp_path/'research_records/prompt_transport_v1').glob('*.json'));assert records

def test_nested_fragment_pages_recover_all_array_values(tmp_path):
 from experiments.cloud_open_research_v1.prompt_transport import load_page
 saved_job(tmp_path);folder=tmp_path/'open_attempts/job/artifacts';rows=[{'i':i,'v':list(range(2000))} for i in range(120)]
 write(folder/'report.json',{'trials':rows});write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
 state=o.assign(tmp_path,dict(program='p',parent='job',request={'question':'all'},reason='audit'),{})
 e=o.execute_command(tmp_path,state,dict(kind='artifact',payload_json='{"job_id":"job","artifact":"report.json"}'),0);page=e['data'];seen=[]
 while True:
  for fragment in page['content']:
   assert fragment['json_path']==['trials']
   assert fragment['array_offset']==len(seen)
   seen.extend(fragment['value'])
  if not page['next_command']:break
  page=load_page(tmp_path,json.loads(page['next_command']['payload_json']))
 assert seen==rows

def test_input_rejection_ack_retains_unknown_and_checks_exact_evidence(tmp_path):
 import pytest
 from experiments.cloud_open_research_v1.input_rejection import inspect,validate
 from experiments.cloud_open_research_v1.prompt_transport import HARD_CHARACTERS
 from experiments.cloud_open_research_v1.contract import digest
 label='failed';folder=tmp_path/'calls/failed-exec';output=folder/'stage/output';output.mkdir(parents=True)
 receipt=dict(resources_removed=True,effective_configuration_verified=True,isolation={'passed':True},CPU_seconds=1,relay_CPU_seconds=.2,failure_stage='execution',returncode=3,timed_out=False)
 write(folder/'RECEIPT.json',receipt)
 for n in ['PROCESS.json','ISOLATION.json']:write(output/n,{})
 write(tmp_path/'requests/failed.json',{'prompt':'x'*(HARD_CHARACTERS+1)})
 (output/'events.jsonl').write_text('{"type":"thread.started","thread_id":"fixture"}\n')
 (output/'stderr.log').write_text('Error: turn/start failed (code -32602) '+json.dumps(dict(input_error_code='input_too_large',max_chars=HARD_CHARACTERS,actual_chars=HARD_CHARACTERS+1)))
 row=dict(id=label,status='unknown',total=None,reserved=32000)
 ack=dict(user_authorized=True,user_instruction='fix and restart',call_row_sha256=digest(row),failure=inspect(tmp_path,label))
 p=tmp_path/'ack.json';write(p,ack)
 d={'input_rejection_acknowledgements':{label:dict(file='ack.json',sha256=sha(p))}}
 assert validate(tmp_path,d,row)['failure']['actual_model_usage'] is None and row['total'] is None
 with pytest.raises(ValueError):validate(tmp_path,d,dict(row,total=0))
 (output/'stderr.log').write_text('different failure')
 with pytest.raises(ValueError):validate(tmp_path,d,row)
