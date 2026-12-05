from research_search.common import write,read
from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
from experiments.cloud_open_research_v1.manifest import validate

def test_repeat_records_owner_and_recovery_before_manifest(tmp_path):
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 resources=dict(allowance=dict(spent=82,last_percent=30,reset=2000000000),actual_CPU_seconds=1,holds=[dict(id='inherited_unknown_preflight_CPU',reserved=200,actual=None,status='reserved')])
 d=prepare_arm(tmp_path/'run','framing',resources,21,tmp_path/'backup','unused',runtime_path=runtime,owner_instruction='repeat pilot',closed_output_continuation=True)
 assert read(tmp_path/'run/AUTHORIZATION.json')['user_instruction']=='repeat pilot'
 assert d['closed_output_continuation']['user_authorized']
 assert d['finish_active_grace_seconds']==900
 assert validate(tmp_path/'run',d)['task']['version']=='explicit-task-v1'
