from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
from experiments.cloud_open_research_v1.tasks import Task
from research_search.common import write,read

def test_full_day_window_and_prompt(tmp_path):
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 resources=dict(allowance=dict(spent=88,last_percent=36,reset=2000000000),actual_CPU_seconds=100,holds=[dict(id='old',reserved=200,actual=None,status='reserved')])
 d=prepare_arm(tmp_path/'run','catalogue',resources,18.5,tmp_path/'backup','unused',runtime_path=runtime,owner_instruction='24 hours each;75% total',window_seconds=86400)
 assert d['limits']['wall_seconds']==86400
 assert d['limits']['cpu_seconds']==72300
 assert d['finish_active_grace_seconds']==900
 assert d['analysis_owner_version']=='analysis-owner-v1'
 assert d['owner_weekly_limit']==75 and d['stop_dispatch_percent']==73
 assert read(tmp_path/'run/AUTHORIZATION.json')['window_seconds']==86400
 task=Task.load(tmp_path/'run',d['task_manifest'])
 assert '24-hour' in task.guidance and 'two-hour' not in task.guidance
