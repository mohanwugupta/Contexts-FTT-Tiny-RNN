import math,json,subprocess,sys
from pathlib import Path
import pytest
from research_search.common import write,sha
from experiments.srn_human_matched_v1.protocol import protocol,SEQUENCE

def fixture(root,jid='job',offset=0):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1 import engine
 root.mkdir(exist_ok=True);store=Store(root/'data',LIMITS);engine.install(store);store.control('stopped')
 write(root/'definition.json',dict(version='cloud-development-search-v1',new_run=True,output_root=str(root),human_protocol_file='HUMAN_PROTOCOL.json'))
 p=protocol();write(root/'HUMAN_PROTOCOL.json',p)
 def probs(loss):
  a=math.exp(-loss)
  return [[a if i==target else (1-a)/3 for i in range(4)] for target in SEQUENCE[1:]]
 trials=[]
 for condition,schedule in p['conditions'].items():
  rows=[dict(block=b,sequence=s,context=schedule[b-1],probabilities=probs(2-.005*(10*(b-1)+s)+offset)) for b in range(1,11) for s in range(1,11)]
  trials.append(dict(trial_id=condition,seed=1,config_id='c',condition=condition,initial_parameter_sha256='shared-weights',reset_policy='per-sequence',sequences=rows,block_probes=[]))
 folder=root/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True);write(folder/'human_sequence_trace.json',dict(protocol_id=p['id'],trials=trials));(folder/'STDOUT.log').write_text('fixture log\n')
 write(folder.parent/'ARTIFACTS.json',{p.name:sha(p) for p in folder.iterdir()})
 store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',(jid,'p','pilot',None,'completed','cpu',json.dumps({}),json.dumps(dict(job_id=jid,passed=True))))
 store.db.commit();store.close();return root

def test_verified_metrics_and_comparison_are_read_only(tmp_path):
 from experiments.lab_tools_v1.api import verify,compare
 a=fixture(tmp_path/'a');b=fixture(tmp_path/'b',offset=.2);before=sha(a/'data/campaign.sqlite')
 v=verify(a,'job');assert v['behavior']['trials']==5 and v['validity']['schedule_complete']==5
 assert v['interpretation']['full_behavioral_target_verified'] is False
 assert v['behavior']['trial_summaries'][0]['mean_absolute_boundary']==pytest.approx(.01)
 c=compare(a,'job',b,'job',keys=['seed','condition','initial_parameter_sha256','reset_policy','config_id'])
 assert len(c['matched'])==5 and not c['unmatched_left'] and not c['ambiguous']
 assert sha(a/'data/campaign.sqlite')==before

def test_stopped_run_never_dispatches(tmp_path):
 from experiments.lab_tools_v1.api import run
 root=fixture(tmp_path/'a')
 with pytest.raises(ValueError,match='authorization|stopped|running'):run(root,dict(action='pilot',program='p',parent=None,request={},cpu_seconds=2,wall_seconds=10,reason='fixture',outcomes='test'))

def test_cli_results_logs_and_report(tmp_path):
 from experiments.lab_tools_v1.api import results,logs,report
 root=fixture(tmp_path/'a');before=sha(root/'data/campaign.sqlite')
 result=results(root,'job',tmp_path/'export');assert Path(result['exports']['observations']['path']).exists()
 assert logs(root,'job')['streams']['STDOUT.log']['content']=='fixture log\n'
 out=report(root,['job'],tmp_path/'report');assert Path(out['markdown']).exists() and Path(out['figures'][0]).exists()
 assert sha(root/'data/campaign.sqlite')==before
 p=subprocess.run([sys.executable,'scripts/lab','status','--run',str(root)],capture_output=True,text=True)
 assert p.returncode==0 and json.loads(p.stdout)['schema']=='lab-command-v1'

def test_duplicate_pair_keys_remain_explicit(tmp_path):
 from experiments.lab_tools_v1.api import compare
 a=fixture(tmp_path/'a');b=fixture(tmp_path/'b')
 c=compare(a,'job',b,'job',keys=['seed'])
 assert not c['matched'] and c['ambiguous']


def test_offline_rehearsal_cli_needs_no_model_or_credentials(tmp_path):
 p=subprocess.run([sys.executable,'scripts/lab','rehearse','--out',str(tmp_path/'rehearsal')],capture_output=True,text=True)
 assert p.returncode==0,p.stdout+p.stderr
 value=json.loads(p.stdout)['result'];assert value['passed'] and value['model_calls']==0 and not value['neural_training']
 record=json.loads(Path(value['record']).read_text());assert record['stable_completed_job_reused'] and record['matched_trials']==5


def test_dry_plan_validates_program_before_dispatch(tmp_path):
 from experiments.lab_tools_v1.api import plan
 root=fixture(tmp_path/'a')
 spec=dict(action='pilot',program=dict(id='p',hypothesis='test',alternative='other',source='x=1'),parent=None,request={},cpu_seconds=2,wall_seconds=10,reason='fixture',outcomes='test')
 with pytest.raises(ValueError,match='interfaces required'):plan(root,spec)
