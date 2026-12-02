import copy,pytest
from research_search.common import write

def receipt():return dict(mode='exec',failure_stage='setup',error_type='TimeoutExpired',resources_removed=True,role_start_requested=False,execution_wall_seconds=0)
def commands():return [dict(phase='setup',command=['docker','create','--name','example-relay']),dict(phase='cleanup',command=['docker','rm','--force','example-relay'])]

def test_positive_proof_and_missing_or_execution_evidence_rejects(tmp_path):
 from experiments.cloud_development_search_v1.closed_role_setup import verified
 assert verified(tmp_path,receipt(),commands())
 for field,value in [('mode','preflight'),('failure_stage','execution'),('resources_removed',False),('role_start_requested',True),('execution_wall_seconds',.1),('error_type','ValueError')]:
  r=receipt();r[field]=value;assert not verified(tmp_path,r,commands())
 assert not verified(tmp_path,receipt(),None)
 assert not verified(tmp_path,receipt(),commands()+[dict(phase='execution',command=['docker','start','example-agent'])])
 assert not verified(tmp_path,receipt(),[dict(phase='setup',command=['docker','create','--name','example-agent'])])
 write(tmp_path/'stage/output/PROCESS.json',{})
 assert not verified(tmp_path,receipt(),commands())

def test_live_closed_setup_records_zero_without_releasing_unknown_cpu(tmp_path):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS,RecoverableRoleError
 from experiments.cloud_development_search_v1.closed_role_setup import finish_closed
 s=Store(tmp_path/'data',LIMITS);s.control('running');s.reserve_call('call','pilot_agent',100,False);s.reserve_cpu('cpu',120)
 out=tmp_path/'attempt';write(out/'DOCKER_COMMANDS.json',commands())
 with pytest.raises(RecoverableRoleError):finish_closed(tmp_path,s,out,receipt(),'label','call','cpu')
 assert s.db.execute("SELECT total FROM calls WHERE id='call'").fetchone()[0]==0
 assert s.db.execute("SELECT actual FROM cpu WHERE id='cpu'").fetchone()[0] is None
 assert s.get('status')=='running'
 s.close()
