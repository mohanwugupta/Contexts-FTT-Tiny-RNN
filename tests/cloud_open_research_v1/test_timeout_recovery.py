import pytest
from research_search.common import write
from experiments.cloud_open_research_v1 import recovery
from tests.cloud_open_research_v1.test_open_recovery import held
from research_search.orchestration.budget import BudgetError

def ready(tmp):
 s,d=held(tmp)
 # Simulate exact historical CPU holds without reopening the manual checkpoint.
 s.db.execute("INSERT INTO cpu VALUES('held_cpu',120,NULL,'reserved')")
 folder=tmp/'calls/round-01-open_revision_0-exec'
 write(folder/'RECEIPT.json',dict(mode='exec',resources_removed=True,timed_out=True,role_start_requested=True,failure_stage='execution',execution_wall_seconds=600))
 write(folder/'DOCKER_COMMANDS.json',[{'phase':'cleanup','command':['docker','rm']}])
 return s,d

def test_timeout_ack_retains_every_unknown_usage_and_cpu_row(tmp_path):
 s,d=ready(tmp_path);before=[dict(x) for x in s.db.execute('SELECT * FROM calls')];cpu=[dict(x) for x in s.db.execute('SELECT * FROM cpu')]
 d['timeout_hold_acknowledgement_sha256']=recovery.authorize_timeout_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='please restart it')
 recovery.validate_acknowledged_holds(tmp_path,d,s)
 assert [dict(x) for x in s.db.execute('SELECT * FROM calls')]==before and [dict(x) for x in s.db.execute('SELECT * FROM cpu')]==cpu
 assert s.get('status')=='running' and s.totals()['reserved_tokens']==32000
 s.reserve_call('new','pilot_agent',32000,False);s.reconcile_call('new',None)
 with pytest.raises(BudgetError):recovery.validate_acknowledged_holds(tmp_path,d,s)
 s.close()

def test_timeout_ack_rejects_unclosed_or_expired_attempt(tmp_path):
 s,d=ready(tmp_path);p=tmp_path/'calls/round-01-open_revision_0-exec/RECEIPT.json'
 write(p,dict(mode='exec',resources_removed=False,timed_out=True,role_start_requested=True,failure_stage='execution'))
 with pytest.raises(ValueError):recovery.authorize_timeout_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='restart')
 assert s.get('status')=='manual_checkpoint';s.close()

def test_timeout_ack_preserves_original_expired_deadline(tmp_path):
 import time
 s,d=ready(tmp_path);s.set('started',time.time()-s.limits['wall_seconds']-1)
 with pytest.raises(BudgetError,match='deadline'):recovery.authorize_timeout_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='restart')
 assert not (tmp_path/'TIMEOUT_RECOVERY_ACK.json').exists();s.close()

def test_cpu_hold_or_evidence_changes_cannot_use_old_ack(tmp_path):
 s,d=ready(tmp_path);d['timeout_hold_acknowledgement_sha256']=recovery.authorize_timeout_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='restart')
 s.db.execute("UPDATE cpu SET reserved=121 WHERE id='held_cpu'")
 with pytest.raises(BudgetError):recovery.validate_acknowledged_holds(tmp_path,d,s)
 s.close()
