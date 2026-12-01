import time,json,pytest
from research_search.common import write,read
from research_search.orchestration.budget import BudgetError
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore
from experiments.cloud_open_research_v1.engine import install
from experiments.cloud_open_research_v1.recovery import authorize_output_recovery,validate_acknowledged_holds

def held(tmp):
 s=PercentageUsageStore(tmp/'data',c.LIMITS);install(s);s.control('running');s.reserve_call('failed','pilot_agent',32000,False);s.reconcile_call('failed',None)
 root=tmp/'calls/round-01-open_revision_0-exec';write(root/'RECEIPT.json',dict(resources_removed=True,isolation={'passed':True},effective_configuration_verified=True))
 write(root/'stage/output/PROCESS.json',dict(CPU_seconds=1));write(root/'stage/output/ISOLATION.json',dict(passed=True));write(tmp/'calls/round-01-open_revision_0-request.json',{})
 p=root/'stage/output/events.jsonl';p.write_text(json.dumps({'type':'turn.failed','error':{'message':'Incomplete response returned, reason: max_output_tokens'}})+'\n')
 return s,dict(usage_budget_mode='weekly_percentage',owner_weekly_limit=50,stop_dispatch_percent=48)

def test_explicit_recovery_preserves_unknown_row_reservation_and_clock(tmp_path):
 s,d=held(tmp_path);before=dict(s.db.execute('select * from calls').fetchone());started=s.get('started')
 d['recovery_hold_acknowledgement_sha256']=authorize_output_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='Fix and restart')
 assert dict(s.db.execute('select * from calls').fetchone())==before and s.get('started')==started
 assert s.get('status')=='running' and s.totals()['reserved_tokens']==32000
 validate_acknowledged_holds(tmp_path,d,s)
 s.reserve_call('later','pilot_agent',32000,False);s.reconcile_call('later',None)
 with pytest.raises(BudgetError):validate_acknowledged_holds(tmp_path,d,s)
 s.close()

def test_recovery_requires_closed_isolated_evidence(tmp_path):
 s,d=held(tmp_path);write(tmp_path/'calls/round-01-open_revision_0-exec/RECEIPT.json',dict(resources_removed=False,isolation={'passed':True},effective_configuration_verified=True))
 with pytest.raises(ValueError):authorize_output_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='Fix and restart')
 assert s.get('status')=='manual_checkpoint'
 s.close()

def test_recovery_cannot_reset_an_expired_window(tmp_path):
 s,d=held(tmp_path);s.set('started',time.time()-s.limits['wall_seconds']-1)
 with pytest.raises(BudgetError,match='deadline'):authorize_output_recovery(tmp_path,d,s,call_id='failed',label='round-01-open_revision_0',user_instruction='Fix and restart')
 assert not (tmp_path/'OUTPUT_RECOVERY_ACK.json').exists() and s.get('status')=='manual_checkpoint'
 s.close()
