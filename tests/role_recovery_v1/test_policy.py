import json
from pathlib import Path
import pytest
from experiments.cloud_open_research_v1.role_recovery import eligible_output_failure

def fixture(tmp_path):
 p=tmp_path/'calls'/'call-exec';(p/'stage/output').mkdir(parents=True)
 receipt=dict(mode='exec',failure_stage='execution',resources_removed=True,effective_configuration_verified=True,isolation={'passed':True},timed_out=False,cancelled=False,CPU_seconds=1,relay_CPU_seconds=.1)
 (p/'RECEIPT.json').write_text(json.dumps(receipt))
 (p/'stage/output/events.jsonl').write_text(json.dumps({'type':'turn.failed','error':{'message':'Incomplete response returned, reason: max_output_tokens'}})+'\n')
 return p,receipt

def test_closed_output_failure(tmp_path):
 fixture(tmp_path);assert eligible_output_failure(tmp_path,'call')
@pytest.mark.parametrize('change',[{'resources_removed':False},{'timed_out':True},{'isolation':{'passed':False}},{'CPU_seconds':None}])
def test_unsafe_failure_rejected(tmp_path,change):
 p,r=fixture(tmp_path);r.update(change);(p/'RECEIPT.json').write_text(json.dumps(r));assert not eligible_output_failure(tmp_path,'call')
def test_other_provider_error_not_auto_acknowledged(tmp_path):
 p,r=fixture(tmp_path);(p/'stage/output/events.jsonl').write_text(json.dumps({'type':'turn.failed','error':{'message':'network unavailable'}}));assert not eligible_output_failure(tmp_path,'call')
from experiments.cloud_open_research_v1.role_recovery import validate
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore

def store_fixture(tmp_path):
 fixture(tmp_path)
 s=PercentageUsageStore(tmp_path/'data',dict(tokens=100000,cpu_seconds=1000,optimizer_steps=100,wall_seconds=7200,proposals=10,active_branches=1))
 s.set('status','running');s.reserve_cpu('inherited_unknown_preflight_CPU',200)
 s.db.execute('create table open_jobs(status text)')
 s.reserve_call('call','pilot_agent',32000,False);s.reconcile_call('call',None)
 d=dict(owner_weekly_limit=75,stop_dispatch_percent=73,usage_budget_mode='weekly_percentage',closed_output_continuation=dict(user_authorized=True,user_instruction='fix and resume'))
 return s,d

def test_hold_retained_not_reconciled(tmp_path):
 s,d=store_fixture(tmp_path)
 before=dict(s.db.execute('select * from calls').fetchone())
 validate(tmp_path,d,s)
 assert dict(s.db.execute('select * from calls').fetchone())==before
 assert before['total'] is None and before['reserved']==32000
 s.close()

def test_new_unknown_cpu_blocks(tmp_path):
 s,d=store_fixture(tmp_path);s.db.execute("insert into cpu values('new',120,null,'reserved')")
 with pytest.raises(ValueError,match='CPU'):validate(tmp_path,d,s)
 s.close()

def test_changed_failure_evidence_blocks(tmp_path):
 s,d=store_fixture(tmp_path);validate(tmp_path,d,s)
 p=tmp_path/'calls/call-exec/RECEIPT.json';x=json.loads(p.read_text());x['extra']='changed';p.write_text(json.dumps(x))
 with pytest.raises(ValueError,match='evidence changed'):validate(tmp_path,d,s)
 s.close()

def test_other_unknown_call_blocks(tmp_path):
 s,d=store_fixture(tmp_path);s.db.execute("insert into calls values('different','pilot_agent',32000,'unknown',null,null,'null')")
 with pytest.raises(ValueError,match='unknown call'):validate(tmp_path,d,s)
 s.close()

def test_preparation_preserves_saved_clock_and_accounting(tmp_path):
 import sqlite3,time
 from experiments.srn_scaffolding_ab_v1.continue_framing import prepare
 from experiments.srn_scaffolding_ab_v1.launch import budget_policy
 s,d=store_fixture(tmp_path)
 limits=s.limits;started=time.time()-10000
 s.set('started',started);s.set('open_next_round',14)
 d.update(budget_policy({'spent':79,'last_percent':27,'reset':1796888287},24));d.update(limits=limits,quota_provenance={'checkpoint':{'spent':79,'last_percent':27,'reset':1796888287}})
 s.close()
 # prepare expects the production campaign DB location; fixture already uses it.
 files={'definition.json':d,'START.json':{'started_at':started,'deadline':started+7200},'BLOCKED.json':{'at':started+3200},'state.json':{'status':'blocked'},'HEARTBEAT.json':{},'DURABLE_BACKUP.json':{}}
 for k,v in files.items():(tmp_path/k).write_text(json.dumps(v))
 old_start=(tmp_path/'START.json').read_bytes()
 auth=prepare(tmp_path)
 assert auth['remaining_admission_seconds']==4000
 assert (tmp_path/'START.json').read_bytes()==old_start
 with sqlite3.connect(tmp_path/'data/campaign.sqlite') as c:
  assert c.execute('select status,reserved,total from calls').fetchone()==('unknown',32000,None)
  assert json.loads(c.execute("select value from meta where key='started'").fetchone()[0])==started
 assert json.loads((tmp_path/'definition.json').read_text())['revision_protocol']=='anchored-patch-v1'
