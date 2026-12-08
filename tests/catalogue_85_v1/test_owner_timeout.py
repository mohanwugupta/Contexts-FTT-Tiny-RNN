import pytest
from experiments.cloud_open_research_v1.owner_timeout_restart import validate_rows

def test_exact_owner_exception_preserves_unknown_and_rejects_new_or_changed_holds():
 from experiments.cloud_open_research_v1.contract import digest
 row=dict(id='restart85-round-0001-open_critic',status='unknown',total=None,reserved=32000)
 cpu=[dict(id='inherited_unknown_preflight_CPU',reserved=320,actual=None,status='reserved')]
 ack=dict(user_authorized=True,failed_call_id=row['id'],row_sha256=digest(row),CPU_holds_sha256=digest(cpu),ceiling=85,dispatch_stop=83)
 assert validate_rows(ack,[row],cpu)=={row['id']}
 with pytest.raises(ValueError):validate_rows(ack,[dict(row,total=1)],cpu)
 with pytest.raises(ValueError):validate_rows(ack,[row,dict(row,id='new')],cpu)
 with pytest.raises(ValueError):validate_rows(ack,[row],cpu+[dict(id='new',reserved=1)])
 with pytest.raises(ValueError):validate_rows(dict(ack,user_authorized=False),[row],cpu)


def test_explicit_timeout_clone_keeps_failed_row_unknown_and_old_ledger_immutable(tmp_path):
 import json,sqlite3,time
 from research_search.common import read,write,sha
 from research_search.orchestration.store import Store
 from experiments.cloud_open_research_v1.contract import digest
 from experiments.cloud_open_research_v1.owner_successor import clone_history,rows
 from experiments.cloud_open_research_v1.owner_timeout_restart import FAILED
 from test_policy import donor
 old=donor(tmp_path);(old/'FINISHED.json').unlink()
 store=Store(old/'data',read(old/'definition.json')['limits']);store.set('status','running');store.reserve_call(FAILED,'pilot_agent',32000,False);store.reconcile_call(FAILED,None);store.close()
 write(old/'state.json',dict(status='blocked',phase='open_failure',round=1));write(old/'BLOCKED.json',dict(error='Unknown role usage/CPU retained, including at deadline; no further dispatch'))
 receipt=old/'calls'/(FAILED+'-exec')/'RECEIPT.json';write(receipt,dict(timed_out=True,resources_removed=True,effective_configuration_verified=True,isolation={'passed':True},CPU_seconds=1,relay_CPU_seconds=1))
 cli=receipt.parent/'stage/source/codex';cli.parent.mkdir(parents=True);cli.write_bytes((old/'calls/round-0001-open_learning-exec/stage/source/codex').read_bytes())
 with sqlite3.connect((old/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row
  row=dict(db.execute('select * from calls where id=?',(FAILED,)).fetchone());cpu=[dict(r) for r in db.execute("select * from cpu where status!='reconciled' order by id")]
 before=sha(old/'data/campaign.sqlite');ack=dict(user_authorized=True,owner_instruction='yes',failed_call_id=FAILED,row_sha256=digest(row),CPU_holds_sha256=digest(cpu),ceiling=85,dispatch_stop=83,previous_ledger_sha256=before,evidence_sha256={str(receipt.relative_to(old)):sha(receipt)})
 new=tmp_path/'new';proof=clone_history(old,new,timeout_exception=ack)
 assert sha(old/'data/campaign.sqlite')==before and proof['original_blocked']
 with sqlite3.connect(new/'data/campaign.sqlite') as db:
  assert next(r for r in rows(db)['calls'] if r['id']==FAILED)==row


def test_manifest_rejects_stale_runtime_pin_before_any_launch(tmp_path):
 from research_search.common import sha
 from experiments.cloud_open_research_v1.manifest import validate
 runtime=tmp_path/'runtime.json';runtime.write_text('old-runtime')
 old=sha(runtime);runtime.write_text('new-runtime')
 with pytest.raises(ValueError,match='runtime definition changed'):
  validate(tmp_path,dict(runtime=str(runtime),runtime_sha256=old))


def test_two_explicit_historical_timeouts_reject_any_additional_or_changed_hold():
 from experiments.cloud_open_research_v1.contract import digest
 a=dict(id='restart85-round-0001-open_critic',status='unknown',total=None,reserved=32000)
 b=dict(a,id='relayfix85-round-0002-open_critic');cpu=[dict(id='inherited_unknown_preflight_CPU',reserved=320,actual=None,status='reserved')]
 ack=dict(version='owner-two-timeout-holds-v1',user_authorized=True,failed_calls={x['id']:digest(x) for x in [a,b]},CPU_holds_sha256=digest(cpu),ceiling=85,dispatch_stop=83)
 assert validate_rows(ack,[a,b],cpu)=={a['id'],b['id']}
 with pytest.raises(ValueError):validate_rows(ack,[a,b,dict(a,id='new')],cpu)
 with pytest.raises(ValueError):validate_rows(ack,[a,dict(b,reserved=1)],cpu)


def test_three_known_historical_holds_do_not_authorize_a_fourth():
 from experiments.cloud_open_research_v1.contract import digest
 ids=['restart85-round-0001-open_critic','relayfix85-round-0002-open_critic','workerperm85-round-0002-open_critic']
 rows=[dict(id=i,status='unknown',total=None,reserved=32000) for i in ids];cpu=[]
 ack=dict(version='owner-three-timeout-holds-v1',user_authorized=True,failed_calls={r['id']:digest(r) for r in rows},CPU_holds_sha256=digest(cpu),ceiling=85,dispatch_stop=83)
 assert validate_rows(ack,rows,cpu)==set(ids)
 with pytest.raises(ValueError):validate_rows(ack,rows+[dict(rows[0],id='fourth')],cpu)
