import pytest
from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy

def test_explicit_85_policy_keeps_cumulative_spend_and_buffer():
 p=ResourcePolicy.catalogue85({'last_percent':78,'spent':130,'reset':123},'Owner explicitly raises ceiling85 and restarts')
 d=p.definition();assert d['owner_weekly_limit']==85 and d['stop_dispatch_percent']==83
 assert d['weekly_max_percentage_points']==137 and d['weekly_cumulative_dispatch_stop']==135
 assert d['quota_provenance']['checkpoint']=={'last_percent':78,'spent':130,'reset':123}
 assert ResourcePolicy.from_definition(d)==p
 bad=dict(d,stop_dispatch_percent=85)
 with pytest.raises(ValueError):ResourcePolicy.from_definition(bad)
 assert ResourcePolicy.catalogue({'last_percent':78,'spent':130,'reset':123},'old80approval').ceiling==80

def test_phase_labels_are_validated_and_distinct():
 from experiments.cloud_open_research_v1.lifecycle import call_label
 assert call_label({},1,'open_capacity')=='round-0001-open_capacity'
 assert call_label({'role_call_prefix':'ceiling85'},1,'open_capacity')=='ceiling85-round-0001-open_capacity'
 with pytest.raises(ValueError):call_label({'role_call_prefix':'../escape'},1,'open_capacity')


def donor(tmp_path):
 import time
 from research_search.common import write
 from research_search.orchestration.store import Store
 from experiments.cloud_open_research_v1 import engine
 root=tmp_path/'old';root.mkdir()
 from research_search.common import sha
 binary=tmp_path/'static-codex';binary.write_bytes(b'fixture-public-CLI-binary')
 runtime=tmp_path/'runtime.json';write(runtime,{'source_hashes':{'codex':sha(binary)}})
 limits=dict(tokens=1000000,cpu_seconds=10000,wall_seconds=1800,optimizer_steps=0,proposals=10)
 write(root/'definition.json',dict(ResourcePolicy.catalogue({'last_percent':77,'spent':129,'reset':123},'original80approval').definition(),limits=limits,runtime=str(runtime)))
 store=Store(root/'data',limits);engine.install(store)
 store.reserve_cpu('inherited_unknown_preflight_CPU',320)
 for role in ['open_initialization','open_learning']:
  label='round-0001-'+role;store.reserve_call(label,'pilot_agent',32000,False);store.reconcile_call(label,{'input_tokens':1,'output_tokens':1,'cached_input_tokens':0})
  reply={'id':role};write(root/'open_rounds/1'/(role+'.json'),{'context_sha256':'exact-original','reply':reply});write(root/'replies'/(label+'.json'),{'call_id':label,'reply':reply})
  cli=root/'calls'/(label+'-exec')/'stage/source/codex';cli.parent.mkdir(parents=True);cli.write_bytes(binary.read_bytes())
  write(root/'calls'/(label+'-exec')/'RECEIPT.json',dict(passed=True,resources_removed=True,effective_configuration_verified=True,isolation={'passed':True}))
 store.set('weekly_allowance',dict(last_percent=78,spent=130,reset=123));store.control('stopped');store.close()
 write(root/'state.json',dict(status='completed',phase='budget_boundary',round=1))
 write(root/'START.json',dict(started_at=100,deadline=1900,completion_grace_ends=2800))
 write(root/'FINISHED.json',dict(status='completed',at=200))
 return root


def test_scientific_successor_preserves_donor_and_cached_replies(tmp_path):
 import sqlite3
 from research_search.common import sha,read
 from experiments.cloud_open_research_v1.owner_successor import clone_history,rows
 old=donor(tmp_path);old_hash=sha(old/'data/campaign.sqlite');new=tmp_path/'new'
 proof=clone_history(old,new)
 assert sha(old/'data/campaign.sqlite')==old_hash
 assert not (new/'START.json').exists() and not (new/'FINISHED.json').exists()
 assert read(new/'research_records/owner_ceiling85/original/START.json')==read(old/'START.json')
 assert proof['cached_roles']==['open_initialization','open_learning']
 for role in proof['cached_roles']:assert (old/'open_rounds/1'/(role+'.json')).read_bytes()==(new/'open_rounds/1'/(role+'.json')).read_bytes()
 with sqlite3.connect(new/'data/campaign.sqlite') as db:assert rows(db)==proof['retained_rows']
 with pytest.raises(ValueError,match='Fresh successor'):clone_history(old,new)


def test_unknown_usage_or_cleanup_prevents_successor(tmp_path):
 import sqlite3
 from research_search.common import write
 from experiments.cloud_open_research_v1.owner_successor import clone_history
 old=donor(tmp_path)
 with sqlite3.connect(old/'data/campaign.sqlite') as db:db.execute("update calls set status='unknown' where id='round-0001-open_learning'")
 with pytest.raises(ValueError,match='Unresolved'):clone_history(old,tmp_path/'new')
 with sqlite3.connect(old/'data/campaign.sqlite') as db:db.execute("update calls set status='reconciled' where id='round-0001-open_learning'")
 write(old/'calls/round-0001-open_learning-exec/RECEIPT.json',{'passed':True,'resources_removed':False})
 with pytest.raises(ValueError,match='cleanup'):clone_history(old,tmp_path/'new')


def test_cli_snapshots_are_copied_and_verified_without_private_state(tmp_path):
 from experiments.cloud_open_research_v1.owner_successor import clone_history
 from research_search.common import read,sha
 old=donor(tmp_path);private=old/'calls/round-0001-open_learning-exec/stage/private/auth.json';private.parent.mkdir();private.write_text('synthetic secret fixture never copied')
 new=tmp_path/'new';clone_history(old,new)
 for role in ['open_initialization','open_learning']:
  rel='calls/round-0001-'+role+'-exec/stage/source/codex'
  assert (new/rel).is_file() and sha(new/rel)==sha(old/rel)
 assert not (new/private.relative_to(old)).exists()
 assert read(new/'research_records/owner_ceiling85/CLI_SNAPSHOTS.json')['value']['credentials_read_or_copied'] is False


def test_explicit_snapshot_failure_restart_is_narrow_and_preserves_calls(tmp_path):
 from research_search.common import write,sha,read
 from experiments.cloud_open_research_v1.owner_successor import clone_history
 old=donor(tmp_path);(old/'FINISHED.json').unlink()
 write(old/'state.json',dict(status='blocked',phase='open_failure',round=1))
 write(old/'BLOCKED.json',dict(error='Runtime snapshot integrity failure: Missing CLI snapshot for completed execution'))
 before=sha(old/'data/campaign.sqlite')
 with pytest.raises(ValueError,match='quota-stopped'):clone_history(old,tmp_path/'rejected')
 proof=clone_history(old,tmp_path/'authorized',allow_snapshot_failure=True)
 assert proof['original_finish'] is None and proof['original_blocked']
 assert sha(old/'data/campaign.sqlite')==before
 assert not (tmp_path/'authorized/FINISHED.json').exists()
 write(old/'BLOCKED.json',dict(error='Some other error'))
 with pytest.raises(ValueError,match='quota-stopped'):clone_history(old,tmp_path/'wrong-error',allow_snapshot_failure=True)


def test_nested_successor_restores_only_hash_linked_ancestor_binary(tmp_path):
 from research_search.common import write,sha
 from experiments.cloud_open_research_v1.owner_successor import clone_history
 old=donor(tmp_path);middle=tmp_path/'middle';clone_history(old,middle)
 write(middle/'definition.json',__import__('json').loads((old/'definition.json').read_text()))
 write(middle/'state.json',dict(status='blocked',phase='open_failure',round=1))
 write(middle/'START.json',dict(started_at=300,deadline=2100,completion_grace_ends=3000))
 write(middle/'BLOCKED.json',dict(error='Runtime snapshot integrity failure: Missing CLI snapshot for completed execution'))
 for cli in (middle/'calls').glob('*/stage/source/codex'):cli.unlink()
 new=tmp_path/'new';proof=clone_history(middle,new,allow_snapshot_failure=True)
 assert len(proof['cached_roles'])==2
 assert (new/'research_records/owner_ceiling85/original/prior_owner_records/original/LINEAGE.json').exists()
 assert sha(new/'calls/round-0001-open_learning-exec/stage/source/codex')==sha(old/'calls/round-0001-open_learning-exec/stage/source/codex')
