import json,time
from pathlib import Path
from research_search.common import read,write,sha
from experiments.srn_behavior_discovery_v2.protocol import safe_prompt


def test_baseline_uses_fresh_blind_source_and_inherits_percentage_accounting(tmp_path):
 from experiments.srn_behavior_discovery_v2.baseline24 import prepare,make_prompt
 checkpoint=tmp_path/'previous.json';write(checkpoint,dict(status='completed',weekly_allowance=dict(last_percent=7,spent=59,reset=1796888287)))
 runtime=tmp_path/'RUNTIME.json';write(runtime,dict(image='sha256:'+'a'*64))
 root=tmp_path/'new';before=sha(checkpoint);prepare(root,checkpoint_path=checkpoint,runtime_path=runtime,backup_repository=tmp_path/'backup')
 definition=read(root/'definition.json')
 from experiments.cloud_development_search_v1.messaging import _root
 assert _root(root)==root
 assert definition['limits']['wall_seconds']==86400 and definition['max_rounds']==1000
 assert definition['stop_dispatch_percent']==48 and definition['owner_weekly_limit']==50
 assert definition['weekly_cumulative_dispatch_stop']==100
 assert sha(checkpoint)==before and definition['quota_provenance']['checkpoint']['spent']==59
 assert definition['aggregate_token_cap'] is None and definition['finish_active_grace_seconds']==900
 assert not list((root/'source').rglob('model.py'))
 assert all('worker_isolation_preflight_v1' in p for p in definition['source_hashes'])
 prompt=make_prompt('open_initialization',dict(A_B_training=[]),[])
 assert safe_prompt(prompt) and 'sweep' in prompt.lower()
 for text in ['linear activations','Mixed=[','six-unit','weight_scale sets','context_scale sets','521289']:
  assert text not in prompt
 assert "request_json" in prompt and "files" in prompt
 with __import__('sqlite3').connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  assert json.loads(db.execute("select value from meta where key='weekly_allowance'").fetchone()[0])['spent']==59
  assert db.execute('select sum(reserved) from cpu').fetchone()[0]==80
  assert db.execute('select count(*) from calls').fetchone()[0]==0


def test_known_metered_response_error_is_recoverable_but_unknown_is_not():
 from experiments.srn_behavior_discovery_v2.baseline24 import can_continue
 assert can_continue('reconciled',dict(resources_removed=True,effective_configuration_verified=True,isolation={'passed':True}),False)
 assert not can_continue('unknown',dict(resources_removed=True,effective_configuration_verified=True,isolation={'passed':True}),False)
 assert not can_continue('reconciled',dict(resources_removed=False,effective_configuration_verified=True,isolation={'passed':True}),False)
 assert not can_continue('reconciled',dict(resources_removed=True,effective_configuration_verified=True,isolation={'passed':True}),True)


def test_prestart_resume_retains_deadline_and_rejects_any_model_history(tmp_path,monkeypatch):
 import pytest
 from experiments.srn_behavior_discovery_v2 import baseline24 as b
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 checkpoint=tmp_path/'previous.json';write(checkpoint,dict(weekly_allowance=dict(last_percent=7,spent=59,reset=1796888287)))
 runtime=tmp_path/'RUNTIME.json';write(runtime,dict(image='sha256:'+'a'*64))
 for name,has_call in [('empty',False),('nonempty',True)]:
  root=tmp_path/name;d=b.prepare(root,checkpoint_path=checkpoint,runtime_path=runtime,backup_repository=tmp_path/'backup');now=time.time()-20
  store=open_usage_store(root/'data',d);store.set('started',now);store.control('running')
  if has_call:store.reserve_call('already-admitted','pilot_agent',32000,False)
  store.close();write(root/'START.json',dict(started_at=now,deadline=now+86400,pid=0));before=sha(root/'START.json')
  write(root/'PRESTART_REPAIR.json',dict(corrected_definition_sha256=sha(root/'definition.json')))
  monkeypatch.setattr(b.manager,'run',lambda *a,**k:dict(status='completed',history=[]));monkeypatch.setattr(b.durable_backup,'checkpoint',lambda *a,**k:None)
  if has_call:
   with pytest.raises(ValueError,match='zero model calls'):b.run(root,resume_prestart=True)
  else:
   b.run(root,resume_prestart=True)
   assert sha(root/'START.json')==before
   assert read(root/'FINISHED.json')['deadline']==now+86400


def test_repair_resume_preserves_history_and_rejects_unknown_or_expired(tmp_path,monkeypatch):
 import pytest
 from experiments.srn_behavior_discovery_v2 import baseline24 as b
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 checkpoint=tmp_path/'previous.json';write(checkpoint,dict(weekly_allowance=dict(last_percent=14,spent=66,reset=1796888287)))
 runtime=tmp_path/'RUNTIME.json';write(runtime,dict(image='sha256:'+'a'*64))
 root=tmp_path/'run';d=b.prepare(root,checkpoint_path=checkpoint,runtime_path=runtime,backup_repository=tmp_path/'backup');started=time.time()-20
 store=open_usage_store(root/'data',d);store.set('started',started);store.control('running');store.set('open_next_round',85)
 write(root/'START.json',dict(started_at=started,deadline=started+86400,completion_grace_ends=started+87300))
 write(root/'state.json',dict(status='blocked'));before=sha(root/'START.json')
 write(root/'REPAIR_AUTHORIZATION-v1.json',dict(user_authorized=True,corrected_definition_sha256=sha(root/'definition.json'),start_sha256=before,next_round=85))
 deadline=b.validate_repair_resume(root,d,store)
 assert deadline==started+86400 and store.get('open_next_round')==85 and sha(root/'START.json')==before
 store.reserve_call('unresolved','pilot_agent',32000,False)
 with pytest.raises(ValueError,match='unreconciled'):b.validate_repair_resume(root,d,store)
 store.close()
 monkeypatch.setattr(b.time,'time',lambda:started+86401)
 store=open_usage_store(root/'data',d)
 with pytest.raises(ValueError,match='expired'):b.validate_repair_resume(root,d,store)
 store.close()
