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
