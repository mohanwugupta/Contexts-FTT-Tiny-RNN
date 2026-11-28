import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

class BoundaryTests(unittest.TestCase):
 def test_unbound_run_cannot_dispatch(self):
  from experiments.cloud_role_runner_v1.native import run
  with self.assertRaises(PermissionError):run(['codex','exec','-'],Path('/tmp/w'),network=True)
 def test_native_caller_reconciles_usage_and_restores_hooks(self):
  from experiments.cloud_role_runner_v1.native import binding,native_input
  from research_search.orchestration import agent_backend as b
  from research_search.orchestration.store import Store
  from experiments.cloud_role_runner_v1.contract import save
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();cli=root/'codex';cli.write_bytes(b'FAKE_CLI_NOT_EXECUTED')
   runtime=dict(directory=str(root/'rt'),codex_path=str(cli),launcher_path=str(cli),codex_sha256=__import__('hashlib').sha256(cli.read_bytes()).hexdigest(),synthetic=False)
   save(Path(runtime['directory'])/'RUNTIME.json',runtime)
   store=Store(root/'campaign',dict(tokens=1000000,cpu_seconds=1000,optimizer_steps=0,wall_seconds=21600,proposals=2,active_branches=1));store.set('manual_checkpoints',True);store.set('phase','fixture');store.control('running')
   events=[dict(type='turn.completed',usage=dict(input_tokens=100,output_tokens=20,cached_input_tokens=80)),dict(type='item.completed',item=dict(type='agent_message',text='{"fixture":true}'))]
   common=dict(passed=True,CPU_seconds=1,relay_CPU_seconds=1,wall_seconds=.1,returncode=0,stderr='')
   results=[common|dict(mode='login',stdout='Logged in using ChatGPT'),common|dict(mode='quota',stdout='',process=dict(quota=dict(ordinary_usage_allowed=True,buckets={}))),common|dict(mode='exec',stdout='\n'.join(json.dumps(e) for e in events))]
   original=b.run;prompt='Return {"fixture":true}.';context={'synthetic':True}
   with patch('experiments.cloud_role_runner_v1.native.launch',side_effect=results):
    with binding(runtime,b'{}',root/'attempt',store,native_input('initialization',prompt,context),{'type':'object'},19000):
     response=b.invoke(store,'initialization',prompt,context=context)
   self.assertEqual(response['usage']['input_tokens'],100);self.assertEqual(store.totals()['tokens'],120);self.assertIs(b.run,original);self.assertEqual(store.get('status'),'manual_checkpoint');store.close()
