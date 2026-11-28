import io,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

def line(value):return (json.dumps(value)+'\n').encode()

class ProtocolTests(unittest.TestCase):
 def test_combined_account_and_quota_uses_only_read_methods(self):
  from experiments.cloud_role_runner_v1.preflight import PreflightSession
  s=PreflightSession('preflight');sent=[s.initial()]
  sent+=s.feed(line(dict(id=0,result={})))
  self.assertEqual(sent[-1]['method'],'account/read');self.assertFalse(sent[-1]['params']['refreshToken'])
  sent+=s.feed(line(dict(id=1,result=dict(account=dict(type='chatgpt',email='private@example.test')))))
  self.assertEqual(sent[-1]['method'],'account/rateLimits/read');self.assertFalse(sent[-1]['params']['supportsLunaReserve'])
  s.feed(line(dict(id=2,result=dict(ordinaryUsageAllowed=True,rateLimits=dict(primary={'usedPercent':20})))))
  self.assertTrue(s.done);self.assertEqual(s.account_type,'chatgpt');self.assertTrue(s.quota['ordinary_usage_allowed'])
  self.assertNotIn('private@example.test',json.dumps(s.summary()))
  self.assertEqual({x['method'] for x in sent},{'initialize','initialized','account/read','account/rateLimits/read'})
 def test_partial_frames_and_unknown_permission_stay_unknown(self):
  from experiments.cloud_role_runner_v1.preflight import PreflightSession
  s=PreflightSession('quota');s.initial();b=line(dict(id=0,result={}))
  self.assertEqual(s.feed(b[:5]),[]);out=s.feed(b[5:]);self.assertEqual(out[-1]['method'],'account/rateLimits/read')
  s.feed(line(dict(id=1,result=dict(rateLimits=dict(primary={'usedPercent':0,'resetsAt':0})))))
  self.assertIsNone(s.quota['ordinary_usage_allowed'])
 def test_rpc_errors_api_account_and_premature_eof_are_explicit(self):
  from experiments.cloud_role_runner_v1.preflight import PreflightSession,PreflightError
  s=PreflightSession('preflight');s.initial()
  with self.assertRaisesRegex(PreflightError,'initialize.*-32602'):s.feed(line(dict(id=0,error=dict(code=-32602,message='Invalid params'))))
  s=PreflightSession('preflight');s.initial();s.feed(line(dict(id=0,result={})))
  with self.assertRaisesRegex(PreflightError,'ChatGPT'):s.feed(line(dict(id=1,result=dict(account=dict(type='apiKey')))))
  s=PreflightSession('quota');s.initial()
  with self.assertRaisesRegex(PreflightError,'initialize'):s.eof()
 def test_unexpected_request_or_duplicate_reply_is_not_executed(self):
  from experiments.cloud_role_runner_v1.preflight import PreflightSession,PreflightError
  for msg in [dict(id=9,method='turn/start',params={}),dict(id=5,result={})]:
   s=PreflightSession('preflight');s.initial()
   with self.assertRaises(PreflightError):s.feed(line(msg))

class NativeCombinedTests(unittest.TestCase):
 def test_auth_and_quota_share_exactly_one_restricted_preflight(self):
  from experiments.cloud_role_runner_v1 import native
  value=dict(runtime=dict(preflight_contract='combined-account-quota-v1',codex_path='/pinned/codex'))
  result=dict(process=dict(account_type='chatgpt',quota=dict(ordinary_usage_allowed=True,buckets={})))
  with patch.object(native,'state',return_value=value),patch.object(native,'_operation',return_value=result) as operation:
   self.assertEqual(native._authenticated(),'/pinned/codex');q=native._quota('/pinned/codex',{})
  operation.assert_called_once_with('preflight',timeout=35,cpu_seconds=40)
  self.assertTrue(q['ordinary_usage_allowed'])
 def test_non_chatgpt_or_absent_preflight_cannot_pass_auth(self):
  from experiments.cloud_role_runner_v1 import native
  for account in [None,'apiKey']:
   value=dict(runtime=dict(preflight_contract='combined-account-quota-v1',codex_path='/pinned/codex'))
   with patch.object(native,'state',return_value=value),patch.object(native,'_operation',return_value=dict(process=dict(account_type=account))):
    with self.assertRaises(RuntimeError):native._authenticated()
 def test_original_invoke_uses_two_containers_and_reconciles_real_shaped_usage(self):
  from experiments.cloud_role_runner_v1.native import binding,native_input
  from experiments.cloud_role_runner_v1.contract import save,sha
  from research_search.orchestration import agent_backend as backend
  from research_search.orchestration.store import Store
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();cli=root/'cli';cli.write_bytes(b'SYNTHETIC_NOT_EXECUTED')
   rt=dict(directory=str(root/'rt'),codex_path=str(cli),codex_sha256=sha(cli),preflight_contract='combined-account-quota-v1');save(Path(rt['directory'])/'RUNTIME.json',rt)
   s=Store(root/'ledger',dict(tokens=1000000,cpu_seconds=900,optimizer_steps=0,wall_seconds=21600,proposals=2,active_branches=1));s.set('phase','fixture');s.set('manual_checkpoints',True);s.control('running')
   events=[dict(type='turn.completed',usage=dict(input_tokens=100,output_tokens=20,cached_input_tokens=50)),dict(type='item.completed',item=dict(type='agent_message',text='{"ok":true}'))]
   common=dict(passed=True,CPU_seconds=.1,relay_CPU_seconds=.1,wall_seconds=.1,returncode=0,stderr='')
   responses=[common|dict(mode='preflight',stdout='',process=dict(account_type='chatgpt',quota=dict(ordinary_usage_allowed=True,buckets={}))),common|dict(mode='exec',stdout='\n'.join(json.dumps(x) for x in events))]
   try:
    with patch('experiments.cloud_role_runner_v1.native.launch',side_effect=responses) as launch:
     with binding(rt,b'{}',root/'attempt',s,native_input('initialization','Fixture',{}),{'type':'object'},19000):r=backend.invoke(s,'initialization','Fixture',context={})
    self.assertEqual([c.args[2] for c in launch.call_args_list],['preflight','exec']);self.assertEqual(s.totals()['tokens'],120);self.assertEqual(r['usage']['input_tokens'],100)
   finally:s.close()

class PrivateStateTests(unittest.TestCase):
 def test_application_metadata_writable_only_in_private_home_auth_readonly(self):
  from experiments.cloud_role_runner_v1.preflight import private_home
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);host=root/'host-auth';host.write_bytes(b'HOST_AUTH_UNCHANGED')
   home=root/'private';private_home(home,b'{"tokens":{"access_token":"synthetic-token"}}')
   self.assertEqual(home.stat().st_mode&0o777,0o700);self.assertEqual((home/'auth.json').stat().st_mode&0o777,0o400)
   (home/'metadata').write_text('allowed');self.assertEqual(host.read_bytes(),b'HOST_AUTH_UNCHANGED')

class FixtureTests(unittest.TestCase):
 def test_synthetic_runtime_allows_only_explicit_fixture_modes(self):
  from experiments.cloud_role_runner_v1.docker import validate_mode
  for mode in ['fixture_preflight','fixture_preflight_error']:validate_mode({'synthetic':True},mode)
  with self.assertRaises(ValueError):validate_mode({'synthetic':True},'preflight')
 def test_rpc_fixture_has_only_read_methods_and_explicit_failure(self):
  from experiments.cloud_role_runner_v1.preflight import fixture_rpc
  messages=[dict(id=0,method='initialize'),dict(method='initialized'),dict(id=1,method='account/read',params={'refreshToken':False}),dict(id=2,method='account/rateLimits/read',params={'supportsLunaReserve':False})]
  for fail in [False,True]:
   with tempfile.TemporaryDirectory() as d:
    inp=io.StringIO(''.join(json.dumps(x)+'\n' for x in messages));out=io.StringIO()
    with patch('sys.stdin',inp),patch('sys.stdout',out):fixture_rpc(fail,Path(d)/'methods.json')
    records=[json.loads(x) for x in out.getvalue().splitlines()]
    if fail:self.assertEqual(records[0]['error']['code'],-32602);self.assertEqual(len(records),1)
    else:self.assertEqual(len(records),3);self.assertTrue(records[-1]['result']['ordinaryUsageAllowed'])
