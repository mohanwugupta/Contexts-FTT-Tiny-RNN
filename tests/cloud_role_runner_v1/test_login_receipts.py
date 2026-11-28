import json,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

class LoginReceiptTests(unittest.TestCase):
 def state(self,root):
  return dict(runtime={'codex_path':'/pinned/codex'},out=root,store=SimpleNamespace(get=lambda key:time.time()-10,limits={'wall_seconds':21600}),schema={},auth=b'{}',receipts=[])
 def test_real_login_receipt_has_mode_and_succeeds(self):
  from experiments.cloud_role_runner_v1 import native
  with tempfile.TemporaryDirectory() as d:
   s=self.state(Path(d));receipt=dict(mode='login',passed=True,stdout='Logged in using ChatGPT',stderr='',CPU_seconds=.4,relay_CPU_seconds=.3)
   with patch.object(native,'state',return_value=s),patch.object(native,'launch',return_value=receipt):
    self.assertEqual(native._authenticated(),'/pinned/codex')
   self.assertEqual(s['receipts'][0]['mode'],'login')
   self.assertNotIn('stdout',s['receipts'][0]);self.assertNotIn('stderr',s['receipts'][0])
 def test_failed_receipts_keep_original_error_and_cpu(self):
  from experiments.cloud_role_runner_v1 import native
  for mode in ['login','quota','exec']:
   with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
    s=self.state(Path(d));receipt=dict(mode=mode,passed=False,reason='Call deadline/cancellation reached during setup; no model dispatched',returncode=1,resources_removed=True,CPU_seconds=.4,relay_CPU_seconds=.3)
    with patch.object(native,'state',return_value=s),patch.object(native,'launch',return_value=receipt):
     with self.assertRaisesRegex(RuntimeError,'deadline/cancellation reached during setup'):native._operation(mode)
    self.assertEqual(s['receipts'],[receipt])
 def test_wrong_receipt_mode_is_retained_and_rejected(self):
  from experiments.cloud_role_runner_v1 import native
  with tempfile.TemporaryDirectory() as d:
   s=self.state(Path(d));receipt=dict(mode='exec',passed=True)
   with patch.object(native,'state',return_value=s),patch.object(native,'launch',return_value=receipt):
    with self.assertRaisesRegex(RuntimeError,'receipt mode'):native._operation('login')
   self.assertEqual(s['receipts'],[receipt])

class LoginFailureLedgerTests(unittest.TestCase):
 def test_pre_dispatch_failure_stops_and_retains_unknown_cpu_hold(self):
  from experiments.cloud_role_runner_v1.contract import ROOT,save,sha
  from experiments.cloud_role_runner_v1.rehearsal import prepare,open_store,request,call
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();cli=root/'cli';cli.write_bytes(b'NOT_EXECUTED')
   rt=dict(directory=str(root/'rt'),codex_path=str(cli),codex_sha256=sha(cli),synthetic=False);save(Path(rt['directory'])/'RUNTIME.json',rt)
   evidence=ROOT/'artifacts/cloud-native-trial-v1'
   if not evidence.exists():evidence=Path('/private/tmp/srn-native-review-94e68ca')
   p=root/'rehearsal';prepare(p,rt,evidence);s=open_store(p)
   try:
    packet=request(s,rt);auth=root/'auth';auth.write_text('{"auth_mode":"chatgpt","tokens":{"access_token":"synthetic-token"}}')
    receipt=dict(mode='login',passed=False,reason='Restricted relay did not start',resources_removed=True,relay_CPU_seconds=.3)
    with patch('experiments.cloud_role_runner_v1.native.launch',return_value=receipt) as launch:result=call(s,rt,packet['approval_sha'],auth)
    launch.assert_called_once();self.assertIn('Restricted relay did not start',result['reason'])
    self.assertFalse(result['model_dispatch_attempted']);self.assertIsNone(result['provider_usage']);self.assertIsNone(result['call_id']);self.assertEqual(s.totals()['tokens'],0)
    self.assertTrue(result['owner_CPU_reservation_held']);self.assertEqual(s.totals()['reserved_cpu_seconds'],120)
    self.assertEqual(s.get('phase'),'failed');self.assertEqual(s.get('status'),'stopped')
    started=s.get('started');self.assertEqual(result['deadline'],started+21600)
    saved=json.loads((p/'attempts/specialist_initialization/TRANSPORT.json').read_text());self.assertEqual(saved['receipts'],[receipt])
    with patch('experiments.cloud_role_runner_v1.native.launch') as again:
     with self.assertRaises(ValueError):call(s,rt,packet['approval_sha'],auth)
    again.assert_not_called();self.assertEqual(s.get('started'),started)
   finally:s.close()
