import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from experiments.cloud_role_runner_v1.contract import ROOT,save

class RehearsalTests(unittest.TestCase):
 def evidence(self):
  p=ROOT/'artifacts/cloud-native-trial-v1'
  return p if p.exists() else Path('/private/tmp/srn-native-review-94e68ca')
 def runtime(self,root):
  cli=root/'cli';cli.write_bytes(b'SYNTHETIC_NOT_EXECUTED')
  r=dict(directory=str(root/'rt'),codex_path=str(cli),launcher_path=str(cli),codex_sha256=__import__('hashlib').sha256(cli.read_bytes()).hexdigest(),synthetic=False)
  save(Path(r['directory'])/'RUNTIME.json',r);return r
 def test_prepare_has_no_start_or_dispatch(self):
  from experiments.cloud_role_runner_v1.rehearsal import prepare,open_store,status
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();r=self.runtime(root);p=root/'rehearsal'
   with patch('experiments.cloud_role_runner_v1.native.launch') as launch:prepare(p,r,self.evidence())
   launch.assert_not_called();s=open_store(p);self.assertIsNone(s.get('started'));self.assertEqual(s.limits['wall_seconds'],21600);self.assertEqual(s.limits['optimizer_steps'],0);self.assertEqual(s.totals()['tokens'],0);s.close()
 def test_full_mocked_native_loop_and_zero_training(self):
  from experiments.cloud_role_runner_v1.rehearsal import prepare,open_store,request,call,compute
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();r=self.runtime(root);p=root/'rehearsal';prepare(p,r,self.evidence());s=open_store(p)
   replies=[dict(id='initialization-proposal',hypothesis='Existing confidence differs',prediction='Future test',alternative='Other mechanism'),dict(id='learning-proposal',hypothesis='Existing learning is insufficient',prediction='Future test',alternative='Other mechanism'),dict(selected='learning-proposal',reason='Audit competence first'),dict(failed_prediction='No new prediction was tested',alternatives=['Inadequate prior','Handoff issue'],recommendation='Saved-only audit'),dict(decision='inconclusive',reason='Known replay',stop_now=True)]
   for reply in replies:
    packet=request(s,r)
    bad='0'*64
    with patch('experiments.cloud_role_runner_v1.native.launch') as nothing:
     with self.assertRaises(PermissionError):call(s,r,bad)
    nothing.assert_not_called();self.assertIsNone(s.get('started')) if s.get('phase')=='specialist_initialization' else None
    events=[dict(type='turn.completed',usage=dict(input_tokens=100,output_tokens=20,cached_input_tokens=50)),dict(type='item.completed',item=dict(type='agent_message',text=json.dumps(reply)))]
    common=dict(passed=True,CPU_seconds=1,relay_CPU_seconds=1,wall_seconds=.1,returncode=0,stderr='')
    receipts=[common|dict(stdout='Logged in using ChatGPT'),common|dict(stdout='',process=dict(quota=dict(ordinary_usage_allowed=True,buckets={}))),common|dict(stdout='\n'.join(json.dumps(e) for e in events))]
    auth=root/'auth.json';auth.write_text('{"auth_mode":"chatgpt","tokens":{"access_token":"synthetic-token"}}')
    with patch('experiments.cloud_role_runner_v1.native.launch',side_effect=receipts):result=call(s,r,packet['approval_sha'],auth)
    self.assertTrue(result['passed'],result)
    if s.get('phase')=='compute_ready':compute(s)
   self.assertEqual(s.get('phase'),'complete');self.assertEqual(s.get('status'),'stopped');self.assertEqual(s.totals()['optimizer_steps'],0);self.assertEqual(s.totals()['tokens'],600);self.assertIsNotNone(s.get('started'));self.assertEqual(len(s.nodes()),1);s.close()

class ProtectedLedgerTests(unittest.TestCase):
 def test_foreign_ledger_rejected_before_open(self):
  from experiments.cloud_role_runner_v1.rehearsal import open_store
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();(root/'campaign.sqlite').write_bytes(b'FOREIGN_IMMUTABLE_LEDGER');save(root/'definition.json',{'version':'other-program'});save(root/'budgets.json',{})
   with patch('experiments.cloud_role_runner_v1.rehearsal.RehearsalStore') as store:
    with self.assertRaises(ValueError):open_store(root)
   store.assert_not_called();self.assertEqual((root/'campaign.sqlite').read_bytes(),b'FOREIGN_IMMUTABLE_LEDGER')
