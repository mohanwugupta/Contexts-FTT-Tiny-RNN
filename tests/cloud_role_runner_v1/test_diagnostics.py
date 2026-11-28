import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments.cloud_role_runner_v1.contract import save,sha

class DiagnosticTests(unittest.TestCase):
 def test_saved_failure_and_all_help_checks_collect_without_provider_or_ledger(self):
  from experiments.cloud_role_runner_v1.diagnostics import diagnose
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();attempt=root/'quota';p=attempt/'stage/output';p.mkdir(parents=True)
   (p/'stderr.log').write_text('Error: Permission denied writing application metadata')
   save(p/'PROCESS.json',dict(returncode=1,timed_out=False,CPU_seconds=.5))
   ledger=root/'campaign.sqlite';ledger.write_bytes(b'UNTOUCHED');cli=root/'codex';cli.write_bytes(b'FAKE_NOT_EXECUTED')
   runtime=dict(codex_path=str(cli),codex_sha256=sha(cli));calls=[]
   def run(args,**kw):
    calls.append((args,kw));self.assertTrue(args[-1] in ['--help','--version']);self.assertNotIn('OPENAI_API_KEY',kw['env']);self.assertNotEqual(kw['env']['HOME'],os.environ.get('HOME'))
    return SimpleNamespace(returncode=0,stdout='CLI help',stderr='')
   with patch('experiments.cloud_role_runner_v1.diagnostics.subprocess.run',side_effect=run),patch('experiments.cloud_role_runner_v1.native.launch') as launch:
    r=diagnose(runtime,attempt,root/'diagnosis')
   launch.assert_not_called();self.assertEqual(len(calls),4);self.assertEqual(ledger.read_bytes(),b'UNTOUCHED')
   self.assertEqual(r['saved_failure']['category'],'application_state_permission');self.assertEqual(r['new_provider_calls'],0);self.assertEqual(r['saved_failure']['process']['returncode'],1)
 def test_missing_process_is_preserved_and_jwt_is_redacted(self):
  from experiments.cloud_role_runner_v1.diagnostics import inspect_failure
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'stage/output').mkdir(parents=True);(p/'stage/output/stderr.log').write_text('unexpected argument --stdio token eyJabc.defghijk.lmnopqrst')
   r=inspect_failure(p);self.assertIsNone(r['process']);self.assertEqual(r['category'],'cli_arguments');self.assertNotIn('eyJabc',json.dumps(r))
