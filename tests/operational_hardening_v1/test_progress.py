import json
from experiments.cloud_role_runner_v1 import bootstrap as b,docker as d


def test_progress_journal_is_atomic_and_contains_no_payload(tmp_path):
 b.save_progress(tmp_path,'prompt_received')
 v=json.loads((tmp_path/'EXECUTION_PROGRESS.json').read_text())
 assert v['phase']=='prompt_received'
 assert set(v)=={'version','phase','pid','monotonic'}
 b.save_progress(tmp_path,'child_start_requested')
 assert json.loads((tmp_path/'EXECUTION_PROGRESS.json').read_text())['phase']=='child_start_requested'
 assert not list(tmp_path.glob('*.tmp'))


def test_progress_survives_missing_process_but_cannot_reconcile(tmp_path):
 out=tmp_path/'output';b.save_progress(out,'child_started')
 receipt={'timed_out':True,'returncode':137};assert d.harvest_output(tmp_path,receipt,b'{}') is None
 assert receipt['execution_progress']['phase']=='child_started'
 assert receipt['CPU_seconds'] is None and receipt.get('isolation') is None
 assert receipt['receipt_status']=='missing_process'
 assert 'not usage' in receipt['progress_notice']


def test_progress_is_optional_and_never_exposes_extra_fields(tmp_path):
 out=tmp_path/'output';b.save_process(out,{'returncode':0,'CPU_seconds':.5})
 (out/'EXECUTION_PROGRESS.json').write_text(json.dumps({'version':'role-progress-v1','phase':'prompt_received','pid':1,'monotonic':1,'unexpected':'DO_NOT_EXPORT'}))
 receipt={};d.harvest_output(tmp_path,receipt,b'{}')
 assert receipt['CPU_seconds']==.5
 assert 'DO_NOT_EXPORT' not in json.dumps(receipt)


def test_invalid_or_symlink_progress_does_not_mask_known_cpu(tmp_path):
 out=tmp_path/'output';b.save_process(out,{'returncode':0,'CPU_seconds':.5})
 p=out/'EXECUTION_PROGRESS.json';p.write_text('[]')
 r={};d.harvest_output(tmp_path,r,b'{}');assert r['CPU_seconds']==.5 and r['progress_status']=='invalid'
 p.unlink();p.symlink_to(tmp_path/'never-read')
 r={};d.harvest_output(tmp_path,r,b'{}');assert r['CPU_seconds']==.5 and r['progress_status']=='invalid'


def test_prompt_file_preserves_full_large_utf8_input(tmp_path):
 import hashlib
 payload=('é'*335834).encode();p=tmp_path/'prompt.txt';p.write_bytes(payload)
 assert b.read_prompt_file(p,len(payload),hashlib.sha256(payload).hexdigest())==payload


def test_prompt_file_identity_and_length_are_checked(tmp_path):
 import hashlib,pytest
 p=tmp_path/'prompt.txt';p.write_bytes(b'payload');h=hashlib.sha256(b'payload').hexdigest()
 with pytest.raises(ValueError,match='changed'):b.read_prompt_file(p,6,h)
 with pytest.raises(ValueError,match='changed'):b.read_prompt_file(p,7,'incorrect')
 link=tmp_path/'link';link.symlink_to(p)
 with pytest.raises(ValueError,match='metadata'):b.read_prompt_file(link,7,h)


def test_unreadable_optional_stream_does_not_erase_receipts(tmp_path,monkeypatch):
 from pathlib import Path
 out=tmp_path/'output';b.save_process(out,{'returncode':0,'CPU_seconds':.5});(out/'events.jsonl').touch()
 original=Path.read_text
 def unreadable(path,*a,**k):
  if path.name=='events.jsonl':raise PermissionError('fixture unreadable stream')
  return original(path,*a,**k)
 monkeypatch.setattr(Path,'read_text',unreadable)
 receipt={};assert d.harvest_output(tmp_path,receipt,b'{}')['CPU_seconds']==.5
 assert receipt['CPU_seconds']==.5
 assert any('events.jsonl' in e for e in receipt['receipt_errors'])


def test_live_exec_rejects_legacy_prompt_transport_before_attempt(tmp_path):
 import pytest
 with pytest.raises(ValueError,match='Readonly prompt-file role runtime required'):
  d.launch({'synthetic':False},tmp_path/'never-created','exec',{})
 assert not (tmp_path/'never-created').exists()
