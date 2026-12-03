import io,json
import pytest
from experiments.cloud_role_runner_v1 import bootstrap as b

def test_complete_prompt_accepts_recorded_failure_size():
    assert b.read_prompt(io.BytesIO(b'x'*66819))==b'x'*66819

def test_startup_failures_stay_redacted_and_large_prompts_are_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(b,'_child_start_requested',False,raising=False)
    monkeypatch.setattr(b,'_auth_for_redaction',b'{"tokens":{"access_token":"private-secret-value"}}',raising=False)
    def fail():raise ValueError('Prompt bound private-secret-value')
    with pytest.raises(SystemExit):b.startup_guard(fail,tmp_path)
    d=json.loads((tmp_path/'PROCESS.json').read_text())
    assert d['no_model_started'] and d['failure_stage']=='startup'
    assert 'private-secret-value' not in (tmp_path/'stderr.log').read_text()
    assert 'Prompt bound' in (tmp_path/'stderr.log').read_text()
    payload=('é'*150000).encode()
    assert b.read_prompt(io.BytesIO(payload))==payload

def test_transport_captures_missing_receipt_error_privately(tmp_path):
    from experiments.cloud_role_runner_v1.docker import capture_streams
    auth=b'{"tokens":{"access_token":"private-secret-value"}}'
    capture_streams(tmp_path,b'',b'ValueError: Prompt bound private-secret-value https://user:password@proxy.example',auth)
    text=(tmp_path/'LAUNCH_STDERR.log').read_text()
    assert 'Prompt bound' in text and 'private-secret-value' not in text and 'password' not in text
    assert (tmp_path/'LAUNCH_STDERR.log').stat().st_mode & 0o777==0o600

def test_synthetic_child_consumes_full_prompt_before_reply(monkeypatch):
    import types
    stream=io.BytesIO(b'x'*300000);out=io.StringIO()
    monkeypatch.setattr(b,'proof',lambda *args:None)
    monkeypatch.setattr(b.sys,'stdin',types.SimpleNamespace(buffer=stream))
    monkeypatch.setattr(b.sys,'stdout',out)
    monkeypatch.setattr(b.Path,'is_file',lambda *args:False)
    b.child('fixture','proxy',True)
    assert stream.tell()==300000
    assert 'turn.completed' in out.getvalue()
