import time,pytest
from research_search.common import read

def test_oversized_prompt_reaches_transport_without_losing_content(tmp_path,monkeypatch):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1 import controller as c,native_auth
 s=Store(tmp_path/'data',c.LIMITS);s.control('running');body='é'*75000
 monkeypatch.setattr(native_auth,'refresh_auth',lambda *a:b'{}')
 monkeypatch.setattr(c,'quota_check',lambda *a:({},1))
 class ReachedTransport(Exception):pass
 def launch(*a,**kw):
  assert body in kw['prompt'] and 'ADVISORY' in kw['prompt'];raise ReachedTransport
 monkeypatch.setattr(c,'launch',launch)
 with pytest.raises(ReachedTransport):c.call_role(tmp_path,{'experiment_protocol':'open-research-v1'},s,{'prompt_advisory_bytes':131072},tmp_path/'unused',1,'open_critic',{'source':body},time.time()+100)
 v=read(tmp_path/'calls/round-01-open_critic-request.json');assert v['prompt_size']['exceeded'] and body in v['prompt']
 s.close()

def test_docker_host_does_not_reject_on_advisory_size(tmp_path,monkeypatch):
 from experiments.cloud_role_runner_v1 import docker
 class SourceValidationReached(Exception):pass
 monkeypatch.setattr(docker,'validate_mode',lambda *a:None)
 def sha(*a):raise SourceValidationReached
 monkeypatch.setattr(docker,'sha',sha)
 runtime=dict(prompt_max_bytes=131072,source=str(tmp_path/'source'),source_hashes={'code.py':'hash'})
 with pytest.raises(SourceValidationReached):docker.launch(runtime,tmp_path/'attempt','exec',{},prompt='x'*300000)
