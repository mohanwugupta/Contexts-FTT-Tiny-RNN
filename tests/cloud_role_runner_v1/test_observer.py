import json
import pytest
from experiments.cloud_role_runner_v1.observer import Summary,observed_args,VERSION


def test_metadata_whitelist_discards_payload_auth_and_error_strings():
 s=Summary(now=lambda:10)
 attrs=[{'key':'event.name','value':{'stringValue':'codex.sse_event'}},{'key':'event.kind','value':{'stringValue':'response.output_text.delta'}},{'key':'duration_ms','value':{'stringValue':'12'}},{'key':'error.message','value':{'stringValue':'secret-error'}},{'key':'prompt','value':{'stringValue':'secret-prompt'}}]
 s.logs({'resourceLogs':[{'resource':{'attributes':[{'key':'auth','value':{'stringValue':'secret-token'}}]},'scopeLogs':[{'logRecords':[{'body':{'stringValue':'secret-body'},'attributes':attrs}]}]}]})
 raw=json.dumps(s.snapshot())
 assert 'secret-' not in raw and 'response.output_text.delta' in raw
 assert s.snapshot()['events'][0]['error_present'] is True


def test_exporter_cannot_be_external_and_exec_identity_is_unchanged():
 for url in ['https://example.com/v1/logs','http://localhost:123/v1/logs','http://127.0.0.1:123/unsafe','http://user:secret@127.0.0.1:123/v1/logs']:
  with pytest.raises(ValueError):observed_args(['/codex','exec','-'],url)
 args=observed_args(['/codex','exec','-'],'http://127.0.0.1:123/v1/logs')
 assert args[0]=='/codex' and args[1]=='exec' and args[-1]=='-'
 assert not any('model_provider' in x or 'model=' in x for x in args)
 assert 'otel.log_user_prompt=false' in args and 'otel.log_agent_responses=false' in args


def test_untrusted_kinds_are_bounded_and_names_never_reflect():
 s=Summary(now=lambda:10)
 for i in range(1000):
  attrs=[{'key':'event.name','value':{'stringValue':'codex.sse_event'}},{'key':'event.kind','value':{'stringValue':'untrusted-'+str(i)}},{'key':'attempt','value':{'intValue':str(i)}}]
  s.logs({'resourceLogs':[{'scopeLogs':[{'logRecords':[{'attributes':attrs}]}]}]})
 assert len(s.snapshot()['events'])==1
 assert 'untrusted-' not in json.dumps(s.snapshot())


def test_collector_is_loopback_only_and_drops_malformed_large_requests(tmp_path):
 import urllib.request,urllib.error
 from experiments.cloud_role_runner_v1.observer import Collector
 c=Collector(tmp_path);assert c.server.server_address[0]=='127.0.0.1';c.start()
 try:
  with urllib.request.urlopen(urllib.request.Request(c.endpoint,data=b'{bad',headers={'Content-Type':'application/json'}),timeout=3) as r:assert r.status==200
  import http.client
  con=http.client.HTTPConnection('127.0.0.1',c.server.server_port,timeout=3)
  con.request('POST','/v1/logs',body=b'',headers={'Content-Length':'2097153'})
  assert con.getresponse().status==200;con.close()
 finally:c.close()
 d=json.loads((tmp_path/'SERVICE_BOUNDARY.json').read_text())
 assert d['invalid_batches']==2 and d['state']=='stopped' and 'xxxx' not in json.dumps(d)


def test_native_defaults_and_model_routing_stay_exact():
 from experiments.cloud_role_runner_v1.contract import codex_argv
 original=codex_argv('exec');observed=observed_args(original,'http://127.0.0.1:123/v1/logs')
 # Every original argument remains in identical order, including provider and model.
 assert observed[:len(original)-1]==original[:-1] and observed[-1]==original[-1]
 assert all('127.0.0.1' in s for s in observed[len(original)-1:] if 'endpoint=' in s)
 assert 'otel.trace_exporter="none"' in observed


def test_observer_start_failure_reaps_child_without_masking_original(monkeypatch):
 import subprocess,sys,time
 from experiments.cloud_role_runner_v1.bootstrap import monitor_observed
 class Broken:
  closed=False
  def start(self):raise RuntimeError('synthetic observer startup failure')
  def close(self):self.closed=True
 observer=Broken();p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 with pytest.raises(RuntimeError,match='synthetic observer startup failure'):monitor_observed(p,b'input',None,'exec',b'{}',time.monotonic()+2,observer=observer)
 assert p.poll() is not None and observer.closed
 for pipe in [p.stdin,p.stdout,p.stderr]:pipe.close()


def test_collector_thread_start_failure_closes_without_shutdown_deadlock(tmp_path,monkeypatch):
 import threading
 from experiments.cloud_role_runner_v1.observer import Collector
 c=Collector(tmp_path)
 monkeypatch.setattr(threading.Thread,'start',lambda self:(_ for _ in ()).throw(RuntimeError('synthetic thread failure')))
 with pytest.raises(RuntimeError):c.start()
 c.close();assert c.summary.snapshot()['state']=='failed'
