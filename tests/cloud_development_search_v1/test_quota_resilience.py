import pytest
from experiments.cloud_development_search_v1 import quota_lifecycle as q

def test_only_closed_pre_execution_quota_timeouts_are_retryable():
 receipt=dict(mode='preflight',failure_stage='setup',resources_removed=True,role_start_requested=False,execution_wall_seconds=0,error_type='TimeoutExpired')
 commands=[dict(command=['docker','create'],phase='setup',timed_out=True)]
 assert q.retryable_setup(receipt,commands)
 for changes in [dict(resources_removed=False),dict(role_start_requested=True),dict(failure_stage='execution'),dict(error_type='RuntimeError')]:assert not q.retryable_setup(dict(receipt,**changes),commands)
 assert not q.retryable_setup(receipt,None)
 assert not q.retryable_setup(receipt,[dict(command=['docker','start'],phase='execution')])


def test_closed_setup_retry_preserves_failed_receipt_and_charges_cpu(tmp_path,monkeypatch):
 import time
 from research_search.common import write,sha
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1 import controller as c
 s=Store(tmp_path/'data',c.LIMITS);s.control('running');seen=[]
 def launch(runtime,out,mode,*a,**kw):
  assert mode=='preflight';seen.append(out)
  if len(seen)==1:
   r=dict(passed=False,mode=mode,failure_stage='setup',resources_removed=True,role_start_requested=False,execution_wall_seconds=0,error_type='TimeoutExpired',relay_CPU_seconds=.2)
  else:r=dict(passed=True,CPU_seconds=.1,relay_CPU_seconds=.1,process={'quota':{'ordinary_usage_allowed':True,'buckets':{'x':{'primary':{'windowDurationMins':10080,'usedPercent':60,'resetsAt':time.time()+10000}}}}})
  write(out/'RECEIPT.json',r);write(out/'DOCKER_COMMANDS.json',[dict(phase='setup',command=['docker','create'])]);return r
 monkeypatch.setattr(c,'launch',launch)
 d=dict(weekly_baseline=58,stop_dispatch_percent=86,weekly_cumulative_dispatch_stop=28)
 c.quota_check(tmp_path,d,s,{},b'fixture','read',time.time()+200)
 assert len(seen)==2 and seen[0]!=seen[1]
 assert sha(seen[0]/'RECEIPT.json')
 assert s.db.execute("SELECT count(*) FROM cpu WHERE status='reserved'").fetchone()[0]==0
 assert s.db.execute('SELECT count(*) FROM calls').fetchone()[0]==0
 s.close()


def test_ready_reply_resumes_only_quota_then_reuses_without_extra_model(tmp_path,monkeypatch):
 import time
 from research_search.common import write
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1 import controller as c,pending_role,native_auth
 s=Store(tmp_path/'data',c.LIMITS);s.control('running');label='round-01-coordinator_select';role='coordinator_select';context={'question':'same'};schema=c.role_schema(role);reply={'selected':'initialization','reason':'fixture'}
 s.reserve_call('call','pilot_agent',1000,False);s.reconcile_call('call',{'input_tokens':100,'cached_input_tokens':0,'output_tokens':10});s.reserve_cpu('model-cpu',10);s.reconcile_cpu('model-cpu',.2)
 write(tmp_path/'calls'/(label+'-request.json'),dict(role=role,context=context,schema=schema))
 write(tmp_path/'replies'/(label+'.json'),reply)
 write(tmp_path/'calls'/(label+'-exec')/'RECEIPT.json',dict(passed=True,resources_removed=True,effective_configuration_verified=True,isolation={'passed':True}))
 pending_role.capture(tmp_path,s,label,role,context,schema,'call','model-cpu',{})
 monkeypatch.setattr(native_auth,'refresh_auth',lambda *a:b'fixture')
 monkeypatch.setattr(c,'launch',lambda *a,**k:pytest.fail('No repeated model call'))
 checks=[]
 def quota(*a):checks.append(a[6]);return {},27
 monkeypatch.setattr(c,'quota_check',quota)
 for _ in range(2):assert c.call_role(tmp_path,{},s,{},tmp_path/'unused',1,role,context,time.time()+100)==reply
 assert len(checks)==1 and s.totals()['tokens']==110
 assert s.db.execute('SELECT count(*) FROM calls').fetchone()[0]==1
 write(tmp_path/'replies'/(label+'.json'),dict(reply,reason='modified'))
 with pytest.raises(RuntimeError,match='evidence changed'):c.call_role(tmp_path,{},s,{},tmp_path/'unused',1,role,context,time.time()+100)
 s.close()


def test_cli_stage_shares_only_unchanged_read_only_binary(tmp_path):
 from experiments.cloud_role_runner_v1.docker import stage_runtime_source
 from research_search.common import sha
 source=tmp_path/'source';source.mkdir();binary=source/'codex';binary.write_bytes(b'fixture CLI');binary.chmod(0o555);(source/'helper.py').write_text('pass')
 stage_runtime_source(source,tmp_path/'stage',sha(binary))
 assert binary.stat().st_ino==(tmp_path/'stage/codex').stat().st_ino
 assert (source/'helper.py').stat().st_ino!=(tmp_path/'stage/helper.py').stat().st_ino
 binary.chmod(0o755)
 with pytest.raises(ValueError):stage_runtime_source(source,tmp_path/'bad',sha(binary))

@pytest.mark.parametrize('closed,expected',[(True,3),(False,1)])
def test_preflight_retries_are_bounded_and_never_repeat_execution_failure(tmp_path,monkeypatch,closed,expected):
 import time
 from research_search.common import write
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1 import controller as c
 s=Store(tmp_path/'data',c.LIMITS);s.control('running');seen=[]
 def launch(runtime,out,mode,*a,**kw):
  seen.append(mode)
  r=dict(passed=False,mode=mode,resources_removed=True,role_start_requested=not closed,failure_stage='setup' if closed else 'execution',execution_wall_seconds=0 if closed else 1,error_type='TimeoutExpired' if closed else 'RuntimeError',relay_CPU_seconds=.1)
  if not closed:r['CPU_seconds']=.1
  write(out/'RECEIPT.json',r);write(out/'DOCKER_COMMANDS.json',[dict(phase='setup' if closed else 'execution',command=['docker','create'])]);return r
 monkeypatch.setattr(c,'launch',launch)
 with pytest.raises(RuntimeError,match='preflight failed'):c.quota_check(tmp_path,{},s,{},b'fixture','q',time.time()+500)
 assert seen==['preflight']*expected
 assert s.db.execute('SELECT count(*) FROM calls').fetchone()[0]==0
 s.close()
