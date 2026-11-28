import io,json,subprocess,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

class Clock:
 def __init__(self):self.value=100.
 def now(self):return self.value
 def advance(self,n):self.value+=n

class TimingTests(unittest.TestCase):
 def test_slow_setup_does_not_spend_login_execution_allowance(self):
  from experiments.cloud_role_runner_v1.timing import OperationClock
  c=Clock();budget=OperationClock(20,60,200,now=c.now);c.advance(21)
  self.assertEqual(budget.begin_execution(),20);c.advance(19)
  self.assertEqual(budget.execution_remaining(),1)
  c.advance(1)
  with self.assertRaises(TimeoutError):budget.execution_remaining()
 def test_setup_and_campaign_deadlines_are_not_reset(self):
  from experiments.cloud_role_runner_v1.timing import OperationClock
  c=Clock();b=OperationClock(20,60,25,now=c.now);c.advance(21)
  self.assertEqual(b.begin_execution(),4);c.advance(4)
  with self.assertRaises(TimeoutError):b.execution_remaining()
  c=Clock();b=OperationClock(20,60,200,now=c.now);c.advance(60)
  with self.assertRaises(TimeoutError):b.begin_execution()
 def test_direct_caller_keeps_original_total_timeout(self):
  from experiments.cloud_role_runner_v1.timing import OperationClock
  c=Clock();b=OperationClock(20,60,now=c.now);c.advance(19)
  self.assertEqual(b.setup_remaining(60),1);self.assertEqual(b.begin_execution(),1)
 def test_invalid_budgets_and_repeated_phase_start_rejected(self):
  from experiments.cloud_role_runner_v1.timing import OperationClock
  for n in [0,-1,float('nan'),float('inf')]:
   with self.assertRaises(ValueError):OperationClock(n,60,200)
  b=OperationClock(20,60,200);b.begin_execution()
  with self.assertRaises(ValueError):b.begin_execution()

class LifecycleTests(unittest.TestCase):
 def exercise(self,total=200,cancel=False):
  from experiments.cloud_role_runner_v1 import docker
  clock=Clock();started=[];frames=[]
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();source=root/'source';source.mkdir()
   rt=dict(directory=str(root),source=str(source),source_hashes={},socket='/var/run/docker.sock',image='sha256:'+'a'*64,synthetic=True,proxy_environment_sha='fixed')
   out=root/'attempt'
   class Process:
    def __init__(self,args,**kw):
     self.args=args;self.returncode=None;self.stdin=io.BytesIO();self.stdout=io.BytesIO(b'{"ready":true}\n');self.stderr=io.BytesIO();started.append(args)
    def poll(self):return self.returncode
    def communicate(self,data=None,timeout=None):
     if self.args[-1].endswith('-agent'):
      frames.append(data)
      p=out/'stage/output'
      for name,value in [('PROCESS.json',dict(returncode=0,timed_out=False,CPU_seconds=.2)),('ISOLATION.json',dict(passed=True,checks={}))]:(p/name).write_text(json.dumps(value))
      (p/'events.jsonl').write_text('');(p/'stderr.log').write_text('')
     else:(out/'stage/relay/PROXY_USAGE.json').write_text('{"CPU_seconds":0.1}')
     self.returncode=0;return b'',b''
    def kill(self):self.returncode=-9
    def wait(self,timeout=None):self.returncode=0;return 0
   class Selector:
    def register(self,*a):pass
    def select(self,*a):return [True]
    def close(self):pass
   def run(args,**kw):
    cap=kw['timeout']
    if cap<3:
     clock.advance(cap);raise subprocess.TimeoutExpired(args,cap)
    clock.advance(3)
    if args[-2]=='inspect' and 'network' in args:payload=[dict(Internal=True,Driver='bridge')]
    elif args[-2]=='inspect':
     name=args[-1];net=next(x[-1] for x in started if x[-1].endswith('-relay')).removesuffix('-relay')+'-net'
     payload=[dict(NetworkSettings=dict(Networks={'bridge':{},net:{'IPAddress':'172.20.0.2'}}))]
    else:payload={}
    return SimpleNamespace(returncode=0,stdout=json.dumps(payload).encode(),stderr=b'')
   with patch.object(docker.time,'monotonic',clock.now),patch.object(docker.subprocess,'run',side_effect=run),patch.object(docker.subprocess,'Popen',Process),patch.object(docker.selectors,'DefaultSelector',Selector),patch.object(docker,'verify'),patch.object(docker,'proxy_environment_sha',return_value='fixed'),patch.object(docker,'upstream',return_value=None):
    receipt=docker.launch(rt,out,'fixture',{},timeout=20,campaign_timeout=total,setup_timeout=60,cancel_check=lambda:cancel)
   return receipt,json.loads((out/'DOCKER_COMMANDS.json').read_text()),started,frames
 def test_21_second_setup_reaches_role_with_full_execution_allowance(self):
  receipt,commands,started,frames=self.exercise()
  self.assertTrue(receipt['passed'],receipt);self.assertTrue(receipt['role_start_requested']);self.assertEqual(receipt['setup_wall_seconds'],21)
  self.assertEqual(len(frames),1);n=int.from_bytes(frames[0][:4],'big');self.assertEqual(json.loads(frames[0][4:4+n])['wall_seconds'],20)
  for c in commands:self.assertIn('wall_seconds',c);self.assertIn('phase',c)
  self.assertTrue(any(c['command'][-1].endswith('-agent') and 'start' in c['command'] for c in commands))
 def test_outer_deadline_exhaustion_never_starts_role(self):
  receipt,commands,started,frames=self.exercise(total=20)
  self.assertFalse(receipt['passed']);self.assertFalse(receipt['role_start_requested']);self.assertEqual(receipt['failure_stage'],'setup');self.assertEqual(frames,[])
  self.assertFalse(any(x[-1].endswith('-agent') for x in started));self.assertTrue(receipt['resources_removed'])
 def test_cancellation_before_setup_does_not_start_any_process(self):
  receipt,commands,started,frames=self.exercise(cancel=True)
  self.assertFalse(receipt['passed']);self.assertFalse(receipt['role_start_requested']);self.assertEqual(started,[]);self.assertEqual(frames,[])

class NativeTimingTests(unittest.TestCase):
 def test_native_passes_outer_remaining_separately(self):
  from experiments.cloud_role_runner_v1 import native
  store=SimpleNamespace(get=lambda k:100,limits={'wall_seconds':21600})
  s=dict(store=store,out=Path('/tmp/not-executed'),runtime={},schema={},auth=b'{}',receipts=[])
  with patch.object(native,'state',return_value=s),patch.object(native,'remaining',return_value=25),patch.object(native,'launch',return_value=dict(mode='login',passed=True)) as launch:
   native._operation('login')
  self.assertEqual(launch.call_args.kwargs['campaign_timeout'],25)
  self.assertEqual(launch.call_args.kwargs['setup_timeout'],60)
  self.assertEqual(launch.call_args.args[6],20)
