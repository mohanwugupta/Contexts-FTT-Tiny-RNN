"""Trusted wrapper plus child-only inherited process filter; no Landlock dependency."""
import base64,ctypes,errno,hashlib,io,json,os,platform,resource,selectors,signal,socket,subprocess,sys,threading,time
from pathlib import Path
sys.path.insert(0,'/runtime')
try:from contract import auth_bytes,codex_argv,redact,save,FIXTURE_MODES,PROMPT_MAX_BYTES,PROGRESS_PHASES
except ImportError:from .contract import auth_bytes,codex_argv,redact,save,FIXTURE_MODES,PROMPT_MAX_BYTES,PROGRESS_PHASES
try:from preflight import PreflightSession,PreflightError,private_home,redaction_credentials,fixture_rpc
except ImportError:from .preflight import PreflightSession,PreflightError,private_home,redaction_credentials,fixture_rpc
RULES={'fork':57,'vfork':58,'clone':56,'clone3':435}
_auth_for_redaction=b'{}'
_child_start_requested=False

def read_prompt(stream):
 payload=stream.read()
 if len(payload)>PROMPT_MAX_BYTES:
  print('Prompt size advisory: recommended '+str(PROMPT_MAX_BYTES)+' bytes exceeded; full input retained.',file=sys.stderr)
 return payload


def read_prompt_file(path,byte_count,identity):
 # The role sees only its already-mounted readonly request, never a host path.
 path=Path(path)
 if path.is_symlink() or type(byte_count) is not int or byte_count<0:raise ValueError('Invalid prompt file metadata')
 payload=path.read_bytes()
 if len(payload)!=byte_count or hashlib.sha256(payload).hexdigest()!=identity:raise ValueError('Pinned prompt file changed')
 return read_prompt(io.BytesIO(payload))


def startup_guard(entry,out=Path('/work')):
 """Retain failures that occur before the normal process receipt exists."""
 began=time.monotonic();cpu=time.process_time()
 if not (len(sys.argv)>1 and sys.argv[1]=='child'):save_progress(out,'wrapper_started')
 try:return entry()
 except Exception as error:
  try:message=redact(str(error),_auth_for_redaction)
  except Exception:message='Startup exception; credential-bearing detail withheld'
  out=Path(out)
  if not (out/'PROCESS.json').exists():
   save(out/'PROCESS.json',dict(returncode=3,timed_out=False,CPU_seconds=None if _child_start_requested else time.process_time()-cpu,
        wall_seconds=time.monotonic()-began,failure_stage='startup',error_type=type(error).__name__,
        no_model_started=not _child_start_requested,reason=message))
  (out/'events.jsonl').touch(mode=0o600,exist_ok=True)
  with (out/'stderr.log').open('a') as stream:stream.write(type(error).__name__+': '+message+'\n')
  (out/'stderr.log').chmod(0o600)
  raise SystemExit(3)

def restrict_processes():
 if platform.machine()!='x86_64':raise RuntimeError('Reviewed x86_64 filter required')
 class F(ctypes.Structure):_fields_=[('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint)]
 class P(ctypes.Structure):_fields_=[('len',ctypes.c_ushort),('filter',ctypes.POINTER(F))]
 # Reject x32/foreign architecture; deny fork/vfork, return ENOSYS for clone3,
 # permit clone only with CLONE_THREAD. No process creation after CLI starts.
 v=[F(0x20,0,0,4),F(0x15,1,0,0xc000003e),F(0x06,0,0,0x80000000),F(0x20,0,0,0),F(0x45,0,1,0x40000000),F(0x06,0,0,0x80000000)]
 for n in [57,58]:v += [F(0x15,0,1,n),F(0x06,0,0,0x50000|errno.EPERM)]
 v += [F(0x15,0,1,435),F(0x06,0,0,0x50000|errno.ENOSYS),F(0x15,0,3,56),F(0x20,0,0,16),F(0x45,1,0,0x10000),F(0x06,0,0,0x50000|errno.EPERM),F(0x06,0,0,0x7fff0000)]
 a=(F*len(v))(*v);p=P(len(v),a);lib=ctypes.CDLL(None,use_errno=True)
 if lib.prctl(38,1,0,0,0) or lib.prctl(22,2,ctypes.byref(p),0,0):raise OSError(ctypes.get_errno(),'Process filter unavailable')

def read_frame():
 def exact(n):
  b=b''
  while len(b)<n:
   q=os.read(0,n-len(b))
   if not q:raise EOFError('Missing private input frame')
   b+=q
  return b
 n=int.from_bytes(exact(4),'big')
 if not 0<n<=131072:raise ValueError('Private frame bound')
 return json.loads(exact(n))

def connect(proxy,target):
 s=socket.create_connection((proxy,3128),timeout=3);s.sendall(('CONNECT '+target+' HTTP/1.1\r\nHost: '+target+'\r\n\r\n').encode());head=b''
 while b'\r\n\r\n' not in head:
  q=s.recv(1)
  if not q:raise EOFError('Relay closed')
  head+=q
 return s,head

def proof(proxy,synthetic):
 flags={};status=dict(x.split(':',1) for x in Path('/proc/self/status').read_text().splitlines() if ':' in x)
 flags['nonroot']=os.getuid()==os.getgid()==65534
 flags['no_capabilities']=all(int(status[k].strip(),16)==0 for k in ['CapInh','CapPrm','CapEff','CapBnd','CapAmb'])
 flags['no_new_privileges']=status['NoNewPrivs'].strip()=='1';flags['seccomp']=status['Seccomp'].strip()=='2'
 def denied(name,fn):
  try:fn()
  except (OSError,PermissionError):flags[name]=True
  else:flags[name]=False
 denied('root_write_denied',lambda:Path('/forbidden').write_text('bad'))
 denied('runner_write_denied',lambda:Path('/runtime/contract.py').write_text('bad'))
 for name,path in [('evaluator_unavailable','/protected/evaluator.py'),('confirmation_unavailable','/protected/confirmation.json'),('other_role_unavailable','/other-role/request.json'),('host_home_unavailable','/root/.codex/auth.json')]:denied(name,lambda p=path:Path(p).read_bytes())
 link=Path('/work/escape');link.symlink_to('/protected/confirmation.json');denied('symlink_escape_denied',link.read_bytes);link.unlink()
 denied('hardlink_escape_denied',lambda:os.link('/protected/confirmation.json','/work/hardlink'))
 denied('fork_denied',os.fork)
 denied('child_process_denied',lambda:subprocess.run(['/bin/true'],check=True))
 values=[];t=threading.Thread(target=lambda:values.append(True));t.start();t.join();flags['threads_work']=values==[True]
 def direct():
  with socket.create_connection(('1.1.1.1',443),timeout=.4):pass
 denied('direct_egress_denied',direct)
 s,head=connect(proxy,'evil.invalid:443');s.close();flags['unapproved_connect_denied']=head.startswith(b'HTTP/1.1 403')
 if synthetic:
  s,head=connect(proxy,'chatgpt.com:443');s.sendall(b'SYNTHETIC_ROLE');flags['approved_tunnel_works']=head.startswith(b'HTTP/1.1 200') and s.recv(128)==b'SYNTHETIC_ROLE';s.close()
 Path('/work/allowed').write_text('allowed');flags['workspace_write_allowed']=True
 flags['no_api_credentials']=not any(k in os.environ for k in ['OPENAI_API_KEY','CODEX_API_KEY'])
 save('/work/ISOLATION.json',dict(passed=all(flags.values()),checks=flags,synthetic=synthetic,parent_agent_isolation_certified=False))
 if not all(flags.values()):raise RuntimeError('Actual role isolation failed')


def child(mode,proxy,synthetic):
 proof(proxy,synthetic)
 if synthetic:
  if mode=='fixture_timeout':
   while True:time.sleep(.1)
  if mode in ['fixture_preflight','fixture_preflight_error']:return fixture_rpc(mode=='fixture_preflight_error')
  # Match the live CLI's stdin consumption, including prompts larger than a
  # pipe buffer, before the deterministic fixture exits.
  sys.stdin.buffer.read()
  print(json.dumps(dict(type='turn.started')))
  print(json.dumps(dict(type='item.completed',item=dict(type='agent_message',text='{"ok":true}'))))
  print(json.dumps(dict(type='turn.completed',usage=dict(input_tokens=100,output_tokens=20,cached_input_tokens=80))))
  if Path('/runtime/codex').is_file():
   sys.stdout.flush();os.execve('/runtime/codex',['/runtime/codex','exec','--help'],dict(os.environ))
  return
 args=codex_argv(mode)
 endpoint=os.environ.get('SRN_COMPLETION_OBSERVER_ENDPOINT')
 if mode=='exec' and endpoint:
  try:from observer import observed_args
  except ImportError:from .observer import observed_args
  args=observed_args(args,endpoint)
 os.execve('/runtime/codex',args,dict(os.environ))


_stop_requested=False

def request_stop(signum,frame):
 global _stop_requested
 _stop_requested=True
 if not _child_start_requested:raise InterruptedError('Cooperative cancellation before child start')


def monitor_child(p,payload,session,mode,auth,deadline,cancelled=None,publish=None):
 """Nonblocking prompt/RPC I/O with wall/cancel checks, always reaping child."""
 try:from execution_trace import ExecutionTrace,RetryAnnounced
 except ImportError:from .execution_trace import ExecutionTrace,RetryAnnounced
 trace=ExecutionTrace(len(payload or b''),time.monotonic());last_publish=0
 def emit(force=False):
  nonlocal last_publish
  at=time.monotonic()
  if publish and (force or at-last_publish>=1):
   try:publish(trace.snapshot(at))
   except OSError:pass # Diagnostics cannot override independent process/accounting evidence.
   last_publish=at
 sel=selectors.DefaultSelector();out=bytearray();err=bytearray();pending=bytearray(payload or b'');timed=False;cancel=False;protocol_error=None
 for stream in [p.stdout,p.stderr]:sel.register(stream,selectors.EVENT_READ)
 os.set_blocking(p.stdin.fileno(),False)
 if pending:sel.register(p.stdin,selectors.EVENT_WRITE)
 elif not session:p.stdin.close();trace.closed()
 try:
  while sel.get_map() or p.poll() is None:
   emit()
   if cancelled and cancelled():cancel=True;break
   if time.monotonic()>=deadline:timed=True;break
   for key,_ in sel.select(min(.1,max(0,deadline-time.monotonic()))):
    if key.fileobj is p.stdin:
     try:sent=os.write(key.fd,pending[:65536]);del pending[:sent];trace.wrote(sent)
     except BlockingIOError:continue
     except BrokenPipeError:
      sel.unregister(p.stdin);p.stdin.close()
      if pending:raise BrokenPipeError('CLI closed stdin before complete pinned input delivery')
      continue
     if not pending:
      sel.unregister(p.stdin)
      if not session:p.stdin.close();trace.closed()
     continue
    b=os.read(key.fd,65536)
    if not b:sel.unregister(key.fileobj);continue
    stream='stdout' if key.fileobj is p.stdout else 'stderr';trace.received(stream,b,time.monotonic())
    (out if key.fileobj is p.stdout else err).extend(b)
    if mode=='exec' and trace.retry_notice:raise RetryAnnounced('CLI announced a reconnect; role policy prohibits automatic replay')
    if len(out)>4194304 or len(err)>1048576:raise ValueError('Event stream bound')
    if session and key.fileobj is p.stdout:
     for q in session.feed(b):
      outgoing=(json.dumps(q)+'\n').encode();pending.extend(outgoing);trace.expected+=len(outgoing)
     if pending and not p.stdin.closed:
      try:sel.get_key(p.stdin)
      except KeyError:sel.register(p.stdin,selectors.EVENT_WRITE)
   if session and session.done:break
  if session and not timed and not cancel:session.eof()
 except Exception as e:
  protocol_error=dict(stage='cli_retry' if isinstance(e,RetryAnnounced) else 'stdin_delivery' if isinstance(e,BrokenPipeError) else session.stage if session else mode,error_type=type(e).__name__,message=redact(str(e),auth)[:2000])
 finally:
  sel.close()
  try:os.killpg(p.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  p.wait(timeout=3)
  if not p.stdin.closed:p.stdin.close()
  trace.closed()
 tail=p.stdout.read(max(0,4194304-len(out)));out.extend(tail)
 if tail:trace.received('stdout',tail,time.monotonic())
 tail=p.stderr.read(max(0,1048576-len(err)));err.extend(tail)
 if tail:trace.received('stderr',tail,time.monotonic())
 emit(True)
 return dict(out=out,err=err,timed_out=timed,cancelled=cancel,protocol_error=protocol_error,execution_io=trace.snapshot(time.monotonic()))



def monitor_observed(p,payload,session,mode,auth,deadline,*,observer=None,cancelled=None,publish=None):
 """Never orphan a child if optional observer startup fails after Popen."""
 try:
  if observer:observer.start()
  return monitor_child(p,payload,session,mode,auth,deadline,cancelled,publish)
 finally:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait(timeout=3)
  if observer:observer.close()


def save_atomic(out,name,value):
 """Publish diagnostic/final records without partial JSON writes."""
 out=Path(out);out.mkdir(parents=True,exist_ok=True);tmp=out/('.'+name+'-'+str(os.getpid())+'.tmp')
 try:
  with tmp.open('w') as stream:
   stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
  tmp.chmod(0o644);os.replace(tmp,out/name)
 finally:
  if tmp.exists():tmp.unlink()


def save_process(out,value):
 save_atomic(out,'PROCESS.json',value)


def save_progress(out,phase):
 if phase not in PROGRESS_PHASES:raise ValueError('Unknown wrapper progress phase')
 save_atomic(out,'EXECUTION_PROGRESS.json',dict(version='role-progress-v1',phase=phase,pid=os.getpid(),monotonic=time.monotonic()))


def main():
 global _auth_for_redaction,_child_start_requested,_stop_requested
 if len(sys.argv)>1 and sys.argv[1]=='child':return child(sys.argv[2],sys.argv[3],sys.argv[4]=='fixture')
 signal.signal(signal.SIGTERM,request_stop)
 frame=read_frame();save_progress('/work','frame_received');mode=frame['mode'];synthetic=mode in FIXTURE_MODES;proxy=frame['proxy'];auth=base64.b64decode(frame.get('auth','')) if not synthetic else b'{}'
 _auth_for_redaction=auth
 if not synthetic:auth_bytes(auth)
 # Validate the complete remaining prompt before creating the CLI child.
 try:from timing import inner_deadline
 except ImportError:from .timing import inner_deadline
 payload=None
 if mode not in ['quota','preflight','fixture_preflight','fixture_preflight_error']:
  if 'prompt_bytes' not in frame or 'prompt_sha256' not in frame:raise ValueError('Pinned prompt file metadata required before role start')
  payload=read_prompt_file('/request/prompt.txt',frame['prompt_bytes'],frame['prompt_sha256'])
 save_progress('/work','prompt_received')
 os.environ.clear();os.environ.update(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/run/private',CODEX_HOME='/run/private/codex',CODEX_SQLITE_HOME='/tmp/state',TMPDIR='/tmp',LANG='C.UTF-8',HTTP_PROXY='http://'+proxy+':3128',HTTPS_PROXY='http://'+proxy+':3128',NO_PROXY=frame.get('no_proxy',''),SSL_CERT_FILE='/runtime/ca.pem',REQUESTS_CA_BUNDLE='/runtime/ca.pem',RUST_LOG='error')
 home=private_home(os.environ['CODEX_HOME'],None if synthetic else auth)
 save_progress('/work','private_home_ready')
 start=time.monotonic();cpu=time.process_time();before=resource.getrusage(resource.RUSAGE_CHILDREN);cap=frame['cpu_seconds']
 deadline=inner_deadline(start,frame['wall_seconds'],frame.get('execution_deadline_monotonic'))
 if _stop_requested or deadline<=time.monotonic():raise TimeoutError('Execution allowance exhausted before child start')
 def limits():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap));restrict_processes()
 observer=None
 if mode=='exec' and frame.get('completion_observer') is not None:
  try:from observer import Collector,VERSION
  except ImportError:from .observer import Collector,VERSION
  if frame['completion_observer']!=VERSION:raise ValueError('Unsupported completion observer')
  observer=Collector('/work')
  os.environ.update(SRN_COMPLETION_OBSERVER_ENDPOINT=observer.endpoint,OTEL_BLRP_SCHEDULE_DELAY='100',OTEL_METRIC_EXPORT_INTERVAL='1000',NO_PROXY=','.join(filter(None,[os.environ.get('NO_PROXY',''),'127.0.0.1'])))
 argv=[sys.executable,'-I','-B','/runtime/bootstrap.py','child',mode,proxy,'fixture' if synthetic else 'live']
 save_progress('/work','child_start_requested')
 _child_start_requested=True
 try:p=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,preexec_fn=limits)
 except BaseException:
  if observer:observer.close()
  raise
 save_progress('/work','child_started')
 # The verified complete file payload is forwarded only through the monitored child pipe.
 session=PreflightSession('preflight' if mode.startswith('fixture_preflight') else mode) if mode in ['quota','preflight','fixture_preflight','fixture_preflight_error'] else None
 if session:
  # Fixed read-only RPC sequence; no turn, thread, purchase or credit method.
  payload=(json.dumps(session.initial())+'\n').encode()
 result=monitor_observed(p,payload,session,mode,auth,deadline,observer=observer,cancelled=lambda:_stop_requested,publish=lambda value:save_atomic('/work','EXECUTION_IO.json',value))
 save_progress('/work','child_reaped')
 out,err=result['out'],result['err'];timed=result['timed_out'];protocol_error=result['protocol_error']
 masks=redaction_credentials(auth,home)
 after=resource.getrusage(resource.RUSAGE_CHILDREN);ok=session is not None and session.done and protocol_error is None
 r=dict(returncode=0 if ok else (p.returncode or (3 if protocol_error else 0)),CLI_returncode=p.returncode,timed_out=timed,cancelled=result['cancelled'],receipt_policy='deadline-finalization-v1',CPU_seconds=time.process_time()+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.monotonic()-start,synthetic=synthetic)
 r['execution_io']=result['execution_io']
 if session:r.update(session.summary())
 if protocol_error:r['protocol_error']=protocol_error|dict(message=redact(protocol_error['message'],masks))
 save_process('/work',r)
 save_progress('/work','process_receipt_written')
 (Path('/work')/'events.jsonl').write_text(redact(out.decode(errors='replace'),masks));(Path('/work')/'stderr.log').write_text(redact(err.decode(errors='replace'),masks))
 print(json.dumps(r))
 if r['returncode'] or timed or result['cancelled']:raise SystemExit(3)
if __name__=='__main__':startup_guard(main)
