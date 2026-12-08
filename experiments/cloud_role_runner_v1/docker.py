"""Fresh internal network, trusted CONNECT relay and nonroot per-role container."""
import math,errno,base64,fcntl,json,os,re,selectors,shutil,signal,socket,subprocess,time,uuid
from pathlib import Path
from .contract import ROOT,sha,save,redact,FIXTURE_MODES,PROGRESS_PHASES
from .timing import OperationClock,SETUP_SECONDS
SOCKETS=['/var/run/docker.sock','/run/codex-docker/docker.sock']
IMAGE=re.compile(r'sha256:[a-f0-9]{64}')

def capture_streams(out,stdout,stderr,auth):
 """Private sanitized launch streams survive missing wrapper receipts."""
 for name,value in [('LAUNCH_STDOUT.log',stdout),('LAUNCH_STDERR.log',stderr)]:
  text=value.decode(errors='replace') if isinstance(value,bytes) else str(value)
  text=redact(text,auth)
  text=re.sub(r'(https?://)[^\s/@]+(?::[^\s/@]*)?@',r'\1[REDACTED]@',text)
  path=Path(out)/name
  with path.open('w') as stream:
   path.chmod(0o600);stream.write(text)

def frame(value):
 b=json.dumps(value,separators=(',',':')).encode()
 if len(b)>131072:raise ValueError('Private input frame too large')
 return len(b).to_bytes(4,'big')+b

def validate_mode(runtime,mode):
 if runtime.get('synthetic') and mode not in FIXTURE_MODES:raise ValueError('Synthetic runtime cannot make live calls')

def command(docker,image,job,kind,name,network,proxy_ip=None,cpu_limit=None):
 if kind not in ['role','proxy'] or not IMAGE.fullmatch(image):raise ValueError('Immutable reviewed role runtime required')
 job=Path(job)
 if ',' in str(job):raise ValueError('Unsupported mount path')
 argv=[*docker,'create','--name',name,'--pull=never','--interactive','--read-only','--cap-drop=ALL','--user=65534:65534','--security-opt=no-new-privileges:true','--pids-limit=32','--memory=2g','--memory-swap=2g','--cpus=1','--ulimit=cpu='+str(cpu_limit or (60 if kind=='role' else 30))+':'+str(cpu_limit or (60 if kind=='role' else 30)),'--ipc=none','--network='+network,'--tmpfs=/tmp:rw,noexec,nosuid,size=64m,mode=1777','--tmpfs=/run/private:rw,noexec,nosuid,size=4m,mode=0700,uid=65534,gid=65534','--workdir=/work']
 if kind=='role':argv+=['--dns=127.0.0.1']
 for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','http_proxy','https_proxy','all_proxy','no_proxy']:argv+=['--env',key+'=']
 for src,dst,ro in [(job/'source','/runtime',True),(job/'request','/request',True),(job/('output' if kind=='role' else 'relay'),'/work',False)]:
  argv+=['--mount',f'type=bind,src={src},dst={dst}'+(',readonly' if ro else '')]
 for name in ['requirements.toml','managed_config.toml']:
  if (job/'source'/name).is_file():argv+=['--mount',f'type=bind,src={job / "source" / name},dst=/etc/codex/{name},readonly']
 return argv+[image,'python','-I','-B','/runtime/'+('bootstrap.py' if kind=='role' else 'proxy.py')]

def verify(configuration,argv,kind,image,network,job,cpu_limit=None):
 c,h=configuration['Config'],configuration['HostConfig']
 if configuration['Image']!=image or c['Image']!=image or c['User']!='65534:65534' or c.get('Entrypoint') or c['Cmd']!=argv[-4:]:raise ValueError('CLI command/image/user changed')
 wanted=dict(ReadonlyRootfs=True,NetworkMode=network,Privileged=False,PidsLimit=32,Memory=2147483648,MemorySwap=2147483648,NanoCpus=1000000000,PidMode='',IpcMode='none',SecurityOpt=['no-new-privileges:true'],Ulimits=[dict(Name='cpu',Soft=cpu_limit or (60 if kind=='role' else 30),Hard=cpu_limit or (60 if kind=='role' else 30))])
 if any(h.get(k)!=v for k,v in wanted.items()) or set(h.get('CapDrop') or [])!={'ALL'} or h.get('CapAdd'):raise ValueError('Container restrictions changed')
 expected_tmp={'/tmp':'rw,noexec,nosuid,size=64m,mode=1777','/run/private':'rw,noexec,nosuid,size=4m,mode=0700,uid=65534,gid=65534'}
 if h.get('Tmpfs')!=expected_tmp or (kind=='role' and h.get('Dns')!=['127.0.0.1']):raise ValueError('Temporary filesystem or DNS policy changed')
 expected={'/runtime':(str(job/'source'),False),'/request':(str(job/'request'),False),'/work':(str(job/('output' if kind=='role' else 'relay')),True)}
 mounts=[m for m in configuration['Mounts'] if m['Type']!='tmpfs']
 for name in ['requirements.toml','managed_config.toml']:
  if (job/'source'/name).is_file():expected['/etc/codex/'+name]=(str(job/'source'/name),False)
 if len(mounts)!=len(expected) or {m['Destination'] for m in mounts}!=set(expected):raise ValueError('Unexpected role mount')
 for m in mounts:
  if m['Type']!='bind' or (m['Source'],m['RW'])!=expected[m['Destination']]:raise ValueError('Mount permission changed')
 if kind=='role' and set(configuration['NetworkSettings']['Networks'])!={network}:raise ValueError('Role has extra network')



def stage_runtime_source(source,destination,expected_codex):
 """Share a pinned read-only CLI inode, avoiding a full binary copy per read."""
 def copy(src,dst):
  src=Path(src)
  if src.name=='codex':
   if src.is_symlink() or src.stat().st_mode&0o222 or sha(src)!=expected_codex:raise ValueError('CLI snapshot must be pinned and read-only')
   try:os.link(src,dst)
   except OSError as error:
    if error.errno!=errno.EXDEV:raise
    shutil.copy2(src,dst)
  else:shutil.copy2(src,dst)
  return str(dst)
 shutil.copytree(source,destination,copy_function=copy)
 # A private host umask must not make the trusted nonroot snapshot unreadable.
 # CLI hardlinks retain their original pinned mode; never chmod that inode.
 for path in [Path(destination),*Path(destination).rglob('*')]:
  if path.is_symlink():raise ValueError('Symlink in trusted runtime snapshot')
  if path.is_dir():path.chmod(0o755)
  elif path.name!='codex':path.chmod(0o444)


def harvest_output(job,receipt,auth):
 """Retain all available evidence even when one final receipt is absent."""
 output=Path(job)/'output';receipt.setdefault('CPU_seconds',None);errors=[]
 progress=output/'EXECUTION_PROGRESS.json'
 if progress.is_symlink():receipt['progress_status']='invalid'
 elif progress.exists():
  try:
   v=json.loads(progress.read_text())
   if not isinstance(v,dict):raise ValueError('Invalid progress record')
   if v.get('version')!='role-progress-v1' or v.get('phase') not in PROGRESS_PHASES or type(v.get('pid')) is not int or type(v.get('monotonic')) not in [int,float] or not math.isfinite(v['monotonic']):raise ValueError('Invalid progress record')
   receipt['execution_progress']={k:v[k] for k in ['version','phase','pid','monotonic']}
   receipt['progress_notice']='Diagnostic stage only; not usage, CPU measurement or isolation proof'
  except (OSError,ValueError,TypeError):receipt['progress_status']='invalid'
 trace=output/'EXECUTION_IO.json'
 if trace.exists() and not trace.is_symlink():
  try:
   from .execution_trace import safe_snapshot
   receipt['execution_io']=safe_snapshot(json.loads(trace.read_text()));receipt['execution_io_status']='available'
  except (OSError,ValueError,TypeError):receipt['execution_io_status']='invalid'
 boundary=output/'SERVICE_BOUNDARY.json'
 if boundary.is_file() and not boundary.is_symlink():
  try:
   from .observer import safe_summary
   receipt['service_boundary']=safe_summary(json.loads(boundary.read_text()));receipt['service_boundary_status']='available'
  except (OSError,ValueError,TypeError):receipt['service_boundary_status']='invalid'
 process=None
 try:
  process=json.loads((output/'PROCESS.json').read_text())
  if not isinstance(process,dict):raise ValueError('Process receipt must be an object')
  cpu=process.get('CPU_seconds')
  if cpu is not None and (type(cpu) not in [int,float] or not math.isfinite(cpu) or cpu<0):raise ValueError('Invalid measured CPU')
  receipt.update(process=process,CPU_seconds=cpu,receipt_status='process_available')
  receipt['timed_out']=bool(receipt.get('timed_out') or process.get('timed_out'))
  receipt['cancelled']=bool(receipt.get('cancelled') or process.get('cancelled'))
 except (OSError,ValueError,TypeError):
  process=None;receipt['CPU_seconds']=None
  receipt['receipt_status']='missing_process' if not (output/'PROCESS.json').exists() else 'invalid_process'
  errors.append('PROCESS.json unavailable or invalid; CPU usage remains unknown')
 try:
  proof=json.loads((output/'ISOLATION.json').read_text())
  if not isinstance(proof,dict):raise ValueError('Isolation receipt must be an object')
  receipt['isolation']=proof
 except (OSError,ValueError,TypeError):errors.append('ISOLATION.json unavailable or invalid; actual isolation remains unverified')
 for filename,key in [('events.jsonl','stdout'),('stderr.log','stderr')]:
  path=output/filename
  if path.is_file():
   try:receipt[key]=redact(path.read_text(),auth)
   except OSError:errors.append(filename+' unavailable; retain independent process/isolation receipts')
 receipt['receipt_errors']=errors
 return process

def harvest_relay(path,receipt):
 """A broken independent relay receipt must not erase known host evidence."""
 receipt['relay_CPU_seconds']=None
 try:
  value=json.loads(Path(path).read_text());cpu=value['CPU_seconds']
  if type(cpu) not in [int,float] or not math.isfinite(cpu) or cpu<0:raise ValueError('Invalid relay CPU')
  receipt.update(relay_CPU_seconds=cpu,relay_receipt_status='available')
  telemetry=value.get('transport')
  if isinstance(telemetry,dict) and telemetry.get('version')=='relay-transport-v1':
   outcomes={'active','deadline','client_eof','upstream_eof','connect_error','request_rejected','io_timeout','io_error'}
   entries=[]
   for item in telemetry.get('connections',[]) if isinstance(telemetry.get('connections'),list) else []:
    if not isinstance(item,dict) or item.get('outcome') not in outcomes:continue
    clean={'outcome':item['outcome'],'complete':item.get('complete') is True}
    for key in ['wall_seconds','connection_wall_seconds','upstream_bytes','downstream_bytes','last_upload_seconds','last_download_seconds']:
     n=item.get(key)
     if type(n) in [int,float] and math.isfinite(n) and n>=0:clean[key]=n
    entries.append(clean)
   receipt['relay_transport']=dict(version='relay-transport-v1',connections=entries,payloads_recorded=False)
 except (OSError,ValueError,KeyError,TypeError):
  receipt.update(passed=False,relay_receipt_status='invalid' if Path(path).exists() else 'missing')
  receipt.setdefault('receipt_errors',[]).append('Relay CPU unavailable; preserve known role CPU and hold unknown component')
 return receipt


def finalize_host(out,receipt,calls,lock):
 try:
  harvest_relay(Path(out)/'stage/relay/PROXY_USAGE.json',receipt)
  # Independent host observations survive malformed relay JSON.
  target=Path(out)/'RECEIPT.json';tmp=Path(out)/'.RECEIPT.pending'
  save(tmp,{k:v for k,v in receipt.items() if k not in ['stdout','stderr']});os.replace(tmp,target)
  save(Path(out)/'DOCKER_COMMANDS.json',calls)
 finally:lock.close()


def launch(runtime,out,mode,schema,auth=b'{}',prompt='',timeout=300,cancel_check=None,cpu_seconds=None,setup_timeout=SETUP_SECONDS,campaign_timeout=None):
 clock=OperationClock(timeout,setup_timeout,campaign_timeout)
 out=Path(out).absolute()
 if out.exists() or out.is_symlink() or any(p.is_symlink() for p in out.parents):raise ValueError('New canonical attempt path required; no retry')
 validate_mode(runtime,mode)
 if mode=='exec' and runtime.get('prompt_transport')!='readonly-prompt-file-v1':raise ValueError('Readonly prompt-file role runtime required; prepare a new pinned runtime')
 cpu_limit=None if cpu_seconds is None else int(cpu_seconds)//4
 if cpu_limit is not None and cpu_limit<1:raise ValueError('CPU allocation too small')
 from .runtime import validate_snapshot
 validate_snapshot(runtime)
 if runtime.get('proxy_environment_sha')!=proxy_environment_sha():raise ValueError('Managed proxy environment changed; prepare a new runtime for review')
 out.mkdir(parents=True,mode=0o700);out=out.resolve();job=out/'stage';job.mkdir(mode=0o755)
 capture_streams(out,b'',b'',auth)
 stage_runtime_source(runtime['source'],job/'source',runtime['source_hashes'].get('codex'));(job/'request').mkdir();save(job/'request/schema.json',schema)
 prompt_file=job/'request/prompt.txt';prompt_file.write_bytes(prompt.encode());prompt_file.chmod(0o444)
 for p in [job,job/'source',job/'request']:p.chmod(0o755)
 for name in ['output','relay']:(job/name).mkdir(mode=0o777);(job/name).chmod(0o777)
 docker=[shutil.which('docker') or 'docker','--host=unix://'+runtime['socket']];env={k:os.environ[k] for k in ['PATH','HOME','LANG','DOCKER_CONFIG'] if k in os.environ}
 tag='srn-role-'+uuid.uuid4().hex;net=tag+'-net';role=tag+'-agent';relay=tag+'-relay';calls=[];relay_process=None;start=clock.started;phase='setup'
 receipt=dict(passed=False,mode=mode,parent_agent_isolation_certified=False,live_usage_verified=False,role_start_requested=False,timing_contract=dict(setup_seconds=setup_timeout,execution_seconds=timeout,outer_seconds=timeout if campaign_timeout is None else campaign_timeout))
 marker=Path(runtime['directory'])/'UNRESOLVED_CLEANUP.json'
 if marker.exists():raise RuntimeError('Prior role resources require cleanup adjudication')
 lock=(Path(runtime['directory'])/'worker.lock').open('a+')
 def call(args,cap=60,check=True,cleanup=False):
  if not cleanup:
   if cancel_check and cancel_check():raise TimeoutError('Call cancelled during '+phase)
   cap=clock.setup_remaining(cap) if phase=='setup' else clock.execution_remaining(cap)
  began=time.monotonic();entry=dict(command=args,timeout=cap,phase='cleanup' if cleanup else phase,started_after_seconds=began-start);calls.append(entry)
  try:r=subprocess.run(args,env=env,capture_output=True,timeout=cap,close_fds=True)
  except subprocess.TimeoutExpired:entry['timed_out']=True;raise
  finally:entry['wall_seconds']=time.monotonic()-began
  # Never persist inspect environments, stdin, authentication or proxy URLs.
  entry['returncode']=r.returncode
  if check and r.returncode:raise RuntimeError('Docker lifecycle command failed: '+args[len(docker)])
  return r
 try:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  call([*docker,'network','create','--internal','--driver','bridge',net])
  nc=json.loads(call([*docker,'network','inspect',net]).stdout)[0]
  if nc['Internal'] is not True or nc['Driver']!='bridge':raise ValueError('Internal network not enforced')
  pc=command(docker,runtime['image'],job,'proxy',relay,'bridge',cpu_limit=cpu_limit);call(pc)
  relay_args=[*docker,'start','--attach','--interactive',relay];relay_began=time.monotonic()
  relay_entry=dict(command=relay_args,phase='setup',started_after_seconds=relay_began-start);calls.append(relay_entry)
  relay_process=subprocess.Popen(relay_args,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
  proxy_url=upstream();address=None
  if proxy_url and mode not in FIXTURE_MODES:
   from urllib.parse import urlsplit
   u=urlsplit(proxy_url);address=socket.getaddrinfo(u.hostname,u.port or (443 if u.scheme=='https' else 80),socket.AF_INET,socket.SOCK_STREAM)[0][4][0]
  relay_process.stdin.write(frame(dict(synthetic=mode in FIXTURE_MODES,upstream=proxy_url,upstream_connect_host=address,deadline_monotonic=min(clock.total_deadline,clock.setup_deadline+clock.execution_seconds))));relay_process.stdin.flush()
  selector=selectors.DefaultSelector();selector.register(relay_process.stdout,selectors.EVENT_READ)
  try:
   relay_entry['timeout']=clock.setup_remaining(10)
   if not selector.select(relay_entry['timeout']):raise TimeoutError('Restricted relay did not start')
   ready=json.loads(relay_process.stdout.readline())
  finally:selector.close();relay_entry['wall_seconds']=time.monotonic()-relay_began
  if ready.get('ready') is not True:raise RuntimeError('Restricted relay startup failed')
  call([*docker,'network','connect',net,relay])
  conf=json.loads(call([*docker,'inspect',relay]).stdout)[0];verify(conf,pc,'proxy',runtime['image'],'bridge',job,cpu_limit)
  if set(conf['NetworkSettings']['Networks'])!={'bridge',net}:raise ValueError('Unexpected relay network')
  ip=conf['NetworkSettings']['Networks'][net]['IPAddress']
  if not re.fullmatch(r'\d+\.\d+\.\d+\.\d+',ip):raise ValueError('Internal relay address absent')
  rc=command(docker,runtime['image'],job,'role',role,net,ip,cpu_limit);call(rc)
  conf=json.loads(call([*docker,'inspect',role]).stdout)[0];verify(conf,rc,'role',runtime['image'],net,job,cpu_limit)
  if cancel_check and cancel_check():raise TimeoutError('Call cancelled during setup; no role start requested')
  clock.begin_execution();phase='execution';receipt['setup_wall_seconds']=clock.execution_started-start
  value=dict(mode=mode,proxy=ip,auth=base64.b64encode(auth).decode() if mode not in FIXTURE_MODES else '',no_proxy=os.environ.get('NO_PROXY',os.environ.get('no_proxy','')),cpu_seconds=min(cpu_limit or 60,60 if mode=='exec' else 10),wall_seconds=clock.execution_remaining(),execution_deadline_monotonic=clock.execution_deadline,prompt_bytes=len(prompt.encode()),prompt_sha256=sha(prompt_file))
  if mode=='exec' and runtime.get('completion_observer'):value['completion_observer']=runtime['completion_observer']
  role_args=[*docker,'start','--attach','--interactive',role];role_began=time.monotonic()
  role_entry=dict(command=role_args,phase='execution',started_after_seconds=role_began-start,timeout=value['wall_seconds']);calls.append(role_entry);receipt['role_start_requested']=True
  proc=subprocess.Popen(role_args,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
  timed=False;cancelled=False;first=True;stdout=b'';stderr=b''
  try:
   while True:
    try:left=clock.execution_remaining()
    except TimeoutError:timed=True;break
    if cancel_check and cancel_check():cancelled=True;break
    try:stdout,stderr=proc.communicate(frame(value) if first else None,timeout=min(.5,left));break
    except subprocess.TimeoutExpired:first=False
   if timed or cancelled:
    # Give the trusted wrapper a chance to stop/reap its child and publish
    # receipts. Docker retains its hard-kill fallback if the wrapper is stuck.
    receipt['termination_policy']='cooperative-then-hard-v1'
    call([*docker,'stop','--signal','SIGTERM','--time','5',role],cap=8,check=False,cleanup=True)
    try:stdout,stderr=proc.communicate(timeout=3)
    except subprocess.TimeoutExpired:
     call([*docker,'kill',role],check=False,cleanup=True);proc.kill();stdout,stderr=proc.communicate(timeout=3)
  finally:
   if proc.poll() is None:
    proc.kill();stdout,stderr=proc.communicate(timeout=3)
   capture_streams(out,stdout,stderr,auth)
   role_entry.update(wall_seconds=time.monotonic()-role_began,returncode=proc.returncode,timed_out=timed,cancelled=cancelled)
  receipt.update(returncode=proc.returncode,timed_out=timed,cancelled=cancelled,effective_configuration_verified=True,image=runtime['image'])
  process=harvest_output(job,receipt,auth)
  if process is None:
   raise RuntimeError(('Execution deadline reached; ' if receipt.get('timed_out') else '')+'final process receipt unavailable; actual usage/CPU remains held')
  if process.get('no_model_started') is True:
   receipt.update(startup_rejected=True,no_model_started=True)
   raise RuntimeError('Startup rejected before model dispatch: '+process.get('reason','unknown startup error'))
  proof=receipt.get('isolation') or {}
  if process['returncode'] or process.get('timed_out') or process.get('cancelled') or proof.get('passed') is not True:raise RuntimeError('CLI, resource guard or actual role restrictions failed')
  receipt.update(passed=not timed and not cancelled)
 except Exception as e:receipt.update(error_type=type(e).__name__,reason=str(e),returncode=receipt.get('returncode',1),failure_stage=phase)
 finally:
  cleanup_start=time.monotonic();receipt.setdefault('setup_wall_seconds',(clock.execution_started or cleanup_start)-start)
  receipt['execution_wall_seconds']=0 if clock.execution_started is None else cleanup_start-clock.execution_started
  try:call([*docker,'stop','--time','2',relay],cap=10,check=False,cleanup=True)
  except Exception:pass
  if relay_process:
   try:relay_process.communicate(timeout=5)
   except subprocess.TimeoutExpired:relay_process.kill();relay_process.wait(timeout=3)
   relay_entry.setdefault('wall_seconds',time.monotonic()-relay_began);relay_entry['returncode']=relay_process.returncode
  for entry in calls:
   entry.setdefault('wall_seconds',time.monotonic()-start-entry['started_after_seconds'])
  removed=[]
  for name in [role,relay]:
   try:
    r=call([*docker,'rm','--force',name],check=False,cleanup=True);removed.append(r.returncode==0 or b'No such container' in r.stderr)
   except Exception:removed.append(False)
  try:
   r=call([*docker,'network','rm',net],check=False,cleanup=True);removed.append(r.returncode==0 or b'not found' in r.stderr)
  except Exception:removed.append(False)
  receipt['resources_removed']=all(removed)
  if not all(removed):
   receipt['passed']=False
   try:save(marker,dict(network=net,containers=[role,relay]))
   except OSError:receipt.setdefault('receipt_errors',[]).append('Cleanup marker could not be saved; cleanup remains unverified')
  receipt['wall_seconds']=time.monotonic()-start
  receipt['cleanup_wall_seconds']=time.monotonic()-cleanup_start
  finalize_host(out,receipt,calls,lock)
 return receipt

def upstream():
 from urllib.parse import urlsplit
 value=next((os.environ.get(k) for k in ['HTTPS_PROXY','https_proxy','HTTP_PROXY','http_proxy','ALL_PROXY','all_proxy'] if os.environ.get(k)),None)
 if value and urlsplit(value).scheme not in ['http','https']:raise ValueError('Unsupported managed proxy; no direct fallback')
 return value
def proxy_environment_sha():
 import hashlib
 return hashlib.sha256(json.dumps({k:os.environ.get(k) for k in ['HTTPS_PROXY','https_proxy','HTTP_PROXY','http_proxy','ALL_PROXY','all_proxy','NO_PROXY','no_proxy']},sort_keys=True).encode()).hexdigest()
