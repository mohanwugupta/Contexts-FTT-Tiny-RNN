"""Trusted PID1: independent wait4 CPU receipts, signed outside experiment code."""
import ctypes,hashlib,hmac,json,os,signal,subprocess,sys,time,resource,io,tarfile,base64,stat
from pathlib import Path

def log_chunk(path,offset):
 # Experiment-controlled files must never redirect the supervisor to secrets.
 try:
  fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
  with os.fdopen(fd,'rb') as stream:
   metadata=os.fstat(stream.fileno())
   if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink!=1:return b''
   stream.seek(offset);return stream.read(16384)
 except OSError:return b''

def main():
 os.nice(10)
 key=os.environ.pop('OPEN_RECEIPT_KEY').encode();nonce=os.environ.pop('OPEN_NONCE')
 ctypes.CDLL(None).prctl(4,0,0,0,0) # child cannot read supervisor memory/environ
 request=json.loads(Path('/request/REQUEST.json').read_text());cap=request['cpu_seconds'];wall=request['wall_seconds']
 env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/tmp',TMPDIR='/tmp',LANG='C.UTF-8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/mpl')
 def limits():
  resource.setrlimit(resource.RLIMIT_CPU,(cap,cap));resource.setrlimit(resource.RLIMIT_FSIZE,(64*1024**2,64*1024**2));resource.setrlimit(resource.RLIMIT_NOFILE,(64,64));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 def terminate(pid):
  try:os.kill(pid,signal.SIGKILL)
  except ProcessLookupError:pass
  return os.wait4(pid,0)
 offsets={'STDOUT.log':0,'STDERR.log':0}
 def emit_logs():
  for name,offset in offsets.items():
   path=Path('/output')/name
   chunk=log_chunk(path,offset)
   if chunk:
    print('LIVE_LOG '+name+' '+str(offset)+' '+base64.b64encode(chunk).decode('ascii'),flush=True);offsets[name]+=len(chunk)
 began=time.monotonic();parent_cpu=time.process_time();expired=False;cancelled=False
 with open('/output/STDOUT.log','wb') as stdout,open('/output/STDERR.log','wb') as stderr:
  child=subprocess.Popen([sys.executable,'-I','-B','/runtime/child.py'],stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,env=env,preexec_fn=limits,start_new_session=True)
  while True:
   emit_logs()
   pid,status,usage=os.wait4(child.pid,os.WNOHANG)
   if pid:break
   if Path('/control/CANCEL.json').exists():
    cancelled=True;pid,status,usage=terminate(child.pid);break
   if time.monotonic()-began>=wall:
    expired=True;pid,status,usage=terminate(child.pid);break
   time.sleep(.02)
  child.returncode=os.waitstatus_to_exitcode(status)
 for _ in range(8192):
  before=sum(offsets.values());emit_logs()
  if sum(offsets.values())==before:break
 artifact_error=None;buffer=io.BytesIO();count=0;size=0
 try:
  with tarfile.open(fileobj=buffer,mode='w') as archive:
   for path in Path('/output').rglob('*'):
    if path.is_symlink() or not (path.is_file() or path.is_dir()):raise ValueError('Unsafe artifact type')
    if path.is_file():
     count+=1;size+=path.stat().st_size
     if path.stat().st_nlink!=1 or count>4096 or size>64*1024**2:raise ValueError('Artifact bounds/link violation')
    archive.add(path,arcname=str(path.relative_to('/output')),recursive=False)
 except Exception as error:
  artifact_error=str(error);buffer=io.BytesIO()
 payload=buffer.getvalue()
 sys.stdout.buffer.write(('ARTIFACTS_BYTES '+str(len(payload))+'\n').encode());sys.stdout.buffer.write(payload);sys.stdout.buffer.flush()
 receipt=dict(artifact_error=artifact_error,nonce=nonce,returncode=child.returncode,timed_out=expired,cancelled=cancelled,cpu_seconds=usage.ru_utime+usage.ru_stime+time.process_time()-parent_cpu,wall_seconds=time.monotonic()-began,max_RSS_kib=usage.ru_maxrss,optimizer_updates=None,optimizer_update_accounting='unverified for open code; CPU/wall are enforced',supervisor='wait4-v1')
 data=json.dumps(receipt,sort_keys=True,separators=(',',':'));mac=hmac.new(key,data.encode(),hashlib.sha256).hexdigest()
 print(json.dumps(dict(receipt=receipt,mac=mac)),flush=True)
if __name__=='__main__':main()
