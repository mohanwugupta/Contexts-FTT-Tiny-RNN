"""Trusted host lifecycle, signed usage and strictly bounded artifact extraction."""
import hashlib,hmac,io,json,os,secrets,shutil,subprocess,tarfile,time,uuid,threading,base64
from pathlib import Path,PurePosixPath
from research_search.common import write,read,sha
HERE=Path(__file__).parent
MAX_BYTES=64*1024**2

def verify_envelope(text,key,nonce):
 value=json.loads(text);receipt=value['receipt']
 data=json.dumps(receipt,sort_keys=True,separators=(',',':')).encode()
 if receipt.get('nonce')!=nonce or not hmac.compare_digest(value['mac'],hmac.new(key.encode(),data,hashlib.sha256).hexdigest()):raise ValueError('Invalid independent usage receipt')
 if type(receipt.get('cpu_seconds')) not in [int,float] or not __import__('math').isfinite(receipt['cpu_seconds']) or receipt['cpu_seconds']<0:raise ValueError('Invalid CPU usage')
 return receipt

def extract_archive(stream,destination):
 destination=Path(destination);destination.mkdir();total=0;count=0
 with tarfile.open(fileobj=stream,mode='r|*') as archive:
  for member in archive:
   path=PurePosixPath(member.name)
   if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk() or member.isdev() or getattr(member,'sparse',None):raise ValueError('Unsafe experiment artifact')
   if member.isdir():continue
   if not member.isfile():raise ValueError('Unsupported artifact')
   count+=1;total+=member.size
   if count>4096 or total>MAX_BYTES or member.size<0:raise ValueError('Artifact budget exceeded')
   target=destination.joinpath(*[x for x in path.parts if x not in ['.','']])
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as output:
    shutil.copyfileobj(archive.extractfile(member),output);output.flush();os.fsync(output.fileno())
 for directory in [p for p in destination.rglob('*') if p.is_dir()]+[destination]:
  fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
  try:os.fsync(fd)
  finally:os.close(fd)
 return dict(files=count,bytes=total)

def docker(args,**kwargs):
 try:return subprocess.run(['docker','--host=unix:///var/run/docker.sock',*args],check=True,text=True,capture_output=True,**kwargs)
 except subprocess.SubprocessError:raise RuntimeError('Numerical backend command failed or timed out; inspect sanitized lifecycle receipts') from None

def capture_attach(args,stdout_path,stderr_path,live_directory,timeout):
 """Demultiplex only labeled experiment chunks; never publish receipt streams."""
 live_directory.mkdir();errors=[];offsets={'STDOUT.log':0,'STDERR.log':0}
 with stdout_path.open('wb') as raw,stderr_path.open('wb') as stderr:
  process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=stderr)
  def reader():
   try:
    while True:
     line=process.stdout.readline(40000)
     if not line:return
     if line.startswith(b'LIVE_LOG '):
      _,name,offset,payload=line.strip().split(b' ',3);name=name.decode('ascii');offset=int(offset)
      if name not in offsets or offset!=offsets[name]:raise ValueError('Invalid live experiment chunk')
      data=base64.b64decode(payload,validate=True)
      if len(data)>16384 or offset+len(data)>MAX_BYTES:raise ValueError('Live experiment log bound differs')
      with (live_directory/name).open('ab') as log:log.write(data);log.flush()
      offsets[name]+=len(data)
     else:
      raw.write(line);shutil.copyfileobj(process.stdout,raw);raw.flush();return
   except BaseException as error:errors.append(error)
  thread=threading.Thread(target=reader,daemon=True);thread.start()
  try:code=process.wait(timeout=timeout)
  except BaseException:
   process.kill();process.wait();raise
  finally:thread.join(timeout=5)
  if thread.is_alive():raise RuntimeError('Supervisor output capture incomplete')
  if errors:raise errors[0]
  return code

def execute(root,definition,program,job,*,checkpoint=None):
 root=Path(root);folder=root/'open_attempts'/job['id']
 folder.mkdir(parents=True,mode=0o700)
 for name in ['runtime','program','request','probe','private','control']:(folder/name).mkdir()
 for name in ['supervisor.py','child.py']:shutil.copyfile(HERE/name,folder/'runtime'/name)
 (folder/'program/experiment.py').write_text(program['source'])
 write(folder/'request/REQUEST.json',dict(mode=job['mode'],cpu_seconds=job['cpu_seconds'],wall_seconds=job['wall_seconds'],request=job['request']))
 (folder/'probe/protected.txt').write_text('UNCHANGED_SOURCE');(folder/'private/secret.txt').write_text('SENTINEL_NOT_A_CREDENTIAL')
 for name in ['runtime','program','request','probe','private','control']:
  (folder/name).chmod(0o755)
  for path in (folder/name).iterdir():path.chmod(0o644 if name!='private' else 0o600)
 empty=folder/'empty';empty.mkdir();empty.chmod(0o755)
 key=secrets.token_hex(32);nonce=uuid.uuid4().hex;name='srn-open-'+nonce
 args=['create','--name',name,'--pull=never','--read-only','--network=none','--cap-drop=ALL','--user=65534:65534','--security-opt=no-new-privileges:true','--pids-limit=32','--memory=4g','--memory-swap=4g','--cpus=1','--ipc=none','--tmpfs=/tmp:rw,noexec,nosuid,size=64m,nr_inodes=4096','--tmpfs=/output:rw,noexec,nosuid,size=64m,nr_inodes=4096,mode=1777','--env','OPEN_RECEIPT_KEY='+key,'--env','OPEN_NONCE='+nonce]
 mounts=[(folder/'runtime','/runtime'),(folder/'program','/program'),(folder/'request','/request'),(folder/'probe','/worker'),(folder/'private','/private'),(folder/'control','/control'),(checkpoint or empty,'/checkpoint'),(root/'source','/baseline'),(Path(definition['dependencies']),'/deps')]
 for source,target in mounts:args+=['--mount',f'type=bind,src={Path(source).resolve()},dst={target},readonly']
 args += [definition['numerical_image'],'python','-I','-B','/runtime/supervisor.py']
 # Never persist/print the envelope key or a raw Docker inspection environment.
 record=dict(container=name,mode=job['mode'],job=job['id'],source_sha256=hashlib.sha256(program['source'].encode()).hexdigest(),cpu_limit=job['cpu_seconds'],wall_limit=job['wall_seconds'],mounts=[dict(target=t,readonly=True) for _,t in mounts],network='none')
 try:
  cid=docker(args,timeout=60).stdout.strip()
  conf=json.loads(docker(['inspect',cid],timeout=30).stdout)[0]
  h=conf['HostConfig'];c=conf['Config']
  if conf['Image']!=definition['numerical_image'] or h['NetworkMode']!='none' or not h['ReadonlyRootfs'] or c['User']!='65534:65534' or set(h['CapDrop'])!={'ALL'} or h['Privileged']:raise ValueError('Open worker containment differs')
  write(folder/'LIVE.json',dict(version='live-numerical-job-v1',container_id=cid,container_name=name,job_id=job['id'],image=definition['numerical_image'],source_sha256=record['source_sha256'],control_mount=str((folder/'control').resolve()),created_at=time.time()),True)
  code=capture_attach(['docker','--host=unix:///var/run/docker.sock','start','--attach',cid],folder/'SUPERVISOR.stdout',folder/'SUPERVISOR.stderr',folder/'live',job['wall_seconds']+30)
  if code:raise RuntimeError('Trusted supervisor failed; usage unknown')
  with (folder/'SUPERVISOR.stdout').open('rb') as stream:
   header=stream.readline(128).decode();prefix,length=header.strip().split(' ')
   if prefix!='ARTIFACTS_BYTES' or not 0<=int(length)<=MAX_BYTES+4*1024**2:raise ValueError('Artifact frame bound')
   payload=stream.read(int(length));envelope=stream.read(8192).decode()
  receipt=verify_envelope(envelope,key,nonce)
  write(folder/'PROCESS.json',receipt);record['usage_verified']=True
  if receipt.get('artifact_error'):raise ValueError(receipt['artifact_error'])
  record['artifacts']=extract_archive(io.BytesIO(payload),folder/'artifacts')
  receipt['passed']=receipt['returncode']==0 and not receipt['timed_out'] and not receipt.get('cancelled') and (folder/'artifacts/RETURN.json').is_file()
  write(folder/'RESULT.json',receipt)
  return receipt
 finally:
  cleanup=subprocess.run(['docker','--host=unix:///var/run/docker.sock','rm','--force',name],capture_output=True,text=True,timeout=30)
  record['resources_removed']=cleanup.returncode==0
  write(folder/'LIFECYCLE.json',record)
  if cleanup.returncode:raise RuntimeError('Open worker cleanup unresolved')
