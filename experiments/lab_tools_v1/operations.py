"""Host job operations; no arbitrary docker exec, kill, environment or private logs."""
import json,re,subprocess,time
from pathlib import Path
from research_search.common import read,sha
from experiments.cloud_open_research_v1 import records,engine
from . import api


def _identity(root,jid):
 job=api.job(root,jid);folder=Path(root).resolve()/'open_attempts'/jid
 if folder.is_symlink() or not folder.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Unsafe live job folder')
 p=folder/'LIVE.json'
 if p.is_symlink():raise ValueError('Unsafe live identity')
 if not p.exists():return job,folder,None
 value=read(p)
 if value.get('version')!='live-numerical-job-v1' or value.get('job_id')!=jid or not re.fullmatch('[0-9a-f]{64}',value.get('container_id','')) or not re.fullmatch('srn-open-[0-9a-f]{32}',value.get('container_name','')):raise ValueError('Invalid live identity')
 if (folder/'control').is_symlink() or value.get('control_mount')!=str((folder/'control').resolve()):raise ValueError('Control path identity changed')
 with api.database(root) as db:row=db.execute('select value from open_programs where id=?',(job['program'],)).fetchone()
 if row is None or engine.sha_source(json.loads(row[0])['source'])!=value['source_sha256']:raise ValueError('Live program identity differs')
 return job,folder,value


def _container(value):
 # The format returns only allowlisted fields, never Config.Env/receipt keys.
 fmt='{{json .Id}}\n{{json .Name}}\n{{json .Image}}\n{{json .State.Status}}\n{{json .Mounts}}'
 result=subprocess.run(['docker','--host=unix:///var/run/docker.sock','inspect','--format',fmt,value['container_id']],capture_output=True,text=True,timeout=15)
 if result.returncode:return None
 lines=result.stdout.splitlines()
 if len(lines)!=5:raise ValueError('Unexpected live identity response')
 cid,name,image,status,mounts=[json.loads(x) for x in lines]
 if cid!=value['container_id'] or name!='/'+value['container_name'] or image!=value['image'] or not any(m.get('Destination')=='/control' and m.get('Source')==value['control_mount'] and m.get('RW') is False for m in mounts):raise ValueError('Live container identity/mount differs')
 return dict(state=status,container_id=cid)


def inspect(root,jid):
 job,folder,value=_identity(root,jid);terminal=job['status'] not in ['running','unknown']
 lifecycle=read(folder/'LIFECYCLE.json') if (folder/'LIFECYCLE.json').exists() else {}
 return dict(job_id=jid,status=job['status'],terminal=terminal,live=_container(value) if value and not terminal else None,live_protocol_available=value is not None,cancellation_requested=(folder/'control/CANCEL.json').exists(),receipt_available=(folder/'PROCESS.json').exists(),cleanup_verified=lifecycle.get('resources_removed'),CPU_seconds=(job.get('result') or {}).get('CPU_seconds'),drained=terminal and lifecycle.get('resources_removed') is True)


def logs(root,jid,offset=0,length=64000):
 job,folder,value=_identity(root,jid)
 if job['status']!='running' or (folder/'ARTIFACTS.json').exists():
  if isinstance(offset,dict):
   streams={}
   for name in ['STDOUT.log','STDERR.log']:
    page=api.logs(root,jid,offset.get(name,0),length)
    if name in page['streams']:streams[name]=page['streams'][name]
   return dict(job_id=jid,streams=streams,final=True)
  return dict(api.logs(root,jid,offset,length),final=True)
 if value is None:return dict(job_id=jid,streams={},final=False,missing=['This source has no live log protocol'])
 state=_container(value)
 if state is None or state['state'] not in ['running','exited']:return dict(job_id=jid,streams={},final=False,missing=['Worker not yet available'])
 streams={};missing=[]
 for name in ['STDOUT.log','STDERR.log']:
  path=folder/'live'/name
  if path.is_symlink() or not path.resolve().is_relative_to(folder/'live'):raise ValueError('Unsafe live experiment log')
  if not path.exists():missing.append(name);continue
  begin=offset.get(name,0) if isinstance(offset,dict) else offset
  if type(begin) is not int or begin<0 or type(length) is not int or length<=0:raise ValueError('Valid byte window required')
  with path.open('rb') as stream:stream.seek(begin);raw=stream.read(length)
  streams[name]=dict(content=raw.decode('utf-8',errors='replace'),offset=begin,next_offset=begin+len(raw),bytes=path.stat().st_size,final=False,provenance='Supervisor-forwarded untrusted experiment output; final artifact hash pending')
 return dict(job_id=jid,streams=streams,missing=missing,final=False,notice='Experiment logs only; supervisor/auth/private streams are never exposed')


def cancel(root,jid,reason):
 if not isinstance(reason,str) or not reason.strip():raise ValueError('Cancellation reason required')
 job,folder,value=_identity(root,jid)
 p=folder/'control/CANCEL.json'
 if p.exists():
  request=records.unseal(p)
  if value is None or request.get('job_id')!=jid or request.get('container_id')!=value['container_id']:raise ValueError('Cancellation request identity differs')
  return dict(job_id=jid,requested=job['status']=='running',already_requested=True,request=request,notice='Original request retained; inspect receipt and cleanup')
 if job['status']!='running':return dict(job_id=jid,requested=False,status=job['status'],notice='No active worker was signalled or replayed')
 if value is None:raise ValueError('Worker predates receipt-preserving cancellation; no unsafe kill fallback')
 state=_container(value)
 if state is None or state['state'] not in ['created','running']:raise ValueError('Active worker identity unavailable; no kill fallback')
 request=dict(version='job-cancel-request-v1',at=time.time(),job_id=jid,container_id=value['container_id'],reason=reason)
 records.seal(p,request)
 return dict(job_id=jid,requested=True,already_requested=False,request=request,notice='Trusted supervisor terminates child and records wait4 usage; cancellation is not drained until receipt and cleanup are verified')


def wait(root,jid,timeout=30,poll=.5):
 if type(timeout) not in (int,float) or timeout<0 or type(poll) not in (int,float) or poll<=0:raise ValueError('Nonnegative timeout and positive poll required')
 until=time.monotonic()+timeout
 while True:
  value=inspect(root,jid)
  if value['drained'] or time.monotonic()>=until:return dict(value,wait_timed_out=not value['drained'])
  time.sleep(min(poll,max(0,until-time.monotonic())))


def follow(root,jid,duration=30,poll=.5,length=64000):
 if duration<0 or poll<=0:raise ValueError('Nonnegative duration and positive poll required')
 until=time.monotonic()+duration;offsets={'STDOUT.log':0,'STDERR.log':0}
 while True:
  frame=logs(root,jid,offsets,length)
  for name,v in frame['streams'].items():
   if v.get('next_offset') is not None:offsets[name]=v['next_offset']
   else:offsets[name]=v['bytes']
  yield frame
  if frame['final'] or time.monotonic()>=until:return
  time.sleep(min(poll,max(0,until-time.monotonic())))
