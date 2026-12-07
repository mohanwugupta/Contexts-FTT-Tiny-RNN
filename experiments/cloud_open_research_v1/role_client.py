"""One role-call lifecycle: quota preflight, containment, receipts and accounting."""
import hashlib,json,resource,time
from pathlib import Path
import jsonschema
from research_search.common import write,read
from experiments.cloud_role_runner_v1.docker import launch
from experiments.cloud_role_runner_v1.accounting import assess
from experiments.cloud_development_search_v1.native_auth import refresh_auth
from experiments.cloud_development_search_v1 import controller as c

class RoleClient:
 prompt_validator=None
 def guard(self):
  self.store.check()
  if time.time()>=self.deadline:raise RuntimeError('Authorized pilot deadline reached')
  if self.store.db.execute("select 1 from calls where status!='reconciled'").fetchone():raise RuntimeError('Unknown call usage: no further model dispatch')
 def _call(self,label,schema,prompt,withheld=False):
  self.guard()
  if withheld:
   if self.prompt_validator is None:raise ValueError('Explicit task prompt validator required')
   self.prompt_validator(prompt)
  write(self.root/'requests'/(label+'.json'),dict(label=label,schema=schema,prompt=prompt,recorded_at=time.time(),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),answer_withheld=withheld),True)
  auth_started=time.monotonic()
  auth=refresh_auth('/workspace/private-lab-login-v2/auth.json',self.root,self.deadline)
  self._authentication_wall_seconds=time.monotonic()-auth_started
  def operation(mode,seconds,cpu):
   cpu_id=label+'-'+mode;self.store.reserve_cpu(cpu_id,120)
   before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.process_time()
   v=launch(self.runtime,self.root/'calls'/(label+'-'+mode),mode,schema,auth=auth,prompt=prompt if mode=='exec' else '',timeout=seconds,cpu_seconds=cpu,setup_timeout=60,campaign_timeout=self.deadline-time.time(),cancel_check=lambda:time.time()>=self.deadline)
   after=resource.getrusage(resource.RUSAGE_CHILDREN)
   if v.get('CPU_seconds') is not None and v.get('relay_CPU_seconds') is not None:self.store.reconcile_cpu(cpu_id,v['CPU_seconds']+v['relay_CPU_seconds']+time.process_time()-start+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime)
   if v.get('resources_removed') is not True:raise RuntimeError('Unresolved role cleanup')
   return v
  pre=operation('preflight',35,40)
  if not pre.get('passed'):raise RuntimeError('Preflight failed; no automatic retry: '+str(pre.get('reason')))
  window=c.weekly_window(pre['process']['quota']);p=c.weekly_usage(pre['process']['quota']);allowance=c.advance_allowance(self.store.get('weekly_allowance'),window,58);self.store.set('weekly_allowance',allowance)
  if p>=getattr(self,'dispatch_percent',48) or allowance['spent']>=self.cumulative_stop:raise RuntimeError('Quota dispatch boundary')
  call_id=label;self.store.reserve_call(call_id,'pilot_agent',32000,False)
  result=operation('exec',600,60)
  events=[json.loads(x) for x in result.get('stdout','').splitlines() if x.startswith('{')]
  checked=assess(events,result.get('returncode',1),32000,result.get('timed_out',False),enforce_reservation=False)
  actual=checked.get('usage')
  if actual is None:
   complete=[e for e in events if e.get('type')=='turn.completed'];actual=complete[0].get('usage') if len(complete)==1 else None
  self.store.reconcile_call(call_id,actual)
  if not result.get('passed') or not checked.get('passed') or actual is None:raise RuntimeError('Role failed or actual usage unavailable; no retry: '+label)
  reply=checked['reply'];jsonschema.validate(reply,schema)
  write(self.root/'replies'/(label+'.json'),dict(call_id=call_id,reply=reply,usage=actual,weekly_percent=p,receipt='calls/'+label+'-exec/RECEIPT.json'),True)
  return reply

 def call(self,label,schema,prompt,withheld=False):
  from .timing import summarize
  started=time.monotonic();self._authentication_wall_seconds=None
  try:return self._call(label,schema,prompt,withheld)
  finally:
   receipts={}
   for mode in ['preflight','exec']:
    path=self.root/'calls'/(label+'-'+mode)/'RECEIPT.json'
    if path.exists():receipts[mode]=read(path)
   value=summarize(receipts,time.monotonic()-started,self._authentication_wall_seconds)
   value['call_id']=label
   path=self.root/'research_records/transport_timings'/(label+'.json')
   try:
    if not path.exists():write(path,value,True)
   except OSError:pass # Optional profiling must not change call acceptance or hide the original error.
