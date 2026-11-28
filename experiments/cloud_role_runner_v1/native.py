"""Versioned adapter for the published isolation.run(...) boundary.

No edit to research_search is needed. Binding is explicit, scoped, single-threaded
and restored after each approved call. Native invoke owns inputs and accounting.
"""
import contextlib,contextvars,json,threading,time
from pathlib import Path
from .contract import ROOT,remaining,save,sha
from .docker import launch
from .accounting import assess
from .timing import SETUP_SECONDS
from .preflight import CONTRACT
_CURRENT=contextvars.ContextVar('linux_native_role',default=None)
_MUTEX=threading.RLock()

def native_input(role,prompt,context=None):
 return (ROOT/f'research_search/agents/{role}.md').read_text()+'\n'+prompt+'\nContext:\n'+json.dumps(context or {})

def state():
 value=_CURRENT.get()
 if value is None:raise PermissionError('An individually approved Linux transport binding is required')
 return value

def _operation(mode,prompt='',timeout=20,cpu_seconds=20,cancel_check=None):
 s=state();left=remaining(s['store'].get('started'),s['store'].limits['wall_seconds'])
 out=s['out']/mode
 result=launch(s['runtime'],out,mode,s['schema'],s['auth'],prompt,timeout,cancel_check,cpu_seconds=cpu_seconds,setup_timeout=SETUP_SECONDS,campaign_timeout=left)
 receipt={k:v for k,v in result.items() if k not in ['stdout','stderr']}
 receipt.setdefault('mode',mode)
 s['receipts'].append(receipt)
 if receipt['mode']!=mode:raise RuntimeError('Restricted receipt mode differs from requested operation; inspect '+str(out/'RECEIPT.json'))
 if not result.get('passed'):raise RuntimeError('Restricted '+mode+' failed: '+str(result.get('reason','No failure detail supplied'))+'; inspect '+str(out/'RECEIPT.json'))
 return result

def run(command,workspace,protected=None,timeout=60,cpu_seconds=30,network=False,executable=None,env=None,stdin=None,cancel_check=None):
 """Same public signature and result keys as isolation.run; only pinned exec."""
 s=state();args=list(map(str,command));workspace=Path(workspace).resolve()
 if not network or len(args)<3 or args[1]!='exec' or args[-1]!='-':raise ValueError('Only approved network-enabled Codex exec is supported')
 if stdin!=s['expected_stdin']:raise PermissionError('Native role input differs from approved packet')
 if '-C' not in args or Path(args[args.index('-C')+1]).resolve()!=workspace:raise ValueError('Native role workspace changed')
 forbidden=['--trust','--add-dir','--oss','--remote','--dangerously-bypass-approvals-and-sandbox','resume','fork']
 if any(a in forbidden for a in args):raise ValueError('Unsupported native execution flags')
 identity=sha(Path(args[0]).resolve())
 if identity not in [s['runtime'].get('codex_sha256'),s['runtime'].get('launcher_sha256')]:raise ValueError('Native executable identity changed')
 r=_operation('exec',stdin,timeout,cpu_seconds,cancel_check)
 try:events=[json.loads(x) for x in r.get('stdout','').splitlines() if x.startswith('{')]
 except ValueError:events=[]
 checked=assess(events,r.get('returncode',1),s['reservation'],r.get('timed_out',False))
 if checked['passed']:
  import jsonschema
  try:jsonschema.validate(checked['reply'],s['schema'])
  except jsonschema.ValidationError:checked['passed']=False
 total=r['CPU_seconds']+r['relay_CPU_seconds'];s['native_accounted_cpu']+=total
 return dict(returncode=0 if checked['passed'] else 3,stdout=r.get('stdout',''),stderr=r.get('stderr',''),timed_out=r.get('timed_out',False),cancelled=r.get('cancelled',False),wall_seconds=r['wall_seconds'],cpu_seconds=total,policy_sha=sha(Path(s['runtime']['directory'])/'RUNTIME.json'),network_allowed=True)

def _authenticated():
 s=state()
 if s['runtime'].get('preflight_contract')==CONTRACT:
  r=_operation('preflight',timeout=35,cpu_seconds=40)
  process=r.get('process',{})
  if process.get('account_type')!='chatgpt' or not isinstance(process.get('quota'),dict):raise RuntimeError('Combined preflight did not verify ChatGPT account and quota')
  s['verified_preflight_quota']=process['quota']
  return s['runtime'].get('launcher_path') or s['runtime']['codex_path']
 r=_operation('login')
 if 'Logged in using ChatGPT' not in r.get('stdout','')+r.get('stderr',''):raise RuntimeError('Restricted subscription login unavailable')
 return state()['runtime'].get('launcher_path') or state()['runtime']['codex_path']

def _quota(codex,env,timeout=15):
 s=state()
 if s['runtime'].get('preflight_contract')==CONTRACT:
  if 'verified_preflight_quota' not in s:raise RuntimeError('Combined preflight required before reading quota')
  return s['verified_preflight_quota']
 r=_operation('quota',timeout=timeout)
 return r.get('process',{}).get('quota',dict(available=False,ordinary_usage_allowed=None))

@contextlib.contextmanager
def binding(runtime,auth,out,store,expected_stdin,schema,reservation):
 from research_search.orchestration import agent_backend as backend,quota
 value=dict(runtime=runtime,auth=auth,out=Path(out),store=store,expected_stdin=expected_stdin,schema=schema,reservation=reservation,receipts=[],native_accounted_cpu=0)
 value['out'].mkdir(parents=True,exist_ok=False)
 with _MUTEX:
  original=(backend.run,backend.authenticated,quota.read_quota,backend.CALL_LIMITS)
  token=_CURRENT.set(value)
  backend.run=run;backend.authenticated=_authenticated;quota.read_quota=_quota
  # Registered rehearsal reservations, scoped to this one approved phase.
  backend.CALL_LIMITS={k:reservation for k in original[3]}
  try:yield value
  finally:
   backend.run,backend.authenticated,quota.read_quota,backend.CALL_LIMITS=original
   _CURRENT.reset(token)
   save(value['out']/'TRANSPORT.json',{k:v for k,v in value.items() if k in ['receipts','native_accounted_cpu']})
