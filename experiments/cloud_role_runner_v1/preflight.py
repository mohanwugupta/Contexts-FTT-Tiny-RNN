"""One bounded account+quota RPC session; no threads, model turns or credit use."""
import json,sys
from pathlib import Path

CONTRACT='combined-account-quota-v1'

class PreflightError(RuntimeError):pass

class PreflightSession:
 def __init__(self,mode):
  if mode not in ['quota','preflight']:raise ValueError('Unsupported preflight protocol')
  self.mode=mode;self.stage='initialize';self.expected=0;self.buffer=bytearray();self.done=False;self.account_type=None;self.quota=None;self.started=False
 def initial(self):
  if self.started:raise PreflightError('Preflight already initialized')
  self.started=True
  return dict(id=0,method='initialize',params=dict(clientInfo=dict(name='srn-linux-role',version='1'),capabilities=dict(experimentalApi=False)))
 def _rates(self,id):
  self.stage='account/rateLimits/read';self.expected=id
  return dict(id=id,method=self.stage,params=dict(supportsLunaReserve=False,excludeResetCreditDetails=True))
 def feed(self,data):
  self.buffer.extend(data)
  if len(self.buffer)>4194304:raise PreflightError('Preflight framing bound exceeded')
  outgoing=[]
  while b'\n' in self.buffer:
   line,_,tail=self.buffer.partition(b'\n');self.buffer[:]=tail
   if not line.strip().startswith(b'{'):continue
   try:value=json.loads(line)
   except ValueError as e:raise PreflightError(self.stage+': invalid JSONL') from e
   if not isinstance(value,dict):raise PreflightError(self.stage+': invalid response')
   if 'method' in value:
    if 'id' in value or str(value['method']).startswith(('turn/','thread/')):raise PreflightError(self.stage+': unexpected server request')
    continue
   if type(value.get('id')) is not int or value['id']!=self.expected or self.done:raise PreflightError(self.stage+': unexpected or duplicate response id')
   if 'error' in value:
    e=value['error'];e=e if isinstance(e,dict) else {}
    raise PreflightError(self.stage+': RPC '+str(e.get('code'))+' '+str(e.get('message','Unspecified error'))[:1024])
   result=value.get('result')
   if not isinstance(result,dict):raise PreflightError(self.stage+': missing result object')
   if self.stage=='initialize':
    outgoing.append(dict(method='initialized',params={}))
    if self.mode=='preflight':
     self.stage='account/read';self.expected=1;outgoing.append(dict(id=1,method=self.stage,params=dict(refreshToken=False)))
    else:outgoing.append(self._rates(1))
   elif self.stage=='account/read':
    account=result.get('account') or {};self.account_type=account.get('type') if isinstance(account,dict) else None
    if self.account_type!='chatgpt':raise PreflightError('account/read: authenticated ChatGPT account required')
    outgoing.append(self._rates(2))
   else:
    buckets=result.get('rateLimitsByLimitId') or {'default':result.get('rateLimits',{})}
    if not isinstance(buckets,dict) or any(not isinstance(b,dict) for b in buckets.values()):raise PreflightError(self.stage+': invalid quota buckets')
    allowed=result.get('ordinaryUsageAllowed')
    self.quota=dict(available=True,ordinary_usage_allowed=allowed if type(allowed) is bool else None,buckets={k:{f:b.get(f) for f in ['primary','secondary','rateLimitReachedType','spendControlReached','individualLimit']} for k,b in buckets.items()},paid_fallback_requested=False)
    self.done=True;self.stage='complete'
  return outgoing
 def eof(self):
  if not self.done:raise PreflightError(self.stage+': CLI channel closed before complete response')
 def summary(self):return dict(account_type=self.account_type,quota=self.quota,preflight_stage=self.stage)

def private_home(path,auth=None):
 """Application state is writable in tmpfs; no host credential is modified."""
 home=Path(path);home.mkdir(mode=0o700);home.chmod(0o700)
 if auth is not None:
  p=home/'auth.json';p.write_bytes(auth);p.chmod(0o400)
 return home

def redaction_credentials(original,home):
 values=[json.loads(original or b'{}')];p=Path(home)/'auth.json'
 if p.is_file() and not p.is_symlink():
  try:values.append(json.loads(p.read_bytes()))
  except (ValueError,OSError):pass
 return json.dumps(values).encode()

def fixture_rpc(fail=False,methods_path='/work/RPC_METHODS.json'):
 """Synthetic stdio peer, used only by explicit fixture modes; no CLI/network."""
 methods=[]
 for line in sys.stdin:
  request=json.loads(line);method=request.get('method');methods.append(method)
  Path(methods_path).write_text(json.dumps(methods))
  if method=='initialized':continue
  if method=='initialize':
   if fail:
    print(json.dumps(dict(id=request['id'],error=dict(code=-32602,message='Synthetic initialize rejection'))),flush=True);return
   result={}
  elif method=='account/read':
   if request.get('params',{}).get('refreshToken') is not False:raise ValueError('Fixture refresh requested')
   result=dict(account=dict(type='chatgpt',email=None,planType='pro'))
  elif method=='account/rateLimits/read':
   if request.get('params',{}).get('supportsLunaReserve') is not False:raise ValueError('Fixture reserve requested')
   result=dict(ordinaryUsageAllowed=True,rateLimits=dict(primary=dict(usedPercent=20),secondary=None))
  else:raise ValueError('Unexpected fixture method')
  print(json.dumps(dict(id=request['id'],result=result)),flush=True)
  if method=='account/rateLimits/read':return
