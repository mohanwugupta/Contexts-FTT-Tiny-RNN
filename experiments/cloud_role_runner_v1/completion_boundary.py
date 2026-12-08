"""Payload-free public app-server progress observer, not a production role transport.
Only notification categories/counts and timings survive. No auth or logs are read.
"""
import json,time

NOTIFICATIONS={'thread/started','turn/started','turn/completed','item/started','item/completed','item/agentMessage/delta','item/reasoning/summaryTextDelta','item/reasoning/textDelta','thread/tokenUsage/updated','error'}

class BoundarySession:
 def __init__(self,thread_params,turn_params,now=time.monotonic):
  self.thread_params=thread_params;self.turn_params=turn_params;self.now=now;self.started=now();self.buffer=b'';self.expected=0;self.done=False;self.stage='initialize';self.counts={};self.first={};self.last={};self.terminal_status=None
 def initial(self):
  return dict(id=0,method='initialize',params=dict(clientInfo=dict(name='srn-boundary-fixture',version='1'),capabilities=dict(experimentalApi=False)))
 def feed(self,data):
  self.buffer+=data
  if len(self.buffer)>4194304:raise ValueError('Public protocol framing bound')
  outgoing=[]
  while b'\n' in self.buffer:
   line,self.buffer=self.buffer.split(b'\n',1)
   try:v=json.loads(line)
   except ValueError:continue
   if not isinstance(v,dict):raise ValueError('Invalid public protocol event')
   method=v.get('method')
   if isinstance(method,str):
    if 'id' in v:raise ValueError('Unexpected server request; diagnostic observer has no tools')
    key=method if method in NOTIFICATIONS else 'other';at=max(0,self.now()-self.started)
    self.counts[key]=self.counts.get(key,0)+1;self.first.setdefault(key,at);self.last[key]=at
    if method=='turn/completed':
     status=(v.get('params') or {}).get('turn',{}).get('status');self.terminal_status=status if status in ['completed','failed','interrupted'] else 'unknown';self.done=True;self.stage='terminal_notification'
    continue
   if v.get('id')!=self.expected:raise ValueError('Unexpected response identity')
   if 'error' in v:raise ValueError('Public RPC rejected at '+self.stage)
   result=v.get('result')
   if not isinstance(result,dict):raise ValueError('Invalid public RPC result')
   if self.expected==0:
    self.expected=1;self.stage='thread/start';outgoing.extend([dict(method='initialized',params={}),dict(id=1,method='thread/start',params=self.thread_params)])
   elif self.expected==1:
    thread=result.get('thread',{}).get('id')
    if not isinstance(thread,str):raise ValueError('Missing synthetic thread identity')
    self.expected=2;self.stage='turn/start';outgoing.append(dict(id=2,method='turn/start',params=dict(self.turn_params,threadId=thread)))
   elif self.expected==2:self.expected=None;self.stage='waiting_for_completion'
  return outgoing
 def eof(self):
  if not self.done:raise ValueError('Public CLI channel closed before terminal notification')
 def summary(self):
  return dict(version='completion-boundary-v1',stage=self.stage,notification_counts=dict(self.counts),first_seconds=dict(self.first),last_seconds=dict(self.last),terminal_status=self.terminal_status,payloads_recorded=False,usage_inferred=False,auth_read=False)
