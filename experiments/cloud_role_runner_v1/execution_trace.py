"""Payload-free CLI I/O and event categories; never usage or scientific evidence."""
import json
EVENTS={'thread.started','turn.started','turn.completed','turn.failed','item.started','item.updated','item.completed','error'}
ITEMS={'agent_message','reasoning','command_execution','tool_call','mcp_tool_call','error'}

class RetryAnnounced(RuntimeError):pass

class ExecutionTrace:
 def __init__(self,expected,started):
  self.expected=expected;self.started=started;self.written=0;self.stdin_closed=False
  self.sizes={'stdout':0,'stderr':0};self.last={'stdout':None,'stderr':None};self.events={};self.items={};self.terminal=None;self.buffer=b'';self.retry_notice=False
 def wrote(self,count):self.written+=count
 def closed(self):self.stdin_closed=True
 def received(self,stream,data,at):
  self.sizes[stream]+=len(data);self.last[stream]=max(0,at-self.started)
  if stream!='stdout':return
  self.buffer+=data
  while b'\n' in self.buffer:
   line,self.buffer=self.buffer.split(b'\n',1)
   try:v=json.loads(line)
   except (ValueError,UnicodeError):continue
   if not isinstance(v,dict):continue
   kind=v.get('type');kind=kind if isinstance(kind,str) and kind in EVENTS else 'other'
   self.events[kind]=self.events.get(kind,0)+1
   if kind in ['turn.completed','turn.failed']:self.terminal=kind
   message=v.get('message')
   if kind=='error' and isinstance(message,str) and message.startswith('Reconnecting...'):self.retry_notice=True
   item=v.get('item')
   if isinstance(item,dict):
    kind=item.get('type');kind=kind if isinstance(kind,str) and kind in ITEMS else 'other'
    self.items[kind]=self.items.get(kind,0)+1
 def snapshot(self,at):
  complete=self.stdin_closed and self.written==self.expected
  state='prompt_delivery_incomplete' if not complete else 'terminal_event_seen' if self.terminal else 'waiting_for_terminal_event' if self.events else 'waiting_for_first_event'
  return dict(version='execution-io-v1',state=state,wall_seconds=max(0,at-self.started),stdin_bytes_expected=self.expected,stdin_bytes_written=self.written,stdin_complete=complete,stdout_bytes=self.sizes['stdout'],stderr_bytes=self.sizes['stderr'],last_stdout_seconds=self.last['stdout'],last_stderr_seconds=self.last['stderr'],event_counts=dict(self.events),item_counts=dict(self.items),terminal_event=self.terminal,retry_announced=self.retry_notice,payloads_recorded=False,usage_inferred=False)


def safe_snapshot(value):
 """Whitelist diagnostic shapes before exposing them in the host receipt."""
 if not isinstance(value,dict) or value.get('version')!='execution-io-v1':raise ValueError('Invalid execution I/O trace')
 result={'version':'execution-io-v1','payloads_recorded':False,'usage_inferred':False}
 states={'prompt_delivery_incomplete','terminal_event_seen','waiting_for_terminal_event','waiting_for_first_event'}
 if value.get('state') not in states:raise ValueError('Invalid execution I/O state')
 result['retry_announced']=value.get('retry_announced') is True
 result['state']=value['state'];result['stdin_complete']=value.get('stdin_complete') is True
 import math
 for key in ['wall_seconds','stdin_bytes_expected','stdin_bytes_written','stdout_bytes','stderr_bytes','last_stdout_seconds','last_stderr_seconds']:
  n=value.get(key)
  if n is not None and (type(n) not in [int,float] or not math.isfinite(n) or n<0):raise ValueError('Invalid execution I/O measurement')
  result[key]=n
 for key,allowed in [('event_counts',EVENTS|{'other'}),('item_counts',ITEMS|{'other'})]:
  counts=value.get(key,{})
  if not isinstance(counts,dict):raise ValueError('Invalid execution event counts')
  result[key]={k:n for k,n in counts.items() if k in allowed and type(n) is int and n>=0}
 terminal=value.get('terminal_event')
 result['terminal_event']=terminal if terminal in ['turn.completed','turn.failed'] else None
 return result


def failure_kind(receipt):
 protocol=receipt.get('process',{}).get('protocol_error') or {}
 if protocol.get('stage')=='stdin_delivery':return 'prompt_delivery_failed'
 if protocol.get('stage')=='cli_retry':return 'cli_reconnect_blocked'
 if receipt.get('timed_out') or receipt.get('process',{}).get('timed_out'):return 'role_execution_timeout'
 if receipt.get('no_model_started'):return 'startup_rejected'
 if receipt.get('role_start_requested') is not True:return 'before_role_execution'
 return 'role_response_or_execution_failed'
