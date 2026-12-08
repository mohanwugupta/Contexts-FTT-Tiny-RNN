"""Synthetic loopback Responses peer. Run ONLY in the network-none fixture runner.
No host authentication or provider traffic; fake credential generated in tmpfs.
"""
import json,os,subprocess,threading,time,base64
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import sys
sys.path.insert(0,'/runtime')
from contract import codex_argv
metadata=[]
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  metadata.append({'method':'GET','path':self.path.split('?')[0]})
  b=b'{"models":[]}'
  self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_POST(self):
  body=self.rfile.read(int(self.headers.get('Content-Length','0')))
  if self.path=='/analytics/codex/turn-costs':
   metadata.append({'method':'POST','path':self.path,'inference':False})
   self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length','2');self.end_headers();self.wfile.write(b'{}');return
  try:v=json.loads(body)
  except Exception:v={}
  def texts(v):
   if isinstance(v,dict):return [v.get('text','')] if isinstance(v.get('text'),str) else sum((texts(x) for x in v.values()),[])
   if isinstance(v,list):return sum((texts(x) for x in v),[])
   return []
  marker=any('END_SYNTHETIC_PROMPT' in t for t in texts(v.get('input',[])))
  metadata.append(dict(input_end_marker_seen=marker,method='POST',path=self.path,body_bytes=len(body),keys=sorted(v),tool_names=[t.get('name',t.get('type')) for t in v.get('tools',[])],tool_choice=v.get('tool_choice'),model=v.get('model')))
  response=dict(id='resp_fixture',object='response',status='completed',output=[dict(id='msg_fixture',type='message',role='assistant',status='completed',content=[dict(type='output_text',text='{"ok":true}',annotations=[])])],usage=dict(input_tokens=10,output_tokens=5,total_tokens=15,input_tokens_details=dict(cached_tokens=0)))
  events=[dict(type='response.created',response=dict(id='resp_fixture',status='in_progress',output=[])),dict(type='response.output_item.added',output_index=0,item=dict(id='msg_fixture',type='message',role='assistant',status='in_progress',content=[])),dict(type='response.content_part.added',item_id='msg_fixture',output_index=0,content_index=0,part=dict(type='output_text',text='',annotations=[])),dict(type='response.output_text.delta',item_id='msg_fixture',output_index=0,content_index=0,delta='{"ok":true}'),dict(type='response.output_text.done',item_id='msg_fixture',output_index=0,content_index=0,text='{"ok":true}'),dict(type='response.output_item.done',output_index=0,item=response['output'][0]),dict(type='response.completed',response=response)]
  if 'streaming-boundary' in sys.argv:
   self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
   def send(event):
    self.wfile.write(('event: '+event['type']+'\ndata: '+json.dumps(event)+'\n\n').encode());self.wfile.flush()
   try:
    if 'reasoning-only' in sys.argv:
     send(events[0]);send(dict(type='response.output_item.added',output_index=0,item=dict(id='reason_fixture',type='reasoning',summary=[])))
     send(dict(type='response.reasoning_summary_part.added',item_id='reason_fixture',output_index=0,summary_index=0,part=dict(type='summary_text',text='')))
     send(dict(type='response.reasoning_summary_text.delta',item_id='reason_fixture',output_index=0,summary_index=0,delta='SYNTHETIC_REASONING_PAYLOAD_NOT_RETAINED'))
    else:
     for event in events[:3]:send(event)
    delta=dict(events[3],delta='{"ok":')
    if 'reasoning-only' not in sys.argv:send(delta)
    metadata.append(dict(service_phase='partial_output_sent',at=time.monotonic()))
    # About800kB of opaque stream activity without a completed reply.
    for _ in range(200):
     self.wfile.write(b': synthetic-heartbeat '+b'x'*4000+b'\n\n');self.wfile.flush();time.sleep(.005)
    metadata.append(dict(service_phase='heartbeats_sent',bytes_sent=804800,at=time.monotonic()))
    if 'incomplete-stream' in sys.argv:
     time.sleep(8);return
    send(dict(events[3],delta='true}'))
    for event in events[4:]:send(event)
    metadata.append(dict(service_phase='response_completed_sent',at=time.monotonic()))
   except (BrokenPipeError,ConnectionResetError):metadata.append(dict(service_phase='client_closed',at=time.monotonic()))
   return
  if 'missing-terminal' in sys.argv:events=events[:-1]
  if 'silent-service' in sys.argv:time.sleep(8)
  b=''.join('event: '+v['type']+'\ndata: '+json.dumps(v)+'\n\n' for v in events).encode()
  self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
private=Path('/tmp/synthetic-home');private.mkdir();home=private/'codex';home.mkdir()
def part(v):return base64.urlsafe_b64encode(json.dumps(v).encode()).decode().rstrip('=')
claims={'sub':'synthetic-subject','email':'synthetic@example.invalid','exp':4102444800,'https://api.openai.com/auth':{'chatgpt_account_id':'synthetic-account','chatgpt_plan_type':'plus'}}
token=part({'alg':'none'})+'.'+part(claims)+'.synthetic'
(home/'auth.json').write_text(json.dumps(dict(auth_mode='chatgpt',tokens=dict(id_token=token,access_token=token,refresh_token='synthetic-refresh',account_id='synthetic-account'),last_refresh='2026-12-08T00:00:00Z')))
Path('/tmp/schema.json').write_text(json.dumps(dict(type='object',properties=dict(ok=dict(type='boolean')),required=['ok'],additionalProperties=False)))
args=codex_argv('quota' if 'app-server-probe' in sys.argv else 'exec');args=[a.replace('/request/schema.json','/tmp/schema.json').replace('/work','/tmp') for a in args]
if 'app-server-probe' in sys.argv:args+=['-']
args=args[:-1]+['-c','chatgpt_base_url="http://127.0.0.1:'+str(server.server_port)+'"','-']
if 'fixture-provider' in sys.argv:
 args=args[:-1]+['-c','model_provider="fixture"','-c','model_providers.fixture={name="Synthetic loopback fixture",base_url="http://127.0.0.1:'+str(server.server_port)+'",wire_api="responses",requires_openai_auth=false,supports_websockets=false}','-']
if 'zero-retries' in sys.argv:
 args=args[:-1]+['-c','model_providers.fixture.stream_max_retries=0','-c','model_providers.fixture.request_max_retries=0','-']
if 'authed-alias' in sys.argv:
 args=args[:-1]+['-c','model_providers.fixture.requires_openai_auth=true','-c','model_providers.fixture.stream_max_retries=0','-c','model_providers.fixture.request_max_retries=0','-']
observer=None
if 'otel-observer' in sys.argv:
 from observer import Collector,observed_args,safe_summary
 observer=Collector('/tmp/observer');args=observed_args(args,observer.endpoint)
if 'app-server-probe' in sys.argv:args=args[:-1]
env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':str(private),'CODEX_HOME':str(home),'CODEX_SQLITE_HOME':'/tmp/state','TMPDIR':'/tmp','LANG':'C.UTF-8','RUST_LOG':'error','OTEL_BLRP_SCHEDULE_DELAY':'100','OTEL_METRIC_EXPORT_INTERVAL':'1000'}
if observer:env.update(HTTP_PROXY='http://127.0.0.1:9',HTTPS_PROXY='http://127.0.0.1:9',NO_PROXY='127.0.0.1')
from bootstrap import monitor_child,restrict_processes
prompt='Synthetic transport fixture. Return {"ok":true}.'
if 'bulk' in sys.argv:prompt='x'*150000+'END_SYNTHETIC_PROMPT'
started=time.monotonic()
p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,start_new_session=True,preexec_fn=restrict_processes)
if observer:observer.start()
session=None;payload=prompt.encode();mode='exec'
if 'app-server-probe' in sys.argv:
 from completion_boundary import BoundarySession
 session=BoundarySession(dict(model='gpt-6.1-sol',modelProvider='fixture',ephemeral=True,approvalPolicy='never',sandbox='read-only',cwd='/tmp'),dict(input=[dict(type='text',text=prompt)],outputSchema=json.loads(Path('/tmp/schema.json').read_text()),effort='medium'))
 payload=(json.dumps(session.initial())+'\n').encode();mode='boundary'
result=monitor_child(p,payload,session,mode,b'{}',time.monotonic()+(4 if 'incomplete-stream' in sys.argv else 3 if 'silent-service' in sys.argv else 20))
if observer:observer.close()
if session:result['boundary']=session.summary()
boundary=result.get('boundary')
result=dict(returncode=p.returncode,stdout=result['out'].decode(errors='replace')[:5000],stderr=result['err'].decode(errors='replace')[:1500],timed_out=result['timed_out'],protocol_error=result['protocol_error'],execution_io=result['execution_io'],wall_seconds=time.monotonic()-started,seccomp_child_filter=True)
import resource
server.shutdown();result['requests']=metadata;result['provider_calls']=0
result['provider_mode']='synthetic-responses-provider' if 'fixture-provider' in sys.argv else 'builtin-openai-with-synthetic-empty-routing'
result['service_boundary']=safe_summary(observer.summary.snapshot()) if observer else None
result['boundary']=boundary
result['production_routing_exercised']=False
result['websocket_path_exercised']=False
u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN);result['measured_container_CPU_seconds']=u.ru_utime+u.ru_stime+c.ru_utime+c.ru_stime
print(json.dumps(result))
