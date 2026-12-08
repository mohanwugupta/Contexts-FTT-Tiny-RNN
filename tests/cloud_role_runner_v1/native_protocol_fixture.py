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
args=codex_argv('exec');args=[a.replace('/request/schema.json','/tmp/schema.json').replace('/work','/tmp') for a in args]
args=args[:-1]+['-c','chatgpt_base_url="http://127.0.0.1:'+str(server.server_port)+'"','-']
if 'fixture-provider' in sys.argv:
 args=args[:-1]+['-c','model_provider="fixture"','-c','model_providers.fixture={name="Synthetic loopback fixture",base_url="http://127.0.0.1:'+str(server.server_port)+'",wire_api="responses",requires_openai_auth=false,supports_websockets=false}','-']
if 'zero-retries' in sys.argv:
 args=args[:-1]+['-c','model_providers.fixture.stream_max_retries=0','-c','model_providers.fixture.request_max_retries=0','-']
if 'authed-alias' in sys.argv:
 args=args[:-1]+['-c','model_providers.fixture.requires_openai_auth=true','-c','model_providers.fixture.stream_max_retries=0','-c','model_providers.fixture.request_max_retries=0','-']
env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':str(private),'CODEX_HOME':str(home),'CODEX_SQLITE_HOME':'/tmp/state','TMPDIR':'/tmp','LANG':'C.UTF-8','RUST_LOG':'error'}
from bootstrap import monitor_child,restrict_processes
prompt='Synthetic transport fixture. Return {"ok":true}.'
if 'bulk' in sys.argv:prompt='x'*150000+'END_SYNTHETIC_PROMPT'
started=time.monotonic()
p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,start_new_session=True,preexec_fn=restrict_processes)
result=monitor_child(p,prompt.encode(),None,'exec',b'{}',time.monotonic()+(3 if 'silent-service' in sys.argv else 20))
result=dict(returncode=p.returncode,stdout=result['out'].decode(errors='replace')[:5000],stderr=result['err'].decode(errors='replace')[:1500],timed_out=result['timed_out'],protocol_error=result['protocol_error'],execution_io=result['execution_io'],wall_seconds=time.monotonic()-started,seccomp_child_filter=True)
import resource
server.shutdown();result['requests']=metadata;result['provider_calls']=0
result['provider_mode']='synthetic-responses-provider' if 'fixture-provider' in sys.argv else 'builtin-openai-with-synthetic-empty-routing'
result['production_routing_exercised']=False
result['websocket_path_exercised']=False
u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN);result['measured_container_CPU_seconds']=u.ru_utime+u.ru_stime+c.ru_utime+c.ru_stime
print(json.dumps(result))
