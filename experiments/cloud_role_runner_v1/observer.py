"""Optional loopback OTLP event metadata, never provider payloads or usage proof."""
import json,math,os,threading,time
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

VERSION='otel-loopback-v1'
NAMES={'codex.api_request','codex.sse_event','codex.websocket_connect','codex.websocket_request','codex.websocket_event'}
KINDS={'response.created','response.in_progress','response.queued','response.completed','response.failed','response.incomplete','response.output_item.added','response.output_item.done','response.content_part.added','response.content_part.done','response.output_text.delta','response.output_text.done','response.reasoning_text.delta','response.reasoning_text.done','response.reasoning_summary_text.delta','response.reasoning_summary_text.done','response.reasoning_summary_part.added','response.reasoning_summary_part.done','response.refusal.delta','response.refusal.done','response.function_call_arguments.delta','response.function_call_arguments.done','error','parse_error','unknown','responsesapi.websocket_timing'}
METRICS={'codex.websocket.event','codex.sse_event'}


def _number(value,maximum=1e12):
 try:n=float(value)
 except (ValueError,TypeError):return None
 return n if math.isfinite(n) and 0<=n<=maximum else None


def _attrs(items):
 # Only caller-selected keys are ever inspected; resource/body attributes are ignored.
 allowed={'event.name','event.kind','duration_ms','attempt','http.response.status_code','endpoint','kind','success'}
 result={}
 for a in items if isinstance(items,list) else []:
  if not isinstance(a,dict):continue
  key=a.get('key');v=a.get('value',{})
  if key=='error.message':result['error_present']=True
  elif key in allowed and isinstance(v,dict):result[key]=v.get('stringValue',v.get('intValue',v.get('boolValue')))
 return result


class Summary:
 def __init__(self,now=time.monotonic):
  self.now=now;self.started=now();self.events={};self.metrics_state={};self.batches=0;self.invalid_batches=0;self.state='bound';self.lock=threading.Lock()
 def logs(self,value):
  with self.lock:
   self.batches+=1
   for resource in value.get('resourceLogs',[]):
    for scope in resource.get('scopeLogs',[]):
     for event in scope.get('logRecords',[]):
      a=_attrs(event.get('attributes',[]));name=a.get('event.name')
      if name not in NAMES:continue
      kind=a.get('event.kind');kind=kind if kind in KINDS else 'other' if kind is not None else None
      status=_number(a.get('http.response.status_code'),599);status=int(status) if status is not None and status>=100 else None
      attempt=_number(a.get('attempt'),10000);attempt=int(attempt) if attempt is not None else None
      # Never persist endpoint URLs, request IDs, users, content or error messages.
      endpoint=str(a.get('endpoint','')).rstrip('/');category='responses' if endpoint.endswith('/responses') else 'models' if endpoint.endswith('/models') else 'other'
      key=(name,kind,bool(a.get('error_present')),category)
      at=max(0,self.now()-self.started)
      item=self.events.setdefault(key,dict(name=name,kind=kind,status=status,attempt=attempt,error_present=bool(a.get('error_present')),endpoint_category=category,count=0,first_seconds=at,last_seconds=at,duration_ms=None))
      item['count']+=1;item['last_seconds']=at;item['status']=status;item['attempt']=attempt;item['duration_ms']=_number(a.get('duration_ms'))
 def metrics(self,value):
  with self.lock:
   self.batches+=1
   for resource in value.get('resourceMetrics',[]):
    for scope in resource.get('scopeMetrics',[]):
     for metric in scope.get('metrics',[]):
      name=metric.get('name')
      if name not in METRICS:continue
      for point in metric.get('sum',{}).get('dataPoints',[]):
       a=_attrs(point.get('attributes',[]));kind=a.get('kind');kind=kind if kind in KINDS else 'other'
       n=_number(point.get('asInt',point.get('asDouble')))
       if n is None:continue
       success=a.get('success') in [True,'true'];key=(name,kind,success)
       self.metrics_state[key]=dict(name=name,kind=kind,success=success,reported_event_count=n,aggregation_temporality=metric.get('sum',{}).get('aggregationTemporality'),last_seconds=max(0,self.now()-self.started))
 def snapshot(self):
  with self.lock:return dict(version=VERSION,state=self.state,wall_seconds=max(0,self.now()-self.started),received_batches=self.batches,invalid_batches=self.invalid_batches,events=list(self.events.values()),event_metrics=list(self.metrics_state.values()),payloads_recorded=False,usage_inferred=False)


def observed_args(args,endpoint):
 u=urlsplit(endpoint)
 if u.scheme!='http' or u.hostname!='127.0.0.1' or not u.port or u.username is not None or u.password is not None or u.path!='/v1/logs' or u.query or u.fragment:raise ValueError('Exact trusted loopback observation endpoint required')
 if not args or args[-1]!='-' or 'exec' not in args:raise ValueError('Exec stdin transport required')
 local=f'http://127.0.0.1:{u.port}'
 options=['otel.exporter={otlp-http={endpoint="'+local+'/v1/logs",protocol="json"}}','otel.metrics_exporter={otlp-http={endpoint="'+local+'/v1/metrics",protocol="json"}}','otel.trace_exporter="none"','otel.log_user_prompt=false','otel.log_agent_responses=false','otel.log_guardian_assessments=false','otel.log_sse_deltas=true']
 return args[:-1]+[x for option in options for x in ['-c',option]]+['-']


class Collector:
 """Bind before child spawn; start its thread AFTER Popen's preexec_fn fork."""
 def __init__(self,out):
  self.out=Path(out);self.summary=Summary();self.publish_lock=threading.Lock();owner=self
  class Handler(BaseHTTPRequestHandler):
   def log_message(self,*args):pass
   def setup(self):
    super().setup();self.connection.settimeout(.5)
   def do_POST(self):
    try:
     size=int(self.headers.get('Content-Length','0'))
     if self.path not in ['/v1/logs','/v1/metrics'] or not 0<size<=2097152:raise ValueError('Unsupported diagnostic envelope')
     value=json.loads(self.rfile.read(size))
     if not isinstance(value,dict):raise ValueError('Invalid envelope')
     (owner.summary.logs if self.path=='/v1/logs' else owner.summary.metrics)(value)
    except Exception:
     with owner.summary.lock:owner.summary.invalid_batches+=1
    finally:
     owner.publish()
    try:self.send_response(200);self.send_header('Content-Length','2');self.end_headers();self.wfile.write(b'{}')
    except OSError:pass
  self.server=HTTPServer(('127.0.0.1',0),Handler);self.thread=None;self.thread_started=False;self.endpoint=f'http://127.0.0.1:{self.server.server_port}/v1/logs';self.publish()
 def publish(self):
  with self.publish_lock:self._publish()
 def _publish(self):
  try:
   self.out.mkdir(parents=True,exist_ok=True);path=self.out/'SERVICE_BOUNDARY.json';tmp=self.out/('.SERVICE_BOUNDARY-'+str(os.getpid())+'.tmp')
   with tmp.open('w') as f:json.dump(self.summary.snapshot(),f,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
   tmp.chmod(0o644);os.replace(tmp,path)
  except OSError:pass # Observation never overrides execution/usage/isolation receipts.
 def start(self):
  self.thread=threading.Thread(target=lambda:self.server.serve_forever(poll_interval=.05),daemon=True)
  try:self.thread.start();self.thread_started=True;self.summary.state='collecting'
  except BaseException:self.summary.state='failed';self.publish();raise
  self.publish()
 def close(self):
  if self.thread_started:self.server.shutdown();self.thread.join(timeout=2)
  self.server.server_close()
  if self.summary.state!='failed':self.summary.state='stopped'
  self.publish()


def safe_summary(value):
 """Re-serialize only the fixed metadata schema when harvesting host receipts."""
 if not isinstance(value,dict) or value.get('version')!=VERSION or value.get('state') not in ['bound','collecting','stopped','failed']:raise ValueError('Invalid completion observation')
 result=dict(version=VERSION,state=value['state'],payloads_recorded=False,usage_inferred=False)
 for key in ['wall_seconds','received_batches','invalid_batches']:
  n=_number(value.get(key))
  if n is None:raise ValueError('Invalid observation count/timing')
  result[key]=n
 events=[]
 for e in value.get('events',[]):
  if not isinstance(e,dict) or e.get('name') not in NAMES:continue
  kind=e.get('kind');kind=kind if kind in KINDS|{'other'} else None
  events.append(dict(name=e['name'],kind=kind,status=_number(e.get('status'),599),attempt=_number(e.get('attempt'),10000),error_present=e.get('error_present') is True,endpoint_category=e.get('endpoint_category') if e.get('endpoint_category') in ['responses','models','other'] else 'other',count=_number(e.get('count')),first_seconds=_number(e.get('first_seconds')),last_seconds=_number(e.get('last_seconds')),duration_ms=_number(e.get('duration_ms'))))
 result['events']=events;result['event_metrics']=[]
 for e in value.get('event_metrics',[]):
  if not isinstance(e,dict) or e.get('name') not in METRICS:continue
  result['event_metrics'].append(dict(name=e['name'],kind=e.get('kind') if e.get('kind') in KINDS|{'other'} else 'other',success=e.get('success') is True,reported_event_count=_number(e.get('reported_event_count')),aggregation_temporality=e.get('aggregation_temporality') if e.get('aggregation_temporality') in [1,2] else None,last_seconds=_number(e.get('last_seconds'))))
 return result
