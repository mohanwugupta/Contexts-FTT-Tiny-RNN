"""Trusted CONNECT relay. Role containers have no external network route."""
import base64,json,math,os,resource,select,signal,socket,socketserver,ssl,sys,time,threading
from pathlib import Path
from urllib.parse import urlsplit,unquote
sys.path.insert(0,'/runtime')
try:from contract import authority,save
except ImportError:from .contract import authority,save

def read_frame():
 def exact(n):
  b=b''
  while len(b)<n:
   q=os.read(0,n-len(b))
   if not q:raise EOFError('Missing private input frame')
   b+=q
  return b
 n=int.from_bytes(exact(4),'big')
 if not 0<n<=131072:raise ValueError('Input frame bound')
 return json.loads(exact(n))

def connect_upstream(host,port,config):
 upstream=config.get('upstream')
 if config.get('synthetic'):
  # No provider request: deterministic tunnel fixture inside this trusted process.
  a,b=socket.socketpair()
  import threading
  def echo():
   with b:
    while True:
     data=b.recv(4096)
     if not data:return
     b.sendall(data)
  threading.Thread(target=echo,daemon=True).start();return a
 if not upstream:return socket.create_connection((host,port),timeout=10)
 u=urlsplit(upstream)
 if u.scheme not in ['http','https'] or not u.hostname or u.path not in ['','/'] or u.query or u.fragment:raise ValueError('Unsupported managed proxy configuration')
 s=socket.create_connection((config.get('upstream_connect_host') or u.hostname,u.port or (443 if u.scheme=='https' else 80)),timeout=10)
 if u.scheme=='https':s=ssl.create_default_context(cafile='/runtime/ca.pem').wrap_socket(s,server_hostname=u.hostname)
 auth=''
 if u.username is not None:auth='Proxy-Authorization: Basic '+base64.b64encode((unquote(u.username)+':'+unquote(u.password or '')).encode()).decode()+'\r\n'
 s.sendall(f'CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}\r\n'.encode())
 head=b''
 while b'\r\n\r\n' not in head:
  q=s.recv(1)
  if not q:raise EOFError('Upstream CONNECT closed')
  head+=q
  if len(head)>8192:raise ValueError('Upstream response bound')
 if head.split(b'\r\n',1)[0].split()[1]!=b'200':s.close();raise RuntimeError('Managed proxy denied CONNECT')
 return s

def pump_tunnel(client,upstream,deadline,now=time.monotonic,progress=None):
 """Forward opaque bytes under the inherited deadline; never inspect payloads."""
 start=now();up=down=0;last_up=last_down=None;outcome='deadline'
 def snapshot():
  return dict(outcome=outcome,wall_seconds=max(0,now()-start),upstream_bytes=up,downstream_bytes=down,last_upload_seconds=last_up,last_download_seconds=last_down)
 try:
  while now()<deadline:
   ready,_,_=select.select([client,upstream],[],[],min(1,max(0,deadline-now())))
   for source in ready:
    if now()>=deadline:break
    data=source.recv(65536)
    if not data:
     outcome='client_eof' if source is client else 'upstream_eof';return snapshot()
    target=upstream if source is client else client
    target.settimeout(min(10,max(.001,deadline-now())))
    target.sendall(data)
    if source is client:up+=len(data);last_up=now()-start
    else:down+=len(data);last_down=now()-start
    if progress:progress(snapshot())
 except (OSError,ValueError) as error:
  outcome='io_timeout' if isinstance(error,(TimeoutError,socket.timeout)) else 'io_error'
 return snapshot()

class Handler(socketserver.BaseRequestHandler):
 def handle(self):
  self.request.settimeout(10);head=b'';began=time.monotonic();index=self.server.begin()
  result=dict(outcome='request_rejected',upstream_bytes=0,downstream_bytes=0)
  try:
   try:
    while b'\r\n\r\n' not in head:
     q=self.request.recv(1)
     if not q:result['outcome']='client_eof';return
     head+=q
     if len(head)>8192:raise ValueError('Header bound')
    method,target,version=head.split(b'\r\n',1)[0].decode('ascii').split()
    if method!='CONNECT' or version!='HTTP/1.1':raise ValueError('CONNECT required')
    host,port=authority(target)
   except (ValueError,UnicodeError):
    self.request.sendall(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n');return
   try:s=connect_upstream(host,port,self.server.configuration)
   except Exception:
    result['outcome']='connect_error';self.request.sendall(b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n');return
   with s:
    self.request.sendall(b'HTTP/1.1 200 Connection Established\r\n\r\n')
    result=pump_tunnel(self.request,s,self.server.configuration['deadline_monotonic'],progress=lambda v:self.server.update(index,dict(v,outcome='active')))
  except OSError as error:
   result['outcome']='io_timeout' if isinstance(error,(TimeoutError,socket.timeout)) else 'io_error'
  finally:
   result['connection_wall_seconds']=max(0,time.monotonic()-began);result['complete']=True;self.server.update(index,result)

class Server(socketserver.ThreadingTCPServer):
 allow_reuse_address=True
 daemon_threads=True
 def __init__(self,*args,**kwargs):
  self.telemetry_lock=threading.Lock();self.connections=[]
  super().__init__(*args,**kwargs)
 def begin(self):
  with self.telemetry_lock:
   index=len(self.connections);self.connections.append(dict(outcome='active',complete=False,started_monotonic=time.monotonic()));return index
 def update(self,index,value):
  with self.telemetry_lock:self.connections[index].update(value)
 def diagnostics(self):
  with self.telemetry_lock:
   result=[]
   for v in self.connections:
    entry=dict(v);began=entry.pop('started_monotonic')
    if not entry.get('complete'):entry['connection_wall_seconds']=max(0,time.monotonic()-began)
    result.append(entry)
   return result

def main():
 config=read_frame();start=time.process_time();server=None
 deadline=config.get('deadline_monotonic')
 if type(deadline) not in [int,float] or not math.isfinite(deadline):raise ValueError('Inherited relay deadline required')
 def stop(*_):raise SystemExit(0)
 signal.signal(signal.SIGTERM,stop)
 try:
  with Server(('0.0.0.0',3128),Handler) as s:
   server=s;s.configuration=config;print(json.dumps({'ready':True}),flush=True);s.serve_forever(poll_interval=.1)
 finally:save('/work/PROXY_USAGE.json',dict(CPU_seconds=time.process_time(),transport=dict(version='relay-transport-v1',deadline_monotonic=deadline,connections=server.diagnostics() if server else [],payloads_recorded=False)))
if __name__=='__main__':main()
