"""No-egress native CLI/TLS/production-CONNECT-pump compatibility fixture."""
import argparse,json,resource,shutil,subprocess,time
from pathlib import Path
from experiments.cloud_role_runner_v1.runtime import load_pinned
from experiments.cloud_role_runner_v1.docker import stage_runtime_source

def run(runtime_path,out,cert_directory,case):
 r=load_pinned(runtime_path);out=Path(out).resolve();cert_directory=Path(cert_directory).resolve()
 if out.exists():raise ValueError('Fresh external fixture output required')
 out.mkdir(mode=0o700,parents=True);public=out/'public';public.mkdir();public.chmod(0o755)
 for name in ['server-leaf.crt','server.key','ca.crt']:
  shutil.copyfile(cert_directory/name,public/name);(public/name).chmod(0o444)
 script=public/'fixture.py';shutil.copyfile(Path(__file__).with_name('native_tls_relay_fixture.py'),script);script.chmod(0o444)
 stage_runtime_source(r['source'],out/'runtime',r['codex_sha256'])
 variants={'complete_large':['fixture-provider','bulk'],'stream_complete':['fixture-provider','streaming-boundary'],'stream_incomplete':['fixture-provider','streaming-boundary','incomplete-stream']}
 if r.get('completion_observer'):variants={k:[*v,'observe'] for k,v in variants.items()}
 args=['docker','--host=unix://'+r['socket'],'run','--rm','--pull=never','--network=none','--read-only','--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges:true','--pids-limit=32','--cpus=1','--memory=2g','--memory-swap=2g','--tmpfs','/tmp:rw,nosuid,size=128m,mode=1777','--mount','type=bind,src='+str(out/'runtime')+',dst=/runtime,readonly','--mount','type=bind,src='+str(public)+',dst=/public,readonly',r['image'],'python','-I','-B','/public/fixture.py',*variants[case]]
 before=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=time.process_time();p=subprocess.run(args,capture_output=True,text=True,timeout=40)
 (out/'CONTAINER_STDERR.txt').write_text(p.stderr)
 if p.returncode:raise RuntimeError('Fixture container failed; inspect external CONTAINER_STDERR.txt')
 value=json.loads(p.stdout);after=resource.getrusage(resource.RUSAGE_CHILDREN)
 posts=[x for x in value['requests'] if x.get('method')=='POST' and x.get('path','').endswith('/responses')];trace=value['execution_io'];connections=value['relay_transport']
 complete=case!='stream_incomplete'
 passed=trace['stdin_complete'] and len(posts)==1 and (trace['terminal_event']=='turn.completed')==complete and value['timed_out']!=complete and len(connections)>0 and sum(c.get('downstream_bytes',0) for c in connections)>0
 if r.get('completion_observer'):
  kinds={e['kind'] for e in value['service_boundary']['events'] if e['name']=='codex.sse_event'}
  passed=passed and 'response.output_text.delta' in kinds and ('response.completed' in kinds)==complete
 if case=='complete_large':passed=passed and trace['stdin_bytes_written']==150020 and posts[0]['input_end_marker_seen']
 value.update(case=case,passed=passed,network_none=True,host_auth_mounted=False,scientific_ledger_opened=False,measured_host_and_container_CPU_seconds=time.process_time()-cpu+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+value['measured_container_CPU_seconds'])
 (out/'RESULT.json').write_text(json.dumps(value,indent=2)+'\n')
 return {k:value[k] for k in ['case','passed','measured_host_and_container_CPU_seconds','provider_calls']}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);p.add_argument('--out',required=True);p.add_argument('--cert-directory',required=True);p.add_argument('--case',choices=['complete_large','stream_complete','stream_incomplete'],required=True);a=p.parse_args();v=run(a.runtime,a.out,a.cert_directory,a.case);print(json.dumps(v));raise SystemExit(0 if v['passed'] else 1)
