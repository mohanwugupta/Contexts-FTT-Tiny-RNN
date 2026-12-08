"""Explicit offline native-CLI compatibility test; never loads host auth."""
import argparse,json,os,resource,shutil,subprocess,time
from pathlib import Path
from experiments.cloud_role_runner_v1.docker import stage_runtime_source,IMAGE,SOCKETS
from experiments.cloud_role_runner_v1.contract import sha

def run(runtime_path,out,case):
 from experiments.cloud_role_runner_v1.runtime import load_pinned
 r=load_pinned(runtime_path);out=Path(out).resolve()
 if out.exists():raise ValueError('Fresh fixture output required')
 out.mkdir(mode=0o700,parents=True);public=out/'public';public.mkdir();public.chmod(0o755)
 stage_runtime_source(r['source'],out/'runtime',r['codex_sha256'])
 script=public/'fixture.py';shutil.copyfile(Path(__file__).with_name('native_protocol_fixture.py'),script);script.chmod(0o444)
 boundary=out/'runtime/completion_boundary.py';local_boundary=Path(__file__).resolve().parents[2]/'experiments/cloud_role_runner_v1/completion_boundary.py'
 if not boundary.exists():shutil.copyfile(local_boundary,boundary);boundary.chmod(0o444)
 elif sha(boundary)!=sha(local_boundary):raise ValueError('Pinned fixture boundary observer differs')
 variants={'complete_large':['fixture-provider','bulk'],'missing_terminal':['fixture-provider','missing-terminal'],'silent_upstream':['fixture-provider','silent-service'],'builtin_missing_route':['bulk'],'observer_stream_complete':['fixture-provider','streaming-boundary','otel-observer'],'observer_stream_incomplete':['fixture-provider','streaming-boundary','incomplete-stream','otel-observer'],'observer_reasoning_incomplete':['fixture-provider','streaming-boundary','incomplete-stream','reasoning-only','otel-observer'],'stream_complete':['fixture-provider','streaming-boundary'],'stream_incomplete':['fixture-provider','streaming-boundary','incomplete-stream'],'appserver_stream_complete':['fixture-provider','streaming-boundary','app-server-probe'],'appserver_stream_incomplete':['fixture-provider','streaming-boundary','incomplete-stream','app-server-probe']}
 args=['docker','--host=unix://'+r['socket'],'run','--rm','--pull=never','--network=none','--read-only','--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges:true','--pids-limit=32','--cpus=1','--memory=2g','--memory-swap=2g','--tmpfs','/tmp:rw,nosuid,size=128m,mode=1777','--mount','type=bind,src='+str(out/'runtime')+',dst=/runtime,readonly','--mount','type=bind,src='+str(script)+',dst=/fixture.py,readonly',r['image'],'python','-I','-B','/fixture.py',*variants[case]]
 before=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=time.process_time()
 p=subprocess.run(args,capture_output=True,text=True,timeout=40,check=True)
 value=json.loads(p.stdout);after=resource.getrusage(resource.RUSAGE_CHILDREN)
 value['measured_host_and_container_CPU_seconds']=time.process_time()-cpu+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+value['measured_container_CPU_seconds']
 posts=[x for x in value['requests'] if x.get('method')=='POST' and x.get('path')=='/responses'];trace=value['execution_io']
 if case=='complete_large':passed=value['returncode']==0 and trace['stdin_complete'] and trace['stdin_bytes_written']==150020 and trace['terminal_event']=='turn.completed' and len(posts)==1 and posts[0]['input_end_marker_seen']
 elif case.startswith('observer_'):
  boundary=value['service_boundary'];kinds={x.get('kind') for x in boundary['events']}
  complete=case=='observer_stream_complete';expected='response.reasoning_summary_text.delta' if 'reasoning' in case else 'response.output_text.delta'
  passed=len(posts)==1 and expected in kinds and ('response.completed' in kinds)==complete and value['timed_out']!=complete
 elif case in ['stream_complete','stream_incomplete','appserver_stream_complete','appserver_stream_incomplete']:
  phases={x.get('service_phase') for x in value['requests']}
  complete='incomplete' not in case
  passed=trace['stdin_complete'] and len(posts)==1 and 'partial_output_sent' in phases and 'heartbeats_sent' in phases and value['timed_out']!=complete
  if case.startswith('appserver'):passed=passed and value['boundary']['notification_counts'].get('item/agentMessage/delta',0)>0 and (value['boundary']['terminal_status']=='completed')==complete
  else:passed=passed and (trace['terminal_event']=='turn.completed')==complete
 elif case=='missing_terminal':passed=value['protocol_error']['stage']=='cli_retry' and trace['retry_announced'] and len(posts)==1 and not value['timed_out']
 elif case=='builtin_missing_route':passed=not value['timed_out'] and value['protocol_error'] is not None and value['protocol_error']['stage']=='cli_retry' and len(posts)==0 and any(x['path']=='/api/codex/accounts/check' for x in value['requests'])
 else:passed=value['timed_out'] and trace['stdin_complete'] and trace['terminal_event'] is None and len(posts)==1
 value.update(case=case,passed=passed,network_none=True,host_auth_mounted=False,scientific_ledger_opened=False)
 (out/'RESULT.json').write_text(json.dumps(value,indent=2)+'\n')
 return {k:value[k] for k in ['case','passed','measured_host_and_container_CPU_seconds','provider_calls']}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);p.add_argument('--out',required=True);p.add_argument('--case',choices=['complete_large','missing_terminal','silent_upstream','builtin_missing_route','stream_complete','stream_incomplete','appserver_stream_complete','appserver_stream_incomplete','observer_stream_complete','observer_stream_incomplete','observer_reasoning_incomplete'],required=True);a=p.parse_args()
 v=run(a.runtime,a.out,a.case);print(json.dumps(v));raise SystemExit(0 if v['passed'] else 1)
