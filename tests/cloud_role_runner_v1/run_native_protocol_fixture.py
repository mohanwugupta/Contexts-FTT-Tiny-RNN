"""Explicit offline native-CLI compatibility test; never loads host auth."""
import argparse,json,os,resource,shutil,subprocess,time
from pathlib import Path
from experiments.cloud_role_runner_v1.docker import stage_runtime_source,IMAGE,SOCKETS
from experiments.cloud_role_runner_v1.contract import sha

def run(runtime_path,out,case):
 r=json.loads(Path(runtime_path).read_text());out=Path(out).resolve()
 if out.exists():raise ValueError('Fresh fixture output required')
 if not IMAGE.fullmatch(r['image']) or r['socket'] not in SOCKETS or not all(sha(Path(r['source'])/name)==identity for name,identity in r['source_hashes'].items()):raise ValueError('Pinned runtime changed')
 out.mkdir(mode=0o700,parents=True);public=out/'public';public.mkdir();public.chmod(0o755)
 stage_runtime_source(r['source'],out/'runtime',r['codex_sha256'])
 script=public/'fixture.py';shutil.copyfile(Path(__file__).with_name('native_protocol_fixture.py'),script);script.chmod(0o444)
 variants={'complete_large':['fixture-provider','bulk'],'missing_terminal':['fixture-provider','missing-terminal'],'silent_upstream':['fixture-provider','silent-service'],'builtin_missing_route':['bulk']}
 args=['docker','--host=unix://'+r['socket'],'run','--rm','--pull=never','--network=none','--read-only','--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges:true','--pids-limit=128','--memory=1g','--tmpfs','/tmp:rw,nosuid,size=128m,mode=1777','--mount','type=bind,src='+str(out/'runtime')+',dst=/runtime,readonly','--mount','type=bind,src='+str(script)+',dst=/fixture.py,readonly',r['image'],'python','-I','-B','/fixture.py',*variants[case]]
 before=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=time.process_time()
 p=subprocess.run(args,capture_output=True,text=True,timeout=40,check=True)
 value=json.loads(p.stdout);after=resource.getrusage(resource.RUSAGE_CHILDREN)
 value['measured_host_and_container_CPU_seconds']=time.process_time()-cpu+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+value['measured_container_CPU_seconds']
 posts=[x for x in value['requests'] if x['method']=='POST'];trace=value['execution_io']
 if case=='complete_large':passed=value['returncode']==0 and trace['stdin_complete'] and trace['stdin_bytes_written']==150020 and trace['terminal_event']=='turn.completed' and len(posts)==1 and posts[0]['input_end_marker_seen']
 elif case=='missing_terminal':passed=value['protocol_error']['stage']=='cli_retry' and trace['retry_announced'] and len(posts)==1 and not value['timed_out']
 elif case=='builtin_missing_route':passed=not value['timed_out'] and value['protocol_error'] is not None and value['protocol_error']['stage']=='cli_retry' and len(posts)==0 and any(x['path']=='/api/codex/accounts/check' for x in value['requests'])
 else:passed=value['timed_out'] and trace['stdin_complete'] and trace['terminal_event'] is None and len(posts)==1
 value.update(case=case,passed=passed,network_none=True,host_auth_mounted=False,scientific_ledger_opened=False)
 (out/'RESULT.json').write_text(json.dumps(value,indent=2)+'\n')
 return {k:value[k] for k in ['case','passed','measured_host_and_container_CPU_seconds','provider_calls']}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);p.add_argument('--out',required=True);p.add_argument('--case',choices=['complete_large','missing_terminal','silent_upstream','builtin_missing_route'],required=True);a=p.parse_args()
 v=run(a.runtime,a.out,a.case);print(json.dumps(v));raise SystemExit(0 if v['passed'] else 1)
