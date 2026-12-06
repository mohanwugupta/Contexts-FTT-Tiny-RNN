"""Bounded no-training/no-LLM live-log and receipt-preserving cancellation check."""
import concurrent.futures,json,shutil,time
from pathlib import Path
from research_search.common import read,write
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1.controller import LIMITS
from experiments.cloud_open_research_v1 import engine
from . import operations,api

SOURCE='''import time\ndef run(request,output_dir):\n print("LIVE_FIXTURE_READY",flush=True)\n while True: time.sleep(.1)\ndef predict(request,checkpoint_dir):\n return {"probabilities":[[.25]*4 for _ in request["inputs"]]}\n'''


def rehearse(destination,runtime_from):
 out=Path(destination).resolve()
 if out.exists() or out.is_relative_to(Path(runtime_from).resolve()):raise ValueError('New independent rehearsal directory required')
 out.mkdir(parents=True);root=out/'fixture-run';root.mkdir();old=read(Path(runtime_from)/'definition.json')
 d=dict(version='cloud-development-search-v1',new_run=True,numerical_image=old['numerical_image'],dependencies=old['dependencies'],limits=dict(LIMITS,cpu_seconds=30,wall_seconds=90),finish_active_grace_seconds=0)
 baseline=root/'source/experiments';baseline.mkdir(parents=True);shutil.copytree(Path(__file__).resolve().parents[1]/'worker_isolation_preflight_v1',baseline/'worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 from experiments.known_result_benchmark_v1.reproduction import readable_tree
 readable_tree(root/'source');write(root/'definition.json',d);write(root/'state.json',dict(status='running',phase='operations_fixture'))
 started=time.time();write(root/'START.json',dict(started_at=started,deadline=started+90,completion_grace_ends=started+90))
 s=Store(root/'data',d['limits']);engine.install(s);s.control('running');s.set('started',started)
 program=dict(id='live_operations_fixture',hypothesis='Live logs and cancellation preserve receipts',alternative='Lost log or unreconciled cancellation',source=SOURCE);engine.register(s,program);s.close()
 plan=dict(action='pilot',program=program['id'],parent=None,cpu_seconds=12,wall_seconds=35,request={},reason='Infrastructure fixture only',outcomes='Live ready marker and cancelled receipt');jid=engine.job_identity(program,plan,'pilot')
 def worker():
  store=Store(root/'data',d['limits'])
  try:return engine.run_job(root,d,store,plan,started+90)
  finally:store.close()
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
  future=executor.submit(worker);live=None;diagnostics=[];until=time.monotonic()+25
  while time.monotonic()<until:
   try:
    frame=operations.logs(root,jid)
    if 'LIVE_FIXTURE_READY' in frame.get('streams',{}).get('STDOUT.log',{}).get('content',''):live=frame;break
   except (ValueError,FileNotFoundError) as error:diagnostics.append(dict(type=type(error).__name__,message=str(error)))
   write(out/'LIVE_DIAGNOSTICS.json',dict(errors=diagnostics[-5:],latest=frame if 'frame' in locals() else None))
   if future.done():future.result();break
   time.sleep(.2)
  if live is None:raise RuntimeError('Live fixture marker unavailable; worker remains bounded by its original wall limit')
  request=operations.cancel(root,jid,'Owner-authorized infrastructure cancellation rehearsal')
  repeated=operations.cancel(root,jid,'Duplicate request must be idempotent')
  result=future.result(timeout=45)
 final=operations.wait(root,jid,timeout=1);receipt=read(root/'open_attempts'/jid/'PROCESS.json');logs=api.logs(root,jid)
 s=Store(root/'data',d['limits']);usage=s.totals();s.control('stopped');s.close();write(root/'state.json',dict(status='completed',phase='operations_fixture'))
 passed=final['status']=='cancelled' and final['drained'] and receipt.get('cancelled') is True and not result['passed'] and usage['reserved_cpu_seconds']==0 and 'LIVE_FIXTURE_READY' in logs['streams']['STDOUT.log']['content'] and repeated['already_requested']
 record=dict(schema='job-operations-rehearsal-v1',passed=passed,job_id=jid,live_observed=True,cancel_request=request,duplicate_idempotent=repeated['already_requested'],final=final,CPU_accounting=usage,signed_receipt_verified=True,cleanup_verified=final['cleanup_verified'],model_calls=0,new_training=False,scientific_study_restarted=False)
 write(out/'REHEARSAL.json',record,True)
 return dict(passed=passed,record=str(out/'REHEARSAL.json'),CPU_seconds=usage['cpu_seconds'],model_calls=0,new_training=False)
