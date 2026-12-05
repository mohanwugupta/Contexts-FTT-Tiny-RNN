"""Persistent sequential supervisor. Never retries a failed arm or clears holds."""
import argparse,json,os,random,subprocess,sys,time
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.queue import worker_lock
from .launch import known_resources,prepare_arm

def live(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.exists() and p.read_text().split(') ')[1].split()[0]!='Z'

def run(pair):
 pair=Path(pair).resolve();project=Path(__file__).resolve().parents[2]
 with worker_lock(pair/'supervisor'):
  config=read(pair/'PAIR.json')
  if (pair/'SUPERVISOR_START.json').exists():raise ValueError('This pair was already started; no automatic replay')
  write(pair/'SUPERVISOR_START.json',dict(at=time.time(),pid=os.getpid(),source_commit=config['source_commit']),True)
  previous=pair/'quota-control';expected={'inherited_unknown_preflight_CPU':200}
  try:
   for index,arm in enumerate(config['order']):
    resources=known_resources(previous,expected)
    root=pair/arm
    d=prepare_arm(root,arm,resources,config['allocation_per_arm'],config['backup_repository'],config['backup_branch'],owner_instruction=config.get('owner_instruction'),closed_output_continuation=config.get('closed_output_continuation',False),window_seconds=config.get('arm_window_seconds',7200))
    write(root/'research_records/pair/PILOT.json',config,True)
    if (pair/'PRIOR_UNKNOWN_USAGE_HOLDS.json').exists():write(root/'research_records/pair/PRIOR_UNKNOWN_USAGE_HOLDS.json',read(pair/'PRIOR_UNKNOWN_USAGE_HOLDS.json'),True)
    oldpointer=Path('/workspace/CURRENT_CLOUD_OPEN_RUN.json')
    if index==0 and oldpointer.exists():write(pair/'PREVIOUS_RUN_POINTER.json',read(oldpointer),True)
    write(oldpointer,dict(at=time.time(),root=str(root),checkout=str(project),analysis_checkout=str(project),protocol='srn-scaffolding-ab-pair-v1',pair_root=str(pair),arm=arm,order=config['order'],weekly_ceiling=75,dispatch_stop=73,backup_branch=config['backup_branch'],source_commit=config['source_commit']))
    command=[sys.executable,'-m','experiments.srn_scaffolding_ab_v1.launch','--run-arm',str(root)]
    environment=dict(os.environ,PYTHONPATH=str(project)+':'+str(project/'src'))
    with (root/'CONTROLLER.log').open('xb') as log:
     child=subprocess.Popen(command,cwd=project,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(root/'LAUNCH.json',dict(at=time.time(),pid=child.pid,command=command,arm=arm,pair_root=str(pair)),True)
    companion=None
    while child.poll() is None:
     heartbeat=read(root/'HEARTBEAT.json') if (root/'HEARTBEAT.json').exists() else None
     state=read(root/'state.json') if (root/'state.json').exists() else None
     write(pair/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),arm=arm,controller_pid=child.pid,controller_live=live(child.pid),controller_heartbeat=heartbeat,state=state,companion_pid=companion,companion_live=live(companion) if companion else None,phase='active',weekly_ceiling=75,dispatch_stop=73))
     if companion is None and heartbeat and (root/'START.json').exists():
      from experiments.srn_human_matched_v1.launch import start_companion
      companion=start_companion(root,project,suffix='ab1')
     time.sleep(5)
    if child.returncode!=0 or not (root/'FINISHED.json').exists():raise RuntimeError('Arm failed; no automatic retry or next-arm launch: '+arm)
    finished=read(root/'FINISHED.json')
    if finished.get('status')!='completed':raise RuntimeError('Arm did not complete: '+arm)
    # Newly unknown calls/CPU are never silently inherited into another arm.
    resources=known_resources(root,expected)
    write(pair/(arm+'-COMPLETE.json'),dict(at=time.time(),root=str(root),finish_sha256=sha(root/'FINISHED.json'),resources=resources,backup=read(root/'DURABLE_BACKUP.json')),True)
    if companion:
     # The service exits naturally once its finished controller is observed.
     for _ in range(6):
      if not live(companion):break
      time.sleep(5)
    previous=root
   write(pair/'FINISHED.json',dict(at=time.time(),status='completed',arms=config['order'],weekly_ceiling=75,dispatch_stop=73,scientific_interpretation='unassessed; independent comparison pending',final_resources=resources),True)
   write(pair/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),phase='completed',controller_live=False))
  except BaseException as error:
   write(pair/'BLOCKED.json',dict(at=time.time(),error_type=type(error).__name__,error=str(error),no_automatic_retry=True,prior_work_retained=True),True)
   write(pair/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),phase='blocked',error_type=type(error).__name__))
   raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pair',required=True);a=p.parse_args();run(a.pair)
