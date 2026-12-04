"""Dependency-checked companion launch; never starts or retries model work."""
import os,subprocess,time
from pathlib import Path
from research_search.common import read,write
from research_search.orchestration.queue import worker_lock


def start_companion(root,checkout,*,suffix='v2'):
 root=Path(root).resolve();checkout=Path(checkout).resolve()
 if not (root/'START.json').is_file() or not (root/'HEARTBEAT.json').is_file():raise ValueError('Controller START and live heartbeat required before companion launch')
 start=read(root/'START.json');heartbeat=read(root/'HEARTBEAT.json');process=Path('/proc')/str(heartbeat['pid'])/'stat'
 if time.time()>=start['completion_grace_ends'] or time.time()-heartbeat['at']>120 or not process.exists() or process.read_text().split(') ')[1].split()[0]=='Z':raise ValueError('Live controller under original window required')
 if not suffix.isalnum():raise ValueError('Safe launch identity required')
 base=root/'research_records/evidence_tables_v1'
 with worker_lock(base/'dispatcher'):pass
 command=['/workspace/.contexts-ftt-tiny-rnn-venv/bin/python','-m','experiments.cloud_open_research_v1.table_companion','--run',str(root),'--stop-file',str(root/'research_records/decision_support_v1/STOP_COMPANION')]
 fd=os.open(root/('COMPANION-'+suffix+'.log'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,'wb') as log:p=subprocess.Popen(command,cwd=checkout,env=dict(os.environ,PYTHONPATH=str(checkout)+':'+str(checkout/'src')),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 write(base/('SERVICE_LAUNCH-'+suffix+'.json'),dict(at=time.time(),pid=p.pid,command=command,source_checkout=str(checkout),deadline=start['completion_grace_ends'],controller_pid=heartbeat['pid'],START_verified_before_launch=True,model_calls=0,numerical_jobs=0),True)
 return p.pid
