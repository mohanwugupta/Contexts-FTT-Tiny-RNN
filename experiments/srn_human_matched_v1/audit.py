"""Bounded host arithmetic; incomplete scientific evidence never halts the lab."""
from pathlib import Path
from research_search.common import read,sha,write
from .protocol import score_trace


def audit_job(root,definition,job_id,manifest):
 root=Path(root);folder=root/'open_attempts'/job_id/'artifacts';name='human_sequence_trace.json';path=folder/name
 report=dict(status='unavailable',full_behavioral_target_verified=False,reason='Human sequence trace not supplied; pilot/diagnostic retained')
 try:
  protocol=root/definition['human_protocol_file']
  if sha(protocol)!=definition['human_protocol_sha256']:raise ValueError('Human protocol changed')
  if name in manifest:
   if path.is_symlink() or path.stat().st_size>32*1024**2 or sha(path)!=manifest[name]:raise ValueError('Invalid trace identity or byte bound')
   trace=read(path);report=score_trace(trace,read(protocol));report['trace_sha256']=manifest[name]
   report['raw_trial_metadata']={t['trial_id']:{k:t.get(k) for k in ['config_id','configuration_id','configuration']} for t in (trace.get('trials',[]) if isinstance(trace,dict) and isinstance(trace.get('trials'),list) else []) if isinstance(t,dict) and isinstance(t.get('trial_id'),str)}
 except (ValueError,TypeError,KeyError,OSError,RecursionError,OverflowError) as error:report=dict(status='unavailable',reason=str(error)[:600],full_behavioral_target_verified=False)
 destination=root/'human_protocol_audits'/(job_id+'.json');write(destination,report,True)
 return dict(status=report['status'],source=str(destination.relative_to(root)),sha256=sha(destination),trials=len(report.get('trials',[])),complete_schedules=sum(t.get('schedule_complete',False) for t in report.get('trials',[])),full_behavioral_target_verified=False,notice='Coverage/host CE, not a success verdict; incomplete evidence is advisory')
