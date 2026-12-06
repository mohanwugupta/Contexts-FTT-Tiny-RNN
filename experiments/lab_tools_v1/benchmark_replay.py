"""Replay ONLY prospectively logged development jobs of the older recovery pilot.

No discovery/model calls, evaluation dispatch or heldout files/rows are read.
"""
import json
from pathlib import Path
from research_search.common import read,sha
from experiments.cloud_open_research_v1 import records,engine
from . import api,science


def replay(root,destination):
 root=Path(root).resolve();out=api.output_directory(destination,[root]);programs={};experiments=[];proposals=[];sources=[];jobs={};skipped=0;measurements=[]
 # Only sealed proposals nominate readable development jobs. Heldout work was
 # never proposed to agents and is deliberately outside this allowlist.
 for p in sorted((root/'research_records/proposals').glob('*.json')):
  v=records.unseal(p);plan=v['raw_plan'];request=plan.get('request',{})
  if isinstance(plan.get('request_json'),str):request=json.loads(plan['request_json'])
  if str(request.get('condition','')).startswith('heldout-'):skipped+=1;continue
  jid=v.get('job_id')
  if not jid:continue
  sources.append(dict(path=str(p.relative_to(root)),sha256=sha(p)))
  with api.database(root) as db:
   row=db.execute('select * from open_jobs where id=?',(jid,)).fetchone()
   program=db.execute('select value from open_programs where id=?',(plan['program'],)).fetchone()
  if row is None:continue
  job=dict(row);actual=json.loads(job['request'])
  if str(actual.get('request',{}).get('condition','')).startswith('heldout-'):raise ValueError('Development proposal points at withheld work')
  jobs[jid]=job;pv=json.loads(program[0]);programs[pv['id']]={k:pv[k] for k in ['id','hypothesis','alternative']}
  report=None
  if job['status']=='completed':
   folder=engine.artifacts(root,jid);manifest=read(folder.parent/'ARTIFACTS.json')
   if 'report.json' in manifest:report=read(folder/'report.json');sources.append(dict(path=str((folder/'report.json').relative_to(root)),sha256=manifest['report.json']));measurements.append(dict(job_id=jid,source=sources[-1],reported_measurements=report))
  d=request.get('research_design',{});notes=v.get('research_log',{})
  proposals.append(dict(experiment_id=v['experiment_id'],job_id=jid,program=plan['program'],timing=v['timing'],design=d,predictions=notes.get('predictions',[]),source=str(p.relative_to(root))))
  experiments.append(dict(job_id=jid,program=plan['program'],status=job['status'],proposal_ids=[v['experiment_id']]))
 unique={}
 for e in experiments:
  if e['job_id'] in unique:unique[e['job_id']]['proposal_ids']+=e['proposal_ids']
  else:unique[e['job_id']]=e
 experiments=list(unique.values());measurements=list({m['job_id']:m for m in measurements}.values())
 board=dict(programs=list(programs.values()),proposals=proposals,experiments=experiments,assessments=[])
 decisions=science.project(root,board,jobs);entry=api.export(out/'DEVELOPMENT_REPLAY.json',dict(schema='discovery-development-replay-v1',decisions=decisions,saved_development_reports=[dict(job_id=e['job_id'],execution_status=e['status']) for e in experiments],sources=sources,development_measurements=measurements,withheld_read=False,new_agent_calls=0,new_numerical_jobs=0,agent_discovery_performance='not newly measured; this is replay of existing development records',limits='Historical prose forecasts remain prose. No missing forecast is reconstructed from results. Heldout rows/vaults and reference answers are excluded.'))
 return dict(export=entry,development_jobs=len(experiments),proposal_entries=len(proposals),hypotheses=len(decisions['hypotheses']),withheld_read=False,new_agent_calls=0,new_numerical_jobs=0,discovery_performance='not newly measured')
