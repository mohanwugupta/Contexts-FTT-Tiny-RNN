"""Read-only projection of recognized, saved independent audit workers.

Missing or unsupported diagnostics remain explicit and do not stop a study.
"""
import json
from pathlib import Path
from research_search.common import read,sha
from experiments.cloud_open_research_v1 import engine
from . import verification_worker


def driver_source(candidate):
 return 'CANDIDATE_SOURCE = '+repr(candidate['source'])+'\n'+Path(verification_worker.__file__).read_text()


def saved_checks(root,jid):
 from .api import database
 root=Path(root)
 with database(root) as db:
  parent=db.execute('select program from open_jobs where id=?',(jid,)).fetchone()
  rows=db.execute("select j.id,j.status,j.request,p.value from open_jobs j join open_programs p on p.id=j.program where j.parent=? and j.program='independent_prediction_audit_v1' order by j.rowid",(jid,)).fetchall()
  if not rows:return dict(status='not_run',passed=None,workers=[],missing=['No saved independent prediction audit workers'])
  candidate_row=db.execute('select value from open_programs where id=?',(parent['program'],)).fetchone()
 candidate=json.loads(candidate_row[0]);expected_source=driver_source(candidate)
 folder=engine.artifacts(root,jid);manifest=read(folder.parent/'ARTIFACTS.json')
 definition=read(root/'definition.json');evaluation=root/definition.get('evaluation_file','EVALUATION.json')
 if sha(evaluation)!=definition['evaluation_sha256']:raise ValueError('Pinned evaluation input changed')
 inputs=[r['input'] for r in read(evaluation)];workers=[];accepted=[]
 for row in rows:
  spec=json.loads(row['request']);source=json.loads(row['value'])['source'];request=spec['request']
  if source!=expected_source or request.get('candidate_source_sha256')!=engine.sha_source(candidate['source']) or request.get('expected_artifacts')!=manifest or request.get('inputs')!=inputs:
   workers.append(dict(job_id=row['id'],status='unrecognized_provenance'));continue
  if row['status']!='completed':workers.append(dict(job_id=row['id'],status=row['status']));continue
  data=read(engine.artifacts(root,row['id'])/'PREDICTION_AUDIT.json');accepted.append(data)
  workers.append(dict(job_id=row['id'],status='checked',checks=data['checks'],architecture=data['architecture']))
 repeat=None if len(accepted)<2 else all(verification_worker.same(accepted[0]['probabilities'],a['probabilities']) for a in accepted[1:])
 complete=len(accepted)==len(rows) and len(accepted)>=2
 supported=all(a['architecture']['status']=='checked' for a in accepted)
 passed=complete and supported and repeat is True and all(all(a['checks'].values()) and all(a['architecture']['checks'].values()) for a in accepted)
 return dict(status='checked' if complete and supported else 'partial',passed=passed if complete and supported else None,workers=workers,fresh_process_repeatability=repeat,missing=[] if complete and supported else ['Two recognized completed workers and a supported architecture adapter required for complete diagnostic coverage'],scope='Finite diagnostic probes only; not scientific success or formal arbitrary-code verification')
