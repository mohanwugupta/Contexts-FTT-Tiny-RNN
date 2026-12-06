"""Separate bounded reference workflow over exact saved candidate run/predict source."""
import json,shutil,time
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1.controller import LIMITS
from experiments.cloud_open_research_v1 import engine
from . import api,verification_worker
from .verification import driver_source


def audit_plan(program,parent,inputs,manifest,candidate,replicate):
 return dict(action='pilot',program=program,parent=parent,cpu_seconds=20,wall_seconds=45,request=dict(inputs=inputs,expected_artifacts=manifest,candidate_source_sha256=engine.sha_source(candidate['source']),replicate_id=replicate),reason='Independent checkpoint/prediction diagnostics',outcomes='Exact source/artifact identity, frozen readout, repetition and causality diagnostics')


def reference_experiment(destination,*,runtime_from,program_id='srn_context_gradient_v1'):
 out=Path(destination).resolve();previous_root=Path(runtime_from).resolve()
 if out.exists() or out.is_relative_to(previous_root):raise ValueError('Reference requires a new directory outside the scientific study')
 with api.database(previous_root) as db:row=db.execute('select value from open_programs where id=?',(program_id,)).fetchone()
 if row is None:raise ValueError('Saved reference program missing')
 candidate=json.loads(row[0])
 if program_id!='srn_context_gradient_v1':raise ValueError('Reference workflow currently supports the explicit saved SRN adapter only')
 previous=read(previous_root/'definition.json')
 out.mkdir(parents=True);root=out/'reference-run';root.mkdir()
 # Verify and copy only public scientific task inputs, never auth/runtime homes.
 names=[previous.get('human_protocol_file','HUMAN_PROTOCOL.json'),'TRAINING.json',previous.get('evaluation_file','EVALUATION.json')]
 expected=[previous['human_protocol_sha256'],previous['training_sha256'],previous['evaluation_sha256']]
 for name,h in zip(names,expected):
  p=previous_root/name
  if p.is_symlink() or not p.resolve().is_relative_to(previous_root) or sha(p)!=h:raise ValueError('Pinned task input changed')
  target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
 baseline=root/'source/experiments';baseline.mkdir(parents=True)
 shutil.copytree(Path(__file__).resolve().parents[1]/'worker_isolation_preflight_v1',baseline/'worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 from experiments.known_result_benchmark_v1.reproduction import readable_tree
 readable_tree(root/'source')
 d=dict(version='cloud-development-search-v1',new_run=True,output_root=str(root),numerical_image=previous['numerical_image'],dependencies=previous['dependencies'],human_protocol_file=names[0],human_protocol_sha256=expected[0],training_sha256=expected[1],evaluation_file=names[2],evaluation_sha256=expected[2],limits=dict(LIMITS,cpu_seconds=180,wall_seconds=300),finish_active_grace_seconds=0)
 write(root/'definition.json',d)
 write(out/'AUTHORIZATION.json',dict(scope='owner-requested-bounded-infrastructure-reference',scientific_study_restarted=False,maximum_CPU_seconds=180,maximum_wall_seconds=300,model_calls=0,configuration='original registered defaults; seed0, all five human task conditions; no sweep or retuning',prior_root=str(previous_root)))
 store=Store(root/'data',d['limits']);engine.install(store);store.control('running');store.set('started',time.time());deadline=store.get('started')+300
 write(root/'START.json',dict(started_at=store.get('started'),deadline=deadline,completion_grace_ends=deadline))
 write(root/'state.json',dict(status='running',phase='reference_workflow'))
 source_sha=engine.sha_source(candidate['source']);write(out/'SOURCE.json',dict(program=candidate,source_sha256=source_sha,task_hashes=dict(zip(names,expected)),numerical_image=d['numerical_image']))
 try:
  engine.register(store,candidate)
  plan=dict(action='pilot',program=candidate['id'],parent=None,cpu_seconds=60,wall_seconds=120,request=dict(seed=0,seeds=[0],conditions=['alternating_A','alternating_B','A_only','B_only','NoContext'],replicate_id='infrastructure-reference-v1'),reason='Scripted pipeline check, not scientific mechanism search',outcomes='Five complete100-presentation traces, persisted checkpoints and independently checked evaluation')
  trained=engine.run_job(root,d,store,plan,deadline)
  if not trained['passed']:raise RuntimeError('Reference training failed; receipts retained')
  jid=trained['job_id'];folder=engine.artifacts(root,jid);manifest=read(folder.parent/'ARTIFACTS.json')
  evaluated=engine.evaluate(root,d,store,trained,deadline)
  if evaluated['status']=='evaluation_failed':raise RuntimeError('Existing evaluator failed')
  driver=dict(id='independent_prediction_audit_v1',hypothesis='Checkpoint prediction is frozen and consistent',alternative='Mutation, leakage or nondeterministic readout',source=driver_source(candidate));engine.register(store,driver)
  inputs=[x['input'] for x in read(root/names[2])];audits=[]
  for i in range(2):
   result=engine.run_job(root,d,store,audit_plan(driver['id'],jid,inputs,manifest,candidate,'fresh-worker-'+str(i)),deadline)
   if not result['passed']:raise RuntimeError('Independent audit worker failed; receipts retained')
   audits.append(dict(job_id=result['job_id'],audit=read(engine.artifacts(root,result['job_id'])/'PREDICTION_AUDIT.json')))
  verification=api.verify(root,jid)
  checks=dict(complete_five_conditions=verification['validity']['schedule_complete']==5,protocol_pin=verification['validity']['protocol_pin_verified'] is True,generic=all(all(a['audit']['checks'].values()) for a in audits),architecture=all(a['audit']['architecture']['status']=='checked' and all(a['audit']['architecture']['checks'].values()) for a in audits),fresh_process_repeatability=verification_worker.same(audits[0]['audit']['probabilities'],audits[1]['audit']['probabilities']),parent_artifacts_unchanged=read(folder.parent/'ARTIFACTS.json')==manifest)
  # Revalidate all bytes on host, without loading checkpoints or candidate code.
  engine.artifacts(root,jid)
  standard_rows=read(engine.artifacts(root,evaluated['evaluation_job'])/'RETURN.json')['probabilities']
  checks['existing_evaluator_agrees']=verification_worker.same(standard_rows,audits[0]['audit']['probabilities'])
  report=api.report(root,[jid],out/'report');usage=store.totals()
  record=dict(schema='lab-reference-experiment-v1',passed=all(checks.values()),checks=checks,training_job=jid,evaluation=evaluated,audits=audits,verification=verification,report=report,CPU_accounting=usage,source_sha256=source_sha,model_calls=0,scientific_study_restarted=False,scope='Single scripted pipeline reference; neural training is real but not a scientific search, independent lab replicate or mechanism confirmation. Audit adapter covers designated checkpoint only.')
  write(out/'REFERENCE.json',record,True);store.control('stopped');write(root/'state.json',dict(status='completed' if record['passed'] else 'failed',phase='reference_workflow'))
  return dict(passed=record['passed'],record=str(out/'REFERENCE.json'),CPU_seconds=usage['cpu_seconds'],model_calls=0,scientific_study_restarted=False)
 except BaseException as e:
  write(out/'FAILED.json',dict(type=type(e).__name__,message=str(e),at=time.time()));store.control('stopped');write(root/'state.json',dict(status='failed',phase='reference_workflow'));raise
 finally:store.close()
