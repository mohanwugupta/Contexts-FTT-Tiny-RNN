"""No-LLM full saved-data rehearsal; optional pinned-image CPU-only transport fixture."""
import json,shutil,time,contextlib
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1.controller import LIMITS
from experiments.cloud_open_research_v1 import engine
from experiments.srn_human_matched_v1.protocol import protocol
from . import api,reference

def rehearse(destination,*,runtime_from=None):
 out=Path(destination).resolve()
 if out.exists():raise ValueError('Rehearsal requires a new directory')
 out.mkdir(parents=True);root=out/'fixture-run';root.mkdir();p=protocol();write(root/'HUMAN_PROTOCOL.json',p)
 d=dict(version='cloud-development-search-v1',new_run=True,output_root=str(root),human_protocol_file='HUMAN_PROTOCOL.json',human_protocol_sha256=sha(root/'HUMAN_PROTOCOL.json'),limits=dict(LIMITS,cpu_seconds=60,wall_seconds=120),finish_active_grace_seconds=0)
 if runtime_from:
  previous=read(Path(runtime_from)/'definition.json');d.update(numerical_image=previous['numerical_image'],dependencies=previous['dependencies'])
  baseline=root/'source/experiments';baseline.mkdir(parents=True);source=Path(__file__).resolve().parents[1]/'worker_isolation_preflight_v1'
  shutil.copytree(source,baseline/'worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
  from experiments.known_result_benchmark_v1.reproduction import readable_tree
  readable_tree(root/'source')
 write(root/'definition.json',d);store=Store(root/'data',d['limits']);engine.install(store);store.control('running');store.set('started',time.time());write(root/'START.json',dict(started_at=store.get('started'),deadline=store.get('started')+120,completion_grace_ends=store.get('started')+120))
 write(root/'state.json',dict(status='running',phase='analytical_rehearsal'));jobs=[];before_cpu=time.process_time()
 program=dict(id='analytical_fixture',hypothesis='Known CE and boundary arithmetic',alternative='Broken transport or scorer',source=Path(reference.__file__).read_text());engine.register(store,program)
 try:
  for i,delta in enumerate([0,.2]):
   plan=dict(action='pilot',program=program['id'],parent=None,cpu_seconds=12,wall_seconds=45,request=dict(delta=delta,replicate_id='fixture-'+str(i)),reason='Analytical fixture, no neural training',outcomes='Complete trace and known CE boundaries')
   jid=engine.job_identity(program,plan,'pilot')
   if runtime_from:
    result=engine.run_job(root,d,store,plan,store.get('started')+120)
    if not result['passed']:raise RuntimeError('CPU-only rehearsal worker failed; saved receipts retained')
   else:
    folder=root/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)

    with (folder/'STDOUT.log').open('w') as stream,contextlib.redirect_stdout(stream):reference.run(dict(plan['request'],provided_human_protocol=p),folder)
    write(folder/'RETURN.json',dict(fixture=True,neural_training=False));write(folder.parent/'ARTIFACTS.json',{f.name:sha(f) for f in folder.iterdir()})
    result=dict(job_id=jid,passed=True,fixture=True,neural_training=False)
    store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',(jid,program['id'],'pilot',None,'completed','synthetic-no-worker-'+str(i),json.dumps(plan),json.dumps(result)));store.db.commit()
   jobs.append(jid)
  store.control('stopped');write(root/'state.json',dict(status='completed',phase='analytical_rehearsal'))
  usage=store.totals()
 finally:store.close()
 log_result=api.logs(root,jobs[0]);status_result=api.status(root);assert status_result['state']['status']=='completed'
 data=api.results(root,jobs[0],out/'results');verification=api.verify(root,jobs[0]);comparison=api.compare(root,jobs[0],root,jobs[1],keys=['seed','condition','initial_parameter_sha256','reset_policy','config_id']);report=api.report(root,jobs,out/'report')
 assert all(abs(t['mean_absolute_boundary']-.002)<1e-12 and abs(t['mean_signed_boundary']+.002)<1e-12 for t in verification['behavior']['trial_summaries'])
 assert len(comparison['matched'])==5 and not comparison['ambiguous']
 # Exact completed-job identity remains stable and reuses saved execution.
 planned=api.run(root,plan,dry_run=True);assert planned['reused']
 result=dict(schema='lab-rehearsal-v1',passed=True,root=str(root),jobs=jobs,model_calls=0,neural_training=False,optimizer_updates=0,real_contained_worker=bool(runtime_from),CPU_accounting=usage,host_analysis_CPU_seconds=time.process_time()-before_cpu,known_boundary_absolute=.002,known_boundary_signed=-.002,matched_trials=len(comparison['matched']),stable_completed_job_reused=True,results=data,verification=verification,comparison=comparison,report=report,scope='Analytical synthetic probabilities; workflow/scorer rehearsal, not scientific replication or evidence of agent reasoning quality')
 write(out/'REHEARSAL.json',result,True);return dict(passed=True,record=str(out/'REHEARSAL.json'),real_contained_worker=bool(runtime_from),model_calls=0,neural_training=False,report=report['markdown'])
