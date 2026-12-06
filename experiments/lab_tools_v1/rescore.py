"""Versioned standalone readout of an exact saved checkpoint; no training/LLM calls."""
import json,shutil,time
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1.controller import LIMITS
from experiments.cloud_open_research_v1 import engine,records
from experiments.cloud_open_research_v1.contract import score_predictions
from . import api


def rescore(root,jid,destination,*,evaluation=None,version='development-rescore-v1'):
 if not isinstance(version,str) or not version.strip():raise ValueError('Evaluator version name required')
 root=Path(root).resolve();out=Path(destination).resolve()
 if out.exists() or out.is_relative_to(root):raise ValueError('Rescore requires a new output directory outside original study')
 parent=api.job(root,jid)
 if parent['status']!='completed':raise ValueError('Only completed saved checkpoints may be rescored')
 folder=engine.artifacts(root,jid);manifest=read(folder.parent/'ARTIFACTS.json');definition=read(root/'definition.json')
 if not engine.prediction_readiness(root,dict(job_id=jid))['ready']:raise ValueError('No saved prediction checkpoint')
 with api.database(root) as db:program=json.loads(db.execute('select value from open_programs where id=?',(parent['program'],)).fetchone()[0])
 original_eval=root/definition.get('evaluation_file','EVALUATION.json')
 if evaluation is None and sha(original_eval)!=definition['evaluation_sha256']:raise ValueError('Original evaluator data changed')
 path=Path(evaluation) if evaluation else original_eval
 # Explicit caller-supplied public assay only. Never discover/private heldout data.
 if any(x.lower() in ['.aws','.codex','private','credentials'] or 'vault' in x.lower() for x in path.parts):raise ValueError('Private/auth/vault paths are not a rescore input')
 cases=read(path)
 if not isinstance(cases,list) or not cases or any(not isinstance(c,dict) or not isinstance(c.get('input'),dict) or type(c.get('label')) is not int or c['label'] not in range(4) for c in cases):raise ValueError('Explicit labeled four-class evaluation cases required')
 out.mkdir(parents=True);run=out/'assay-run';run.mkdir();dest=run/'open_attempts'/jid/'artifacts';dest.parent.mkdir(parents=True);shutil.copytree(folder,dest)
 for p in dest.rglob('*'):
  if p.is_file() and sha(p)!=manifest[str(p.relative_to(dest))]:raise ValueError('Checkpoint changed while copying')
 write(dest.parent/'ARTIFACTS.json',manifest,True)
 source=run/'source/experiments';source.mkdir(parents=True);shutil.copytree(Path(__file__).resolve().parents[1]/'worker_isolation_preflight_v1',source/'worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 from experiments.known_result_benchmark_v1.reproduction import readable_tree
 readable_tree(run/'source');write(run/'EVALUATION.json',cases,True)
 d=dict(version='cloud-development-search-v1',new_run=True,output_root=str(run),numerical_image=definition['numerical_image'],dependencies=definition['dependencies'],limits=dict(LIMITS,cpu_seconds=60,wall_seconds=150),finish_active_grace_seconds=0)
 write(run/'definition.json',d,True);started=time.time();deadline=started+150
 write(run/'START.json',dict(started_at=started,deadline=deadline,completion_grace_ends=deadline),True);write(run/'state.json',dict(status='running',phase='standalone_rescore'))
 write(out/'AUTHORIZATION.json',dict(scope='explicit-standalone-checkpoint-rescore',original_study_restarted=False,maximum_CPU_seconds=60,maximum_wall_seconds=150,training_authorized=False,model_calls=0),True)
 source_record=dict(original_root=str(root),original_job=jid,original_manifest_sha256=sha(folder.parent/'ARTIFACTS.json'),checkpoint_files=manifest,program_source_sha256=engine.sha_source(program['source']),evaluator_version=version,evaluator_code_sha256=sha(Path(engine.__file__)),evaluator_files={n:sha(Path(engine.__file__).parent/n) for n in ['engine.py','contract.py','transport.py','child.py','supervisor.py']},assay_driver_sha256=sha(Path(__file__)),numerical_image=d['numerical_image'],dataset_copy_sha256=sha(run/'EVALUATION.json'),dataset_sha256=sha(path),dataset_input=str(path.resolve()),default_dataset=evaluation is None)
 write(out/'PROVENANCE.json',source_record,True)
 store=Store(run/'data',d['limits']);engine.install(store);store.control('running');store.set('started',started);engine.register(store,program)
 # Imported parent is not charged/countable as new training in this assay.
 store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',(jid,program['id'],'imported_checkpoint',None,'completed','imported-parent-no-new-CPU',json.dumps({}),json.dumps(dict(imported=True,source=source_record))));store.db.commit()
 results=[]
 try:
  for repeat in range(2):
   plan=dict(action='pilot',program=program['id'],parent=jid,cpu_seconds=20,wall_seconds=45,request=dict(inputs=[c['input'] for c in cases],rescore_version=version,readout_repeat=repeat),reason='Fresh-process frozen checkpoint readout',outcomes='Versioned development assay, not training or confirmation')
   result=engine.run_job(run,d,store,plan,deadline,mode='evaluate')
   if not result['passed']:raise RuntimeError('Rescore worker failed/cancelled; receipts and artifacts retained')
   output=read(engine.artifacts(run,result['job_id'])/'RETURN.json');predictions=output.get('probabilities',[]);scores=score_predictions(predictions,[c['label'] for c in cases]);results.append(dict(job_id=result['job_id'],scores=scores,probabilities=predictions))
  from .verification_worker import same
  engine.artifacts(root,jid);engine.artifacts(run,jid)
  record=dict(schema='checkpoint-rescore-v1',provenance=source_record,results=results,fresh_process_repeatable=same(results[0]['probabilities'],results[1]['probabilities']),parent_artifacts_unchanged=True,CPU_accounting=store.totals(),model_calls=0,new_training=False,scientific_study_restarted=False,confirmation=False,training_policy='Readout only; arbitrary predict-code purity is not formally verified',scope='New versioned readout only. Development data remain development data; repeated readouts are not independent training replicates.')
  records.seal(out/'RESCORE.json',record);store.control('stopped');write(run/'state.json',dict(status='completed',phase='standalone_rescore'))
  return dict(record=str(out/'RESCORE.json'),fresh_process_repeatable=record['fresh_process_repeatable'],CPU_seconds=record['CPU_accounting']['cpu_seconds'],model_calls=0,new_training=False,original_study_restarted=False)
 except BaseException as error:
  write(out/'FAILED.json',dict(type=type(error).__name__,message=str(error),at=time.time()));store.control('stopped');write(run/'state.json',dict(status='failed',phase='standalone_rescore'));raise
 finally:store.close()
