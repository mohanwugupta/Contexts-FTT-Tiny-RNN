"""One pinned run manifest; points at authorities rather than duplicating records."""
from pathlib import Path
from research_search.common import write,sha
from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy

def save(root,definition,filename='RUN_MANIFEST.json'):
 root=Path(root)
 from .tasks import Task
 from .scientific_skills import task_identity
 task=Task.load(root,definition['task_manifest']) if definition.get('task_manifest') else None
 skills=task_identity(task) if task else None
 if skills is not None:definition['scientific_skills']=skills
 value=dict(version='lab-run-manifest-v1',task=definition.get('task_manifest'),resource_policy=ResourcePolicy.from_definition(definition).definition(),resource_limits=definition['limits'],lifecycle='experiments.cloud_open_research_v1.lifecycle',evidence_interface='experiments.cloud_open_research_v1.evidence_service',status_interface='experiments.cloud_open_research_v1.status',authorities=dict(execution_and_usage='data/campaign.sqlite',predictions_and_outcomes='research_records',actual_exposure='requests, replies and open_rounds',derived_tables='research_records/evidence_tables_v1',memory='research_records/question_evidence_v1',scientific_judgments='research_records/interpretations'),protected_files={n:sha(root/n) for n in ['TASK.json','TRAINING.json','EVALUATION.json','PRIOR_EVIDENCE.json','HUMAN_PROTOCOL.json'] if (root/n).exists()},source_pins={k:definition[k] for k in ['controller_hashes','open_source_hashes','source_hashes','runtime_sha256','scaffolding_source_hashes','toolkit_source_hashes'] if k in definition},confirmation_authorized=False)
 if definition.get('decision_loop_version'):
  value['decision_loop_version']=definition['decision_loop_version'];value['authorities']['analysis_handoffs']='research_records/decision_loop_v1'
 if definition.get('question_fidelity_version'):value['question_fidelity_version']=definition['question_fidelity_version']
 if definition.get('deterministic_analysis_version'):value['deterministic_analysis_version']=definition['deterministic_analysis_version']
 if skills is not None:value['scientific_skills']=skills
 path=root/filename;write(path,value,True)
 return dict(file=path.name,sha256=sha(path),version=value['version'])


def validate(root,definition):
 from research_search.common import read
 if definition.get('runtime_sha256') and sha(definition['runtime'])!=definition['runtime_sha256']:raise ValueError('Pinned role runtime definition changed')
 from .owner_successor import validate_worker_source_permissions
 validate_worker_source_permissions(root,definition)
 root=Path(root).resolve();ref=definition['run_manifest'];p=(root/ref['file']).resolve()
 if not p.is_relative_to(root) or sha(p)!=ref['sha256']:raise ValueError('Pinned run manifest changed')
 value=read(p)
 if value['resource_policy']!=ResourcePolicy.from_definition(definition).definition():raise ValueError('Resource policy differs from manifest')
 if value['resource_limits']!=definition['limits']:raise ValueError('Resource limits differ from manifest')
 if value['task']!=definition.get('task_manifest'):raise ValueError('Task differs from manifest')
 if value.get('deterministic_analysis_version')!=definition.get('deterministic_analysis_version'):raise ValueError('Deterministic analysis differs from manifest')
 if value.get('question_fidelity_version')!=definition.get('question_fidelity_version'):raise ValueError('Question fidelity differs from manifest')
 if value.get('decision_loop_version')!=definition.get('decision_loop_version'):raise ValueError('Decision loop differs from manifest')
 for name,identity in value['protected_files'].items():
  if sha(root/name)!=identity:raise ValueError('Protected run input changed: '+name)
 if value.get('scientific_skills')!=definition.get('scientific_skills'):raise ValueError('Scientific skills differ from manifest')
 if value.get('scientific_skills') is not None:
  from .tasks import Task
  from .scientific_skills import task_identity
  if task_identity(Task.load(root,definition['task_manifest']))!=value['scientific_skills']:raise ValueError('Scientific skills differ from pinned task')
 for name,pins in value['source_pins'].items():
  if definition.get(name)!=pins:raise ValueError('Source pins differ from manifest')
 project=Path(__file__).resolve().parents[2]
 for name,identity in definition.get('toolkit_source_hashes',{}).items():
  source=project/name
  if source.is_symlink() or not source.resolve().is_relative_to(project) or sha(source)!=identity:raise ValueError('Pinned experimental toolkit source changed: '+name)
 return value
