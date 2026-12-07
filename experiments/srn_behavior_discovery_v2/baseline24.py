"""Fresh 24h behavior-only SRN baseline over the existing full open manager."""
import argparse,json,os,shutil,sqlite3,time
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.budget import BudgetError
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from experiments.cloud_open_research_v1 import manager,engine,evidence,records,research_cycle,durable_backup
from experiments.cloud_open_research_v1.planning import schema_for,PROPOSERS
from experiments.known_result_benchmark_v1.reproduction import readable_tree
from .protocol import PATTERNS,INTERFACE,cases,safe_prompt

CHECKPOINT=Path('/workspace/work/srn-behavior-discovery-v2/evidence-review-v2/CORRECTION_FINISHED.json')
RUNTIME=Path('/workspace/lab-restart-assets/role-runtime-v5-receipt-hardening/RUNTIME.json')
BACKUP=Path('/workspace/srn-baseline24-scientific-backup-v1')
TASKS=dict(open_initialization='Independently propose a minimal SRN explanation and implementation, considering learning sensitivities.',open_learning='Independently consider learning dynamics, schedules and a competing explanation.',open_capacity='Independently consider minimal capacity and input representations, avoiding unnecessary complexity.',open_alternative='Independently challenge the preferred explanation and propose a discriminating minimal SRN account.')
STUDY_FRAMING='This is a full fresh baseline, not a two-loop pilot.'
METHODS_GUIDANCE=''' Choose the smallest informative experiments and progress beyond code reviews into empirical tests. Where a hypothesis depends on parameters, choose consequential variables and run cheap coarse parameter sweeps rather than drawing conclusions from one setting. Consider interactions; one-variable-at-a-time tests can miss them. Use logarithmic spacing when justified by the variable. Refine informative regions, counterbalance seed and starting order, retain learning failures and signed negative effects. First verify that an implementation runs, then batch independent trials. A sweep can be a sequence of bounded jobs or a documented within-job experiment; save every configuration, seed, trace and checkpoint where feasible. Increasing throughput is useful when experiments discriminate hypotheses, not merely to increase job counts. Do not supply a fake switching penalty, change the behavioral target or interpret failure to learn as separation.
PI returns up to four plans, each with action/program/parent/cpu_seconds/wall_seconds/request_json/research_log/reason/outcomes. request_json is a JSON OBJECT STRING whose keys are passed directly to run. Budgets: CPU1..600seconds, wall2..900seconds and wall>=CPU. Use pilot/full/extend/analyze/develop/defer/stop. Full means exploratory, never confirmation. Existing completed identical requests are reused; distinct seeds/orders/settings produce new experiments. Extend uses a completed parent job's read-only checkpoint. Failed or unknown work is never automatically replayed. Known metered local format or plan errors produce feedback for a new coherent plan; unknown usage/cleanup/isolation blocks dispatch.
For develop, set a fresh program ID and request_json.source_program to the existing ID, plus a narrow patch_task. Authors return anchored patches when using the open_patch role; preserve unchanged functions, exact base_source_sha256 and report deferred work. Patches allow up to four edits and24000total old/new characters. Larger ideas can use successive coherent revisions; this does not limit scientific methods. Initial author roles return complete executable source once, with a unique program id matching their role. No baseline scientific code is available.
For analyze, select parent=<completed job id> and request_json.artifact=<filename> or files=[explicit filenames]. Use question/analysis_task to state the decision-relevant uncertainty. Large JSON is indexed honestly: retrieve json_path (list of keys/indices), offset/limit pages as needed. A filename/catalog is not its full contents. Use source_symbols/include_helpers or include_source/source_offset/source_limit for targeted source audits. Cached reviews are available; give question and reanalysis_reason for a genuinely new question on the same evidence.
Read evidence_board, review_memory, repair feedback and pending_assessments. Fill prospective research_log for every plan: prior empirical observations with IDs, changes, rationale, predicted metric effects and interpretation criteria. Assess completed experiments in existing critic/PI turns; keep observations separate from interpretation. Missing evidence is unknown, not zero or a falsified hypothesis. Use saved records before rerunning. For switching, distinguish same-weight context differences from switched-versus-repeated controls, and define hidden-state/reset policy. For learning selectivity, inspect both active and inactive loss changes and starting losses, controls and persistence with remaining loss headroom. No quantitative acceptance threshold or new probe task is implied.
Stop only when the investigation should conclude, or external resource/deadline rules require it; an uninformative branch is not by itself a reason to stop the whole investigation. The host retains evidence and enforces safety/accounting. The time window and percentage budget are not editable by any role. Context size recommendations are advisory; use focused retrieval to conserve usage. Return only schema-valid JSON.'''
GUIDANCE=STUDY_FRAMING+METHODS_GUIDANCE


def make_prompt(role,context,guidance):
 from experiments.cloud_open_research_v1.tasks import baseline_task
 from experiments.srn_scaffolding_ab_v1.protocol import neutralize
 return neutralize(baseline_task().prompt(role,context,guidance),context)


def prepare(root,*,checkpoint_path=CHECKPOINT,runtime_path=RUNTIME,backup_repository=BACKUP,task=None):
 root=Path(root).resolve();root.mkdir(mode=0o700,exist_ok=False);previous=read(checkpoint_path);allowance=previous['weekly_allowance'];runtime=read(runtime_path);project=Path(__file__).resolve().parents[2]
 source=root/'source';source.mkdir();shutil.copytree(project/'experiments/worker_isolation_preflight_v1',source/'experiments/worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'));readable_tree(source)
 limits=dict(c.LIMITS,wall_seconds=86400,cpu_seconds=345600)
 ceiling=allowance['spent']+max(0,50-allowance['last_percent'])
 definition=dict(version='cloud-development-search-v1',new_run=True,baseline_version='srn-behavior-baseline24-v1',experiment_protocol='open-research-v1',output_root=str(root),limits=limits,runtime=str(Path(runtime_path).resolve()),runtime_sha256=sha(runtime_path),numerical_image=runtime['image'],dependencies='/workspace/lab-restart-assets/python-deps',source_hashes={str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')},controller_hashes={str(p.relative_to(project)):sha(p) for p in (project/'experiments/cloud_development_search_v1').glob('*.py')},open_source_hashes={p.name:sha(p) for p in (project/'experiments/cloud_open_research_v1').glob('*.py')},max_rounds=1000,numerical_workers=4,finish_active_grace_seconds=900,revision_protocol='anchored-patch-v1',evidence_throughput_version='evidence-throughput-v1',research_cycle_version=research_cycle.VERSION,research_records_version=records.VERSION,evaluation_file='EVALUATION.json',evaluation_version='behavior-only-ab-baseline-v1',evaluation_output_directory='open_evaluations',evaluation_contract='Four-symbol next-token probabilities on identical supplied A/B prefixes only. No C/no-context/mixed target is included in this paper-behavior baseline. Loss is primary. Development-only, not held-out-item validation.',communication_enabled=True,custom_role_snapshot_maintenance=True,new_role_model='gpt-6.1-sol',new_role_thinking='medium',model_activation_policy='agent_choice_within_minimal_SRN_for_separate_behavioral_baseline',confirmation_authorized=False,durable_backup=dict(repository=str(backup_repository),github_config='/workspace/private-lab-github-v2',branch='srn-behavior-baseline24-archive-v1'))
 from experiments.cloud_open_research_v1.tasks import baseline_task
 task=task or baseline_task()
 task_cases=cases
 if task.name=='human-matched':
  from experiments.srn_human_matched_v1.protocol import cases as task_cases
 for name in ['TRAINING.json','EVALUATION.json']:write(root/name,task_cases(),True)
 write(root/'PRIOR_EVIDENCE.json',dict(interpretation='Fresh behavior-only baseline. Prior results and model recipes deliberately withheld; scientific baseline contains trusted isolation probes only.'),True)
 definition.update(training_sha256=sha(root/'TRAINING.json'),evaluation_sha256=sha(root/'EVALUATION.json'),prior_evidence_sha256=sha(root/'PRIOR_EVIDENCE.json'))
 from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy
 definition.update(ResourcePolicy.total(allowance).definition())
 definition['quota_provenance'].update(source=str(checkpoint_path),sha256=sha(checkpoint_path))
 definition['task_manifest']=task.save(root)
 definition['infrastructure_version']='consolidated-lab-v1'
 definition['analysis_owner_version']='analysis-owner-v1'
 if task.scientific_skills is not None:
  definition['decision_loop_version']='decision-loop-v1'
  definition['question_fidelity_version']='question-fidelity-v1'
 from experiments.cloud_open_research_v1.manifest import save as save_manifest
 definition['run_manifest']=save_manifest(root,definition)
 write(root/'definition.json',definition,True)
 write(root/'AUTHORIZATION.json',dict(prepared_at=time.time(),user_instruction='Full baseline test,50percent limit,24hours; let it rip',scope='new cohort; previous deadlines and ledgers preserved',inherited_allowance=allowance,unknown_preflight_CPU_seconds_retained=80),True)
 write(root/'BASELINE_PROTOCOL.json',dict(scientific_prompt=task.patterns,operational_contract=task.interface,generic_sweep_guidance=task.guidance,prior_results_supplied=False,paper_recipe_supplied=False,paper_code_available=False,agents_choose_sweep_variables=True,model_pretraining_blindness_unverifiable=True,initial_proposers=PROPOSERS,round_cap=1000,wall_seconds=86400,finish_active_grace_seconds=900,weekly_ceiling=50,dispatch_stop=48,optimizer_updates='program-reported, not independently metered'),True)
 store=open_usage_store(root/'data',definition)
 try:
  engine.install(store);evidence.install(store);store.set('definition',definition);store.set('weekly_allowance',allowance);store.set('manual_checkpoints',False);store.reserve_cpu('inherited_unknown_preflight_CPU',80);store.control('ready')
 finally:store.close()
 c.state(root,status='ready',round=1,phase='prepared',deadline=None)
 return definition


from experiments.cloud_open_research_v1.lifecycle import can_continue,BaselineRoles,validate_repair_resume,run


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--out',required=True);p.add_argument('--resume-prestart',action='store_true');p.add_argument('--resume-repair',action='store_true');a=p.parse_args();prepare(a.out) if a.action=='prepare' else run(a.out,resume_prestart=a.resume_prestart,resume_repair=a.resume_repair)
