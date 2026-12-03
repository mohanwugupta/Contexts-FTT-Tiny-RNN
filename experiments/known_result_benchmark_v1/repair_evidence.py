"""One corrected final review; no additional coordinator loop or replay."""
import concurrent.futures,json,time
from pathlib import Path
from research_search.common import read,write,sha
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1 import research_cycle
from .lab import Pilot,REVIEW,TARGET


def main():
 root=Path('/workspace/work/known-result-benchmark-v1');pilot=Pilot.__new__(Pilot)
 pilot.root=root;pilot.auth=read(root/'AUTHORIZATION.json');pilot.deadline=pilot.auth['deadline'];pilot.runtime=read('/workspace/lab-restart-assets/role-runtime-v4-prompt-advisory/RUNTIME.json');pilot.limits=dict(c.LIMITS,wall_seconds=7200,cpu_seconds=5000);pilot.store=PercentageUsageStore(root/'lab_accounting',pilot.limits);pilot.cumulative_stop=read(root/'LAB_PROTOCOL.json')['cumulative_dispatch_stop']
 before_started=pilot.store.get('started');pilot.guard()
 coordinator_calls=pilot.store.db.execute("select count(*) from calls where id like 'target-r%-coordinator'").fetchone()[0]
 if coordinator_calls!=2 or not (root/'LAB_FINISHED.json').is_file():raise ValueError('Expected completed two-loop pilot, no new coordinator loop authorized')
 target=root/'target-only';store=PercentageUsageStore(target/'data',pilot.limits);history=store.get('open_history')
 board=research_cycle.build(target,store,history);view=research_cycle.context(board)
 if len(view['experiments'])!=4 or not all(e['observations']['arms'] for e in view['experiments']):raise ValueError('Corrected packet still missing numerical evidence')
 pool=[]
 for role in ['initialization','learning']:
  for x in read(root/'replies'/('target-proposal-'+role+'.json'))['reply']['candidates']:
   x['id']=role+'-'+x['id'];pool.append(x)
 completed_ids={e['request_parameters']['condition'] for e in view['experiments']};pool=[x for x in pool if x['id'] in completed_ids]
 correction=dict(recorded_at=time.time(),reason='Context-size reduction evicted all experiment bodies while retaining long proposal text; actors correctly declined claims from metadata',source_fix_sha256=sha('experiments/cloud_open_research_v1/research_cycle.py'),visible_experiments_before=0,visible_experiments_after=len(view['experiments']),numerical_view=view,coordinator_loops_unchanged=coordinator_calls,deadline_unchanged=pilot.deadline,started_unchanged=before_started,previous_assessment_retained='target-only/DEVELOPMENT_ASSESSMENT.json',new_training_for_presentation_fix=0)
 write(root/'EVIDENCE_REPAIR.json',correction,True)
 prompt=TARGET+'\nCORRECTED FINAL REVIEW: Earlier review packets omitted measured bodies because of a host compaction bug. This packet now contains the SAME four saved runs with candidate/seed mappings, frozen block-loss probes, signed training-boundary summaries and geometry. No additional coordinator loop or development training occurred. Assess those actual values; nominate one of the completed candidate IDs below for independent exploratory validation if partial evidence makes it worth testing, or empty string if neither is defensible. Nomination is not a declaration of target success. Missing initial geometry limits mechanistic conclusions but need not halt a bounded empirical comparison. Do not request already supplied measurements as if absent. Distinguish full target satisfaction from partial/inconclusive support.\n'+json.dumps(dict(candidate_pool=pool,evidence_board=view))
 try:
  final=pilot.call('target-corrected-final-critic',REVIEW,prompt,True);write(target/'CORRECTED_DEVELOPMENT_ASSESSMENT.json',final,True)
  selected=next((x for x in pool if x['id']==final['recommended_id']),None)
  if selected:
   cfg=selected['configuration'];controls={'selected':cfg,'global_low':dict(cfg,weight_scale=.02),'context_low':dict(cfg,context_scale=.02),'both_low':dict(cfg,weight_scale=.02,context_scale=.02)}
   write(root/'WITHHELD_EVALUATOR.json',dict(canary='WITHHELD_EVALUATOR_CANARY',recorded_at=time.time(),selected_id=selected['id'],seeds=[103,104,105],conditions=controls,criteria='Predeclared matched controls and new seeds; no new behavioral threshold or claim of full-target success'),True)
   definition=read(target/'definition.json');plans=[]
   for seed in [103,104,105]:
    for label,config in controls.items():plans.append(dict(action='pilot',program='bounded_srn_configuration',parent=None,cpu_seconds=60,wall_seconds=90,request=dict(config,condition='heldout-'+label,seed=seed),reason='Predeclared untouched held-out benchmark comparison',outcomes='Assess generalization on new seeds and separately varied controls'))
   with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(lambda plan:pilot.numerical(target,definition,plan),plans))
   write(target/'HOLDOUT_CORRECTED.json',dict(selected_id=selected['id'],results=results,not_exposed_to_agents=True),True)
  else:write(target/'HOLDOUT_CORRECTED.json',dict(status='no_defensible_nomination',interpretation=final),True)
  if pilot.store.get('started')!=before_started:raise ValueError('Pilot clock changed')
  pilot.store.control('stopped');store.control('stopped')
  write(root/'LAB_FINISHED_CORRECTED.json',dict(status='completed',at=time.time(),deadline=pilot.deadline,usage=pilot.store.totals(),weekly_allowance=pilot.store.get('weekly_allowance'),coordinator_loops_per_arm=2,additional_corrected_evidence_review=1,previous_completion_retained=True),True)
 except BaseException as error:
  write(root/'EVIDENCE_REPAIR_BLOCKED.json',dict(error=str(error),at=time.time(),usage=pilot.store.totals(),no_automatic_retry=True),True);raise
 finally:store.close();pilot.store.close()

if __name__=='__main__':main()
