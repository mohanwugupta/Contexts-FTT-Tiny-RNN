"""One versioned saved-evidence review; never train or reopen terminal ledgers."""
import argparse,json,sqlite3,time
from pathlib import Path
from research_search.common import read,write,sha
from experiments.known_result_benchmark_v1.lab import Pilot
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1.evidence import artifact_bundle
from .protocol import PATTERNS,INTERFACE,REVIEW,safe_prompt


def measurements(report,diagnostics,metadata):
 """Preserve signs, rows and unavailable assays without behavioral thresholds."""
 value={k:report.get(k) for k in ['initial_losses','final_losses','control_initial_losses','control_final_losses','segments','completed_main_updates_this_run','primary_updates_per_model','cumulative_context_exposures','operational_checks','limitations']}
 value['segments']=[{k:v for k,v in s.items() if k in ['start_step','end_step','active_context','active_loss_gain','inactive_loss_gain','before_losses','after_losses','starting_loss_normalized_gains','completed_block','return_switch']} for s in report.get('segments',[])]
 value['boundaries']=[{k:v for k,v in b.items() if k in ['step','phase','losses','cumulative_context_exposures','primary_updates_per_model']} for b in diagnostics.get('boundaries',[])]
 value['descriptive_context_contrasts']=diagnostics.get('descriptive_context_contrasts',[])
 value['directional_assays']=[]
 for assay in diagnostics.get('directional_assays',[]):
  a={k:v for k,v in assay.items() if k!='branches'}
  a['branches']={name:{k:v for k,v in branch.items() if k in ['initial_parameter_sha256','before_losses','after_losses','predicted_signed_loss_changes','prediction_residuals','optimizer_updates']} for name,branch in assay.get('branches',{}).items()}
  value['directional_assays'].append(a)
 value['metadata']={k:metadata.get(k) for k in ['architecture','parameter_count','input_representation','learning_procedure','hyperparameters','initialization_seed','initial_parameter_sha256','initial_parameter_sha256_by_model','omissions']}
 return value


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);a=parser.parse_args();root=Path(a.out).resolve()
 finished=read(root/'FINISHED.json');protocol=read(root/'PROTOCOL.json');deadline=finished['deadline']
 if finished['coordinator_loops']!=2 or time.time()>=deadline:raise ValueError('Expected completed two-loop pilot within original deadline')
 study=root/'study';rows=[]
 with sqlite3.connect((study/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;rows=[dict(x) for x in db.execute("select * from open_jobs where mode!='evaluate'")]
 if len(rows)!=4 or any(j['status']!='completed' for j in rows):raise ValueError('Expected four completed development jobs; no numerical recovery authorized')
 packet=[]
 for job in rows:
  folder=study/'open_attempts'/job['id']/'artifacts';names=['report.json','diagnostics.json','RESEARCH_METADATA.json']
  view,identity=artifact_bundle(folder,{'files':names})
  data={n:read(folder/n) for n in names}
  packet.append(dict(job_id=job['id'],plan=json.loads(job['request']),artifact_sha256={n:sha(folder/n) for n in names},host_evaluation=read(study/'open_evaluations'/(job['id']+'.json')),retrieval_index=view,measurements=measurements(data['report.json'],data['diagnostics.json'],data['RESEARCH_METADATA.json'])))
 program=read(study/'open_programs/shared_srn_v2.json')
 review_root=root/'evidence-review-v2';review_root.mkdir(exist_ok=False)
 write(review_root/'AUTHORIZATION.json',dict(recorded_at=time.time(),deadline=deadline,scope='one corrective saved-evidence review under owner error-fix request; no third coordinator loop, training or validation; terminal ledgers preserved',previous_completion_sha256=sha(root/'FINISHED.json'),inherited_allowance=finished['weekly_allowance']),True)
 context=dict(reason='The original files/analysis_task request silently became source-only review; the second different job reused its source-only cache. Those reviews are preserved and not evidence that requested files were read.',original_assessment=read(root/'FINAL_ASSESSMENT.json'),source=program,runs=packet,measurement_provenance='Verified saved artifact hashes, direct JSON extraction without training or checkpoint loading. Trajectories/assays remain program-reported; host endpoint prediction scores are independently recomputed.',sampling='Two initialization seeds crossed with two starting contexts, not four independent seeds; repeated blocks/assays are not independent replicates.')
 write(review_root/'CORRECTED_PACKET.json',context,True)
 pilot=Pilot.__new__(Pilot);pilot.root=review_root;pilot.auth=read(review_root/'AUTHORIZATION.json');pilot.deadline=deadline;pilot.runtime=read(study/'definition.json')['runtime'];pilot.runtime=read(pilot.runtime)
 pilot.limits=dict(c.LIMITS,wall_seconds=7200,cpu_seconds=5000);pilot.store=PercentageUsageStore(review_root/'lab_accounting',pilot.limits);pilot.store.control('running');pilot.store.set('started',read(root/'AUTHORIZATION.json')['recorded_at']);pilot.store.set('weekly_allowance',finished['weekly_allowance']);pilot.cumulative_stop=protocol['inherited_cumulative_dispatch_stop']
 pilot.store.reserve_cpu('inherited_actual_role_CPU',finished['usage']['cpu_seconds']);pilot.store.reconcile_cpu('inherited_actual_role_CPU',finished['usage']['cpu_seconds']);pilot.store.reserve_cpu('inherited_uncertain_CPU',finished['usage']['reserved_cpu_seconds'])
 prompt=PATTERNS+'\n'+INTERFACE+'\nCORRECTED FINAL SAVED-EVIDENCE REVIEW: Read the supplied source and measurements. Previously requested saved files were not delivered because of an interface bug. This packet now supplies their hash-verified observations, matched control losses, directional branch outcomes and signed return contrasts. Assess partial versus full recovery, both directions, transfer magnitude, initial-state matching, loss-floor confounding and gradient prediction residuals. Do not treat an indexed file as fully read; describe the actual supplied measurements and omissions. No nomination, new coordinator loop, training or live retry is requested. Fill experiment_assessments only for IDs actually supplied; otherwise use an empty list. Return concise observations, interpretation, limitations and a useful next test.\n'+json.dumps(context,separators=(',',':'))
 safe_prompt(prompt)
 try:
  final=pilot.call('corrected-final-evidence-critic',REVIEW,prompt,True)
  write(review_root/'CORRECTED_ASSESSMENT.json',final,True);pilot.store.control('stopped')
  write(review_root/'CORRECTION_FINISHED.json',dict(status='completed',at=time.time(),deadline=deadline,usage=pilot.store.totals(),weekly_allowance=pilot.store.get('weekly_allowance'),original_tokens=finished['usage']['tokens'],combined_tokens=finished['usage']['tokens']+pilot.store.totals()['tokens'],coordinator_loops_unchanged=2,new_numerical_jobs=0,original_completion_unchanged=sha(root/'FINISHED.json')==pilot.auth['previous_completion_sha256']),True)
 except BaseException as error:
  write(review_root/'CORRECTION_BLOCKED.json',dict(error=str(error),at=time.time(),usage=pilot.store.totals(),no_automatic_retry=True),True);raise
 finally:pilot.store.close()


if __name__=='__main__':main()
