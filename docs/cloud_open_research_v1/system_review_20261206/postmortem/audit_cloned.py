import json,time,collections
from pathlib import Path
from experiments.lab_tools_v1.saved_analysis import load,execute,export_result
from experiments.cloud_open_research_v1.contract import score_predictions
from experiments.srn_human_matched_v1.protocol import SEQUENCE
root=Path('/workspace/work/srn-scaffolding-ab-24h-v2/catalogue');out=Path('/workspace/work/srn-24h-v2-postmortem-v1');start=time.process_time();jobs={}
for jid in ['open-4bb15d05f267a05cf4ee199ab8818368','open-8b5108d50159d094f8de8efe6ff23236']:
 data,source=load(root,jid,'cloned_update_assay.json');trace,_=load(root,jid,'human_sequence_trace.json');mapping={x['trial_id']:x for x in trace['trials']};rows=[];invalid=[];max_difference=0;records=data['records'];groups=collections.defaultdict(list)
 for ri,r in enumerate(records):
  for bi,b in enumerate(r['branches']):
   try:
    computed={};loss_difference=[]
    for context in ['A','B','NoContext']:
     before=score_predictions(b['before_probes'][context]['probabilities'],SEQUENCE[1:])['ce'];after=score_predictions(b['after_probes'][context]['probabilities'],SEQUENCE[1:])['ce'];computed[context]=before-after
     loss_difference.extend([abs(before-b['before_probes'][context]['loss']),abs(after-b['after_probes'][context]['loss']),abs(computed[context]-b['signed_loss_gains'][context])])
    max_difference=max(max_difference,max(loss_difference));c=b['update_context'];other='B' if c=='A' else 'A';advantage=computed[c]-computed[other];condition=mapping[r['trial_id']]['condition']
    row=dict(record_index=ri,branch_index=bi,trial_id=r['trial_id'],condition=condition,block=r['block'],when=r['when'],update_context=c,horizon=b['requested_updates'],recomputed_gains=computed,active_minus_other_gain=advantage,max_reported_discrepancy=max(loss_difference),primary_hash_preserved_reported=r.get('primary_parameter_hash_preserved'),initial_hash_matches_reported=b.get('initial_hash_matches_primary'))
    rows.append(row);groups[(condition,b['requested_updates'])].append(row)
   except (KeyError,ValueError,TypeError,IndexError) as e:invalid.append(dict(record_index=ri,branch_index=bi,error_type=type(e).__name__))
 jobs[jid]=dict(source=source,records=len(records),branches=len(rows),invalid=invalid,max_reported_discrepancy=max_difference,rows=rows,groups=[dict(condition=k[0],horizon=k[1],branches=len(v),positive_active_advantage=sum(x['active_minus_other_gain']>0 for x in v),negative_active_advantage=sum(x['active_minus_other_gain']<0 for x in v),minimum_active_advantage=min(x['active_minus_other_gain'] for x in v),maximum_active_advantage=max(x['active_minus_other_gain'] for x in v)) for k,v in sorted(groups.items())])
 print(jid,'records',len(records),'branches',len(rows),'invalid',len(invalid),'max CE discrepancy',max_difference,'positive',sum(x['active_minus_other_gain']>0 for x in rows),'negative',sum(x['active_minus_other_gain']<0 for x in rows),flush=True)
comparison=execute(root,'saved-compare',{'left_job':'open-225f1b234ac826a49e1754e68cb74212','right_job':'open-4bb15d05f267a05cf4ee199ab8818368','checkpoints':False});export_result(root,comparison,out/'catalogue-primary-assay-comparison')
print('primary probability comparison',comparison['coverage'],'equal',comparison['primary_probabilities_equal'],flush=True)
record=dict(jobs=jobs,primary_comparison_file='catalogue-primary-assay-comparison/saved-compare.json',primary_probabilities_equal=comparison['primary_probabilities_equal'],CPU_seconds=time.process_time()-start,model_calls=0,training_runs=0,new_evaluation_jobs=0,limits='Retrospective arithmetic on program-saved probabilities. Source cloning and optimizer state claims remain program-reported; this does not identify human RT or a unique boundary mechanism.')
(out/'CLONED_AUDIT.json').write_text(json.dumps(record,indent=2)+'\n')
