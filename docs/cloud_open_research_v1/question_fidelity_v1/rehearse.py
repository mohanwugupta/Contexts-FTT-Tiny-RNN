"""Read-only historical reporting plus portable/scripted benchmark; no live calls."""
import json,time
from pathlib import Path
from research_search.common import sha
from experiments.lab_tools_v1.question_benchmark import replay
from experiments.lab_tools_v1.saved_analysis import execute,export_result
from experiments.lab_tools_v1.efficiency import report
base=Path(__file__).resolve().parent;source=Path.cwd();pair=Path('/workspace/work/srn-scaffolding-ab-24h-v2');began=time.process_time()
protected={}
for arm in ['framing','catalogue']:
 for n in ['data/campaign.sqlite','definition.json','START.json']:
  p=pair/arm/n;protected[str(p)]=sha(p)
r=replay(source/'benchmarks/question_fidelity_v1',base/'portable-replay')
outputs=[]
for job,n in [('open-4bb15d05f267a05cf4ee199ab8818368',80),('open-8b5108d50159d094f8de8efe6ff23236',240)]:
 c=dict(version='comparison-v1',metric='fixed_probe',varies='update_context',held_fixed='probe_context',match_keys=['record','requested_updates'],filters={},windows={},expected_cells=n)
 answer=execute(pair/'catalogue','assay-summary',{'job_id':job,'comparison':c});assert answer['coverage']['answer_complete']
 export_result(pair/'catalogue',answer,base/job);outputs.append(dict(job=job,coverage=answer['coverage']))
c=dict(version='comparison-v1',metric='absolute_boundary_controls',varies='condition',held_fixed='seed_configuration_block',match_keys=['seed','configuration','block'],filters={},windows={'early':[2,5],'late':[6,10]},expected_cells=162)
answer=execute(pair/'catalogue','behavior-summary',{'job_id':job,'comparison':c});assert answer['question_answer']['reversals']==24 and answer['coverage']['complete'];export_result(pair/'catalogue',answer,base/'actual-boundary')
usage={}
for arm in ['framing','catalogue']:
 e=report(pair/arm);(base/(arm+'-efficiency.json')).write_text(json.dumps(e,indent=2)+'\n')
 usage[arm]=dict(cost_denominator_complete=e['cost_denominator_complete'],call_identity_coverage=e['call_identity_coverage'],scientific_yield=e['scientific_efficiency']['reviewed_progress_units'])
 assert e['scientific_efficiency']['reviewed_progress_units'] is None
for p,h in protected.items():assert sha(Path(p))==h,p
record=dict(version='question-fidelity-v1',provider_calls=0,numerical_jobs=0,portable_replay=r,actual_tool_coverage=outputs,
 boundary_reversals=24,usage=usage,protected_hashes_unchanged=protected,metered_CPU_seconds=time.process_time()-began,
 CPU_scope='Offline replay, read-only tools and reporting process_time; no model/training work',
 limitations='Scripted handoffs and frozen arithmetic do not establish live-agent scientific yield. Historical unknowns remain unknown.')
(base/'VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'arithmetic':r['assay'],'boundary_reversals':24,'usage_identity_complete':{a:x['cost_denominator_complete'] for a,x in usage.items()},'protected_files_unchanged':True,'CPU_seconds':record['metered_CPU_seconds']}))
