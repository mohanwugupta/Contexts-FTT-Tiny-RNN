import json,time,sqlite3,collections,math
from pathlib import Path
from experiments.lab_tools_v1.saved_analysis import execute,export_result,load
from experiments.cloud_open_research_v1 import records
from research_search.common import sha
out=Path('/workspace/work/srn-24h-v2-postmortem-v1');base=Path('/workspace/work');summary={};start=time.process_time()
for cohort in ['srn-scaffolding-ab-pilot-v1','srn-scaffolding-ab-pilot-v2','srn-scaffolding-ab-24h-v2']:
 arms={}
 for arm in ['framing','catalogue']:
  root=base/cohort/arm;groups=collections.defaultdict(lambda:dict(calls=0,input_tokens=0,output_tokens=0,cached_input_tokens=0));calls=[]
  for f in (root/'replies').glob('*.json'):
   d=json.loads(f.read_text());u=d.get('usage',{});role='analysis_owner' if 'review_owner' in f.name else 'other_review' if 'open_review' in f.name else 'PI' if 'open_pi' in f.name else 'critic' if 'open_critic' in f.name else 'author_or_patch'
   groups[role]['calls']+=1
   for k in ['input_tokens','output_tokens','cached_input_tokens']:groups[role][k]+=u.get(k,0)
  with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
   calls=[dict(status=a,count=b,reported_tokens=c) for a,b,c in db.execute('select status,count(*),sum(total) from calls group by status')]
   jobs=[dict(mode=a,status=b,count=c) for a,b,c in db.execute('select mode,status,count(*) from open_jobs group by mode,status')]
  questions=[]
  for f in (root/'research_records/analysis_owner_v1').glob('*/CURRENT.json'):
   ptr=json.loads(f.read_text());q=records.unseal(root/ptr['source']);questions.append(dict(id=q['id'],turns=q['turn'],status=q['status'],verdict=q.get('verdict'),handoff=bool(q.get('handoff'))))
  state=json.loads((root/'state.json').read_text());begin=json.loads((root/'START.json').read_text())
  finish=next((json.loads((root/n).read_text()) for n in ['OWNER_CONTINUATION_FINISHED.json','FINISHED.json','BLOCKED.json'] if (root/n).exists()),{})
  arms[arm]=dict(state=state,calls=calls,jobs=jobs,roles=dict(groups),questions=questions,started=begin,terminal_record=finish,backup=json.loads((root/'DURABLE_BACKUP.json').read_text()))
 summary[cohort]=arms
selected={}
for arm,jid,cfg in [('framing','open-5279459b95c21eba7d6a725f49581ccb',3),('catalogue','open-25e7c8a090b5f816ca50089a09519fd7',None)]:
 root=base/'srn-scaffolding-ab-24h-v2'/arm;result=execute(root,'behavior-summary',{'job_id':jid});export_result(root,result,out/arm)
 trace,source=load(root,jid,'human_sequence_trace.json')
 trials=[t for t in result['trials'] if cfg is None or t['configuration']==cfg]
 metadata=[{k:t.get(k) for k in ['trial_id','seed','condition','config','config_index']} for t in trace['trials'] if any(x['trial_id']==t['trial_id'] for x in trials)]
 selected[arm]=dict(job_id=jid,selection='Post hoc PI-selected promising regime; not matched across arms or held out',trials=trials,metadata=metadata,source=source)
 alternating=[t for t in trials if t['condition'].startswith('alternating')]
 stats={}
 for phase in ['early','late']:
  rows=[p for t in alternating for p in t['phases'] if p['phase']==phase]
  stats[phase]={k:sum(p[k] for p in rows)/len(rows) for k in ['mean_absolute_boundary','mean_signed_boundary','active_gain','inactive_gain']}
  stats[phase]['late_control_excess_positive_cells']=sum(p['absolute_boundary_difference']>0 for t in alternating for c in t['matched_controls'] if c['status']=='available' for p in c['phases'] if p['phase']==phase and p['absolute_boundary_difference'] is not None)
  stats[phase]['control_comparison_cells']=sum(1 for t in alternating for c in t['matched_controls'] if c['status']=='available' for p in c['phases'] if p['phase']==phase and p['absolute_boundary_difference'] is not None)
 selected[arm]['phase_summary']=stats
print('SELECTED',json.dumps({k:dict(job_id=v['job_id'],configurations=[m.get('config') for m in v['metadata'][:1]],phase_summary=v['phase_summary']) for k,v in selected.items()}),flush=True)
(out/'EVIDENCE.json').write_text(json.dumps({'cohorts':summary,'selected_saved_regimes':selected},indent=2)+'\n')
# Descriptive plots: average starting orders within seed, then seeds. No lab-level inference.
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
fig,axes=plt.subplots(2,3,figsize=(13,7.5))
for row,arm in enumerate(['framing','catalogue']):
 trials=selected[arm]['trials'];colors={'alternating_A':'#1464a5','alternating_B':'#ef8a19','A_only':'#4b9b69','B_only':'#986cb4','NoContext':'#777777'}
 for condition,color in colors.items():
  ts=[t for t in trials if t['condition']==condition]
  means=[sum(t['blocks'][b-1]['mean_CE'] for t in ts)/len(ts) for b in range(1,11)]
  axes[row,0].plot(range(1,11),means,label=condition,color=color)
  # Boundary phases are computed from all signed differences; use exact host trace scoring for per-block values.
  from experiments.lab_tools_v1 import api
  observations=api.observations(base/'srn-scaffolding-ab-24h-v2'/arm,selected[arm]['job_id'])
  ids={t['trial_id'] for t in ts};raw=[t for t in observations['trials'] if t['trial_id'] in ids]
  vals=[sum(next(x['absolute'] for x in t['boundaries'] if x['block']==b) for t in raw)/len(raw) for b in range(2,11)]
  axes[row,1].plot(range(2,11),vals,label=condition,color=color)
 alt=[t for t in trials if t['condition'].startswith('alternating')]
 for label,color in [('active','#1464a5'),('inactive','#cb4b40')]:
  vals=[]
  for b in range(1,11):
   v=[]
   for t in alt:
    g=next(x for x in t['block_learning'] if x['block']==b);c=g['active_context'];key=c if label=='active' else 'B' if c=='A' else 'A';v.append(g['gains'][key])
   vals.append(sum(v)/len(v))
  axes[row,2].plot(range(1,11),vals,label=label,color=color)
 for col,title in enumerate(['Learning: mean sequence2–10 CE','Mean individual absolute boundary','Alternating: signed probe gains']):
  axes[row,col].set_title((('Framing: 8 units, cue4, lr .015, seeds3–5' if arm=='framing' else 'Catalogue: 24 units, cue3, lr .06, seeds6–8')+'\n'+title) if col==0 else arm.capitalize()+': '+title,fontsize=9);axes[row,col].set_xlabel('Block');axes[row,col].set_ylabel('Cross-entropy' if col==0 else 'Absolute CE change' if col==1 else 'CE before − after');axes[row,col].grid(alpha=.2);axes[row,col].legend(fontsize=7)
 axes[row,2].axhline(0,color='black',linewidth=.6)
fig.suptitle('Saved SRN results: post hoc promising regimes, three seeds per arm\nDifferent settings; descriptive comparison only. CE is not human response time.',fontsize=12)
fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(out/'behavior.png',dpi=150);plt.close(fig)
(out/'ANALYSIS_USAGE.json').write_text(json.dumps({'CPU_seconds':time.process_time()-start,'measurement':'process_time of saved-data aggregation/plotting','model_calls':0,'training_runs':0,'new_evaluation_jobs':0,'study_records_unchanged':True},indent=2)+'\n')
print('report artifacts',out,flush=True)
