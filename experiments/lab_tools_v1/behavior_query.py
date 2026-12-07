"""Typed, complete saved-behavior arithmetic. No models, SQL writes or verdicts."""
import json,math
from collections import defaultdict
from experiments.cloud_open_research_v1.contract import digest
from experiments.cloud_open_research_v1.trial_identity import normalize,identity
VERSION='saved-behavior-query-v1'
METRICS=['identity','learning','boundaries','trajectories']
SELECTORS=['configurations','seeds','conditions','trial_ids']
SCHEMA=dict(type='object',additionalProperties=False,required=['job_id','selection','windows','metrics'],properties=dict(
 job_id=dict(type='string'),selection=dict(type='object',additionalProperties=False,properties={k:dict(type='array',minItems=1,uniqueItems=True,items=dict(type='string') if k in ['conditions','trial_ids'] else dict(type=['integer','string'])) for k in SELECTORS}),
 windows=dict(type='object',minProperties=1,additionalProperties=dict(type='array',minItems=2,maxItems=10,items=dict(type='integer',minimum=1,maximum=10))),
 metrics=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='string',enum=METRICS))))

def windows(value):
 if not isinstance(value,dict):raise ValueError('Named windows required')
 out={}
 for name,bounds in value.items():
  if not isinstance(name,str) or not isinstance(bounds,list) or len(bounds)<2 or any(type(v) is not int for v in bounds) or not 1<=bounds[0]<=bounds[-1]<=10:raise ValueError('Window must name inclusive block bounds1..10')
  if len(bounds)>2 and bounds!=list(range(bounds[0],bounds[-1]+1)):raise ValueError('Explicit block lists must be ordered and contiguous; no missing blocks are inferred')
  out[name]=[bounds[0],bounds[-1]]
 return out

def specification(payload):
 import jsonschema
 jsonschema.validate(payload,SCHEMA)
 return dict(payload,windows=windows(payload['windows']))

def number(value):return type(value) in (int,float) and math.isfinite(value)

def statistics(values,expected):
 values=list(values);good=[v for v in values if number(v)]
 return dict(mean=sum(good)/len(good) if good else None,min=min(good) if good else None,max=max(good) if good else None,
     available=len(good),expected=expected,missing=max(0,expected-len(good)),negative=sum(v<0 for v in good),zero=sum(v==0 for v in good),positive=sum(v>0 for v in good))

def compute(trials,metadata,design,spec):
 """Pure arithmetic for fixtures/replay; inputs are already host-scored saved traces."""
 spec=specification(spec);selection=spec['selection'];index=[];issues=[];groups=defaultdict(list);by_trial=defaultdict(list)
 for pos,t in enumerate(trials):
  raw=metadata.get(t['trial_id'],{});n=normalize(raw)
  grid=design.get('configurations');cid=n['configuration_id'];consistent=None
  if isinstance(grid,list) and type(cid) is int and 0<=cid<len(grid) and isinstance(grid[cid],dict):
   declared=grid[cid];parameters=n['parameters']
   consistent=isinstance(parameters,dict) and all(k in parameters and digest(parameters[k])==digest(v) for k,v in declared.items())
   if not consistent:n=dict(n,issues=n['issues']+['configuration_parameters_missing_or_differ_from_saved_design'])
  entry=dict(design_configuration_consistent=consistent,trial_id=t['trial_id'],configuration_id=n['configuration_id'],parameters=n['parameters'],seed=t.get('seed'),condition=t.get('condition'),
      initialization_sha256=t.get('initial_parameter_sha256'),schedule_complete=t.get('schedule_complete',False),identity_status=n['status'],identity_issues=n['issues'],trace_json_path=raw.get('_trace_json_path',['trials',pos]))
  index.append(entry);by_trial[t['trial_id']].append((entry,t));groups[(digest(identity(raw)),t.get('seed'),t.get('condition'))].append((entry,t))
  if n['issues']:issues.append(dict(trial_id=t['trial_id'],issues=n['issues']))
 def chosen(e):
  fields={'configurations':'configuration_id','seeds':'seed','conditions':'condition','trial_ids':'trial_id'}
  return all(e[fields[k]] in v for k,v in selection.items())
 selected=[(e,t) for items in by_trial.values() for e,t in items if chosen(e)]
 expected_ids=selection.get('trial_ids');missing_trials=[];expected=None
 if expected_ids is not None:
  expected=len(expected_ids)
  missing_trials=[{'trial_id':tid} for tid in expected_ids if not any(e['trial_id']==tid for e,t in selected)]
 else:
  configs=selection.get('configurations',list(range(len(design['configurations']))) if isinstance(design.get('configurations'),list) else None)
  seeds=selection.get('seeds',design.get('seeds'));conditions=selection.get('conditions',design.get('conditions'))
  if all(isinstance(x,list) and x for x in [configs,seeds,conditions]):
   expected=len(configs)*len(seeds)*len(conditions)
   for c in configs:
    for seed in seeds:
     for cond in conditions:
      if not any(e['configuration_id']==c and e['seed']==seed and e['condition']==cond for e,t in selected):missing_trials.append(dict(configuration_id=c,seed=seed,condition=cond))
 duplicates=[dict(trial_id=tid,count=len(items)) for tid,items in by_trial.items() if len(items)>1 and any(chosen(e) for e,t in items)]
 for entries in groups.values():
  if len(entries)>1 and any(chosen(e) for e,t in entries):duplicates.append(dict(configuration_id=entries[0][0]['configuration_id'],seed=entries[0][0]['seed'],condition=entries[0][0]['condition'],count=len(entries)))
 rows=[];matched_controls=0;expected_controls=0;all_measurements=True
 for e,t in selected:
  for label,(lo,hi) in spec['windows'].items():
   row=dict(trial_id=e['trial_id'],configuration_id=e['configuration_id'],seed=e['seed'],condition=e['condition'],window=label,blocks=[lo,hi])
   gains=[b for b in t['block_learning'] if lo<=b['block']<=hi];bounds=[b for b in t['boundaries'] if max(2,lo)<=b['block']<=hi]
   gain_complete=len(gains)==hi-lo+1 and len({b['block'] for b in gains})==len(gains) and all(number(b[field].get(c)) for b in gains for field in ['gains','loss_before','loss_after'] for c in ['A','B'])
   boundary_complete=hi>=2 and len(bounds)==hi-max(2,lo)+1 and len({b['block'] for b in bounds})==len(bounds) and all(number(b['signed']) for b in bounds)
   if 'learning' in spec['metrics']:
    active=[b for b in gains if b.get('active_context') in ['A','B']];n=hi-lo+1
    a=[b['gains'][b['active_context']] for b in active];other=[b['gains']['B' if b['active_context']=='A' else 'A'] for b in active]
    row['learning']=dict(complete=gain_complete,active_context_applicable=len(active)==len(gains) and bool(gains),
        active_gain=statistics(a,n),inactive_gain=statistics(other,n),preferential_gain=statistics([x-y if number(x) and number(y) else None for x,y in zip(a,other)],n),
        starting_active_CE=statistics([b['loss_before'][b['active_context']] for b in active],n),
        starting_inactive_CE=statistics([b['loss_before']['B' if b['active_context']=='A' else 'A'] for b in active],n),
        A_gain=statistics([b['gains']['A'] for b in gains],n),B_gain=statistics([b['gains']['B'] for b in gains],n),
        per_block=[dict(block=b['block'],active_context=b['active_context'],signed_gains=b['gains'],starting_CE=b['loss_before'],ending_CE=b['loss_after']) for b in gains])
    all_measurements=all_measurements and gain_complete
   if 'boundaries' in spec['metrics']:
    n=hi-max(2,lo)+1;values=[b['signed'] for b in bounds]
    row['boundaries']=dict(complete=boundary_complete,signed=statistics(values,n),absolute=statistics([abs(v) if number(v) else None for v in values],n),per_boundary=bounds,matched_controls=[])
    all_measurements=all_measurements and boundary_complete
    if str(e['condition']).startswith('alternating'):
     for cond in ['A_only','B_only','NoContext']:
      expected_controls+=1;key=(digest(identity(metadata.get(e['trial_id'],{}))),e['seed'],cond);candidates=groups[key]
      status='missing_or_ambiguous_control';contrast=None;control_id=None
      if len(candidates)==1:
       ce,ct=candidates[0];control_id=ce['trial_id'];cb=[b for b in ct['boundaries'] if max(2,lo)<=b['block']<=hi]
       valid=(not e['identity_issues'] and identity(metadata.get(e['trial_id'],{})) is not None and e['seed'] is not None and e['initialization_sha256'] is not None and e['initialization_sha256']==ce['initialization_sha256'] and not ce['identity_issues'] and e['parameters'] is not None and e['parameters']==ce['parameters'] and e['schedule_complete'] and ce['schedule_complete'] and boundary_complete and len(cb)==n and all(number(b['signed']) for b in cb) and {b['block'] for b in cb}=={b['block'] for b in bounds})
       status='matched' if valid else 'unverified_identity_or_incomplete'
       if valid:
        contrast=sum(abs(v) for v in values)/n-sum(abs(b['signed']) for b in cb)/n if n else None
        matched_controls+=1
      row['boundaries']['matched_controls'].append(dict(condition=cond,trial_id=control_id,status=status,absolute_mean_difference=contrast))
   if 'trajectories' in spec['metrics']:
    trajectory=[]
    for block in range(lo,hi+1):
     seq=[v for v in t['analyzed_sequences'] if v['block']==block];ok=len(seq)==9 and {v['sequence'] for v in seq}==set(range(2,11)) and all(number(v['loss']) for v in seq)
     trajectory.append(dict(block=block,complete=ok,mean_CE=sum(v['loss'] for v in seq)/9 if ok else None));all_measurements=all_measurements and ok
    row['trajectories']=trajectory
   rows.append(row)
 relevant_issues=[x for x in issues if any(e['trial_id']==x['trial_id'] for e,t in selected)]
 complete=bool(selected) and expected is not None and len(selected)==expected and not missing_trials and not duplicates and not relevant_issues and all(e['schedule_complete'] for e,t in selected) and all_measurements and matched_controls==expected_controls
 return dict(version=VERSION,operation='behavior-query',query=spec,query_sha256=digest(spec),trial_index=[e for e,t in selected],rows=rows,
     coverage=dict(expected_trials=expected,expected_basis='explicit_trial_selection' if expected_ids is not None else 'explicit_selection_and_saved_design' if expected is not None else 'unknown; observed rows are not an intended design',observed_trials=len(selected),missing_trials=missing_trials,duplicate_identities=duplicates,identity_issues=relevant_issues,incomplete_schedules=[e['trial_id'] for e,t in selected if not e['schedule_complete']],expected_control_contrasts=expected_controls,matched_control_contrasts=matched_controls,complete=complete),
     limits='Descriptive saved-data arithmetic, no scientific verdict. Mean absolute boundary takes abs before averaging. Gains and contrasts retain signs; missing values are not zero. Repeated cells are not independent labs. Exposure matching is by block, not equal context-specific experience; CE is not measured RT.')

def execute(root,payload):
 from .saved_analysis import load,api
 spec=specification(payload);trace,source=load(root,spec['job_id'],'human_sequence_trace.json');sources=[source]
 _,manifest=api.source_identity(root,spec['job_id'])
 if 'RESEARCH_METADATA.json' in manifest:
  design,ref=load(root,spec['job_id'],'RESEARCH_METADATA.json');sources.append(ref)
 else:design={}
 metadata={};duplicates=[]
 for position,row in enumerate(trace.get('trials',[])):
  row=dict(row,_trace_json_path=['trials',position])
  if row['trial_id'] in metadata:duplicates.append(row['trial_id'])
  metadata[row['trial_id']]=row
 audit=api.observations(root,spec['job_id']);result=compute(audit['trials'],metadata,design,spec)
 if duplicates:result['coverage'].update(complete=False,duplicate_source_trial_ids=duplicates)
 result.update(sources=sources,protocol_pin_verified=audit.get('protocol_pin_verified'),audit_errors=audit.get('errors',[]))
 return result


def compact(result):
 """All selected numerical rows in columnar form; full precision is retained."""
 columns=['full_row_index','trial_id','configuration_id','seed','condition','window','active_context_applicable','available_active_gain_blocks','expected_learning_blocks','mean_active_gain','mean_inactive_gain','mean_preferential_gain','mean_starting_active_CE','mean_starting_inactive_CE','active_deterioration_count','inactive_deterioration_count','preferential_reversal_count','learning_complete','mean_absolute_boundary','mean_signed_boundary','boundary_count','expected_boundary_count','boundary_complete','matched_controls']
 rows=[];trajectories=[];adverse=[]
 for index,row in enumerate(result['rows']):
  learning=row.get('learning',{});boundary=row.get('boundaries',{})
  value=dict(active_context_applicable=learning.get('active_context_applicable'),available_active_gain_blocks=learning.get('active_gain',{}).get('available'),expected_learning_blocks=learning.get('active_gain',{}).get('expected'),full_row_index=index,**{k:row[k] for k in ['trial_id','configuration_id','seed','condition','window']},learning_complete=learning.get('complete'),
      mean_absolute_boundary=boundary.get('absolute',{}).get('mean'),mean_signed_boundary=boundary.get('signed',{}).get('mean'),boundary_count=boundary.get('signed',{}).get('available'),expected_boundary_count=boundary.get('signed',{}).get('expected'),boundary_complete=boundary.get('complete'),matched_controls=[[c['condition'],c['trial_id'],c['status'],c['absolute_mean_difference']] for c in boundary.get('matched_controls',[])])
  for label,key in [('active_gain','active_gain'),('inactive_gain','inactive_gain'),('preferential_gain','preferential_gain'),('starting_active_CE','starting_active_CE'),('starting_inactive_CE','starting_inactive_CE')]:value['mean_'+label]=learning.get(key,{}).get('mean')
  for label,key in [('active_deterioration_count','active_gain'),('inactive_deterioration_count','inactive_gain'),('preferential_reversal_count','preferential_gain')]:value[label]=learning.get(key,{}).get('negative')
  rows.append([value.get(k) for k in columns])
  for point in row.get('trajectories',[]):trajectories.append([row['trial_id'],row['window'],point['block'],point['mean_CE'],point['complete']])
  for block in learning.get('per_block',[]):
   a=block['signed_gains']['A'];b=block['signed_gains']['B'];active=block['active_context']
   reversal=number(a) and number(b) and (a<b if active=='A' else b<a if active=='B' else False)
   if (number(a) and a<0) or (number(b) and b<0) or reversal:adverse.append([row['trial_id'],row['window'],block['block'],active,a,b])
 return dict(version=result['version'],operation=result['operation'],query=result['query'],query_sha256=result['query_sha256'],sources=result.get('sources'),coverage=result['coverage'],trial_index=result['trial_index'],columns=columns,rows=rows,
     matched_control_columns=['condition','trial_id','status','absolute_mean_difference'],trajectory_columns=['trial_id','window','block','mean_CE','complete'],trajectories=trajectories,
     adverse_columns=['trial_id','window','block','active_context','A_gain','B_gain'],adverse_blocks=adverse,
     limits=result['limits'],notice='All selected summary rows, trajectories and adverse block events; full precision, no row preview. Complete per-block probes/statistics remain in full retained result at rows[full_row_index]. Transport completeness is separate from expected scientific coverage.')
