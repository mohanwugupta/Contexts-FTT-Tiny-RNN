"""Deterministic tables over hash-verified saved JSON; never load model/code."""
import csv,io,json,math
from collections import defaultdict
from pathlib import Path
from research_search.common import read,sha,write
from .contract import ID,digest
from . import records
VERSION='saved-evidence-tables-v3'
TABLES=['trials','blocks','phases','switches','controls','interventions','human_sequences','human_boundaries','human_learning']
MAX_BYTES=64*1024**2


def setting_metadata(item):
 fields={k:item[k] for k in ['setting_index','configuration_index','configuration_id'] if item.get(k) is not None}
 result=dict(fields)
 if not fields:return dict(setting_index=None,setting_index_status='not_reported',setting_index_source=None)
 if any(type(v) not in [int,float,str,bool] for v in fields.values()):return dict(result,setting_index=None,setting_index_status='non_scalar_index',setting_index_source=None)
 if len({digest(v) for v in fields.values()})!=1:return dict(result,setting_index=None,setting_index_status='conflicting_explicit_fields',setting_index_source=None)
 source=next(iter(fields))
 return dict(result,setting_index=fields[source],setting_index_status='explicit',setting_index_source=source)


def number(v):return type(v) in (int,float) and math.isfinite(v)
def mean(v):
 v=[x for x in v if number(x)];return sum(v)/len(v) if v else None

def stats(values):
 v=[x for x in values if number(x)]
 return dict(n=len(v),mean=mean(v),min=min(v) if v else None,max=max(v) if v else None,positive=sum(x>0 for x in v),negative=sum(x<0 for x in v),zero=sum(x==0 for x in v))


class Reader:
 def __init__(self,root,jid):
  root=Path(root).resolve()
  if not isinstance(jid,str) or not ID.fullmatch(jid):raise ValueError('Invalid saved job')
  self.folder=root/'open_attempts'/jid/'artifacts';mp=self.folder.parent/'ARTIFACTS.json'
  if self.folder.is_symlink() or not self.folder.resolve().is_relative_to(root) or mp.is_symlink():raise ValueError('Escaped artifacts')
  self.manifest=read(mp);self.used=0;self.sources={}
 def get(self,name):
  if name not in self.manifest:return None
  p=self.folder/name
  if p.is_symlink() or not p.resolve().is_relative_to(self.folder.resolve()) or not p.is_file():raise ValueError('Unsafe saved artifact')
  size=p.stat().st_size
  if size>MAX_BYTES or self.used+size>MAX_BYTES:raise ValueError('Bounded JSON extraction byte limit')
  if sha(p)!=self.manifest[name]:raise ValueError('Artifact hash mismatch: '+name)
  self.used+=size;self.sources[name]=self.manifest[name]
  def invalid(v):raise ValueError('Nonfinite JSON constant')
  return json.loads(p.read_text(),parse_constant=invalid)
 def ref(self,name,path):return dict(artifact=name,json_path=path,sha256=self.sources.get(name))


def build(root,jid,*,program=None,status='unknown'):
 reader=Reader(root,jid);tables={k:[] for k in TABLES};warnings=[]
 allreports=reader.get('all_reports.json');manifest=reader.get('manifest.json');reports={};manifest_map={}
 if isinstance(manifest,list):
  for i,row in enumerate(manifest):
   if isinstance(row,dict) and isinstance(row.get('trial_id'),str):
    if row['trial_id'] in manifest_map:raise ValueError('Duplicate explicit trial id')
    manifest_map[row['trial_id']]=(row,i)
 if isinstance(allreports,list):
  for i,row in enumerate(allreports):
   if isinstance(row,dict) and isinstance(row.get('trial_id'),str) and isinstance(row.get('report'),dict):
    if row['trial_id'] in reports:raise ValueError('Duplicate explicit report id')
    reports[row['trial_id']]=(row['report'],'all_reports.json',[i,'report'])
 else:
  r=reader.get('report.json')
  if isinstance(r,dict):
   trial=str(r.get('primary_trial') or r.get('config',{}).get('trial_id') or 'primary');reports[trial]=(r,'report.json',[])
 if not reports and not manifest_map:warnings.append('No recognized trial report schema; measurements unavailable')
 for tid in sorted(set(reports)|set(manifest_map)):
  report,name,path=reports.get(tid,({},'manifest.json',[]));m,mi=manifest_map.get(tid,({},None));config=report.get('config',m.get('config',{}));config=config if isinstance(config,dict) else {}
  if report.get('config') and m.get('config') and report['config']!=m['config']:warnings.append(tid+': report/manifest configuration differs; both source records retained')
  source=reader.ref(name,path if name!='manifest.json' else [mi]);base=dict(job_id=jid,trial_id=tid,program=program,**{k:v for k,v in config.items() if isinstance(k,str) and (type(v) in (str,int,float,bool) or v is None) and k not in ['job_id','trial_id','program','source','status']})
  row=dict(base,status=m.get('status',status if not report else ('completed' if report.get('completed_training',True) else 'partial')),schedule=report.get('schedule',m.get('schedule',config.get('schedule','alternating'))),config=config,source=source,initial_A=report.get('initial_losses',{}).get('A'),initial_B=report.get('initial_losses',{}).get('B'),final_A=report.get('final_losses',{}).get('A'),final_B=report.get('final_losses',{}).get('B'),updates_reported=report.get('completed_optimizer_updates_this_run'),measurement_status='reported' if report else 'missing_report')
  segments=report.get('segments',[]);segments=segments if isinstance(segments,list) else [];expected=config.get('blocks',len(segments));expected=expected if type(expected) is int and expected>0 else len(segments)
  blocks=[]
  for i,b in enumerate(segments):
   if not isinstance(b,dict):continue
   active=b.get('active_context');inactive='B' if active=='A' else 'A' if active=='B' else None
   before=b.get('before_losses',{});after=b.get('after_losses',{});before=before if isinstance(before,dict) else {};after=after if isinstance(after,dict) else {}
   ag=b.get('active_loss_gain');ig=b.get('inactive_loss_gain');phase='early' if i<math.ceil(expected/3) else 'middle' if i<math.ceil(2*expected/3) else 'late'
   br=dict(base,phase=phase,block_index=i,start_step=b.get('start_step'),end_step=b.get('end_step'),active_context=active,active_gain=ag,inactive_gain=ig,selectivity=ag-ig if number(ag) and number(ig) else None,active_loss_change=-ag if number(ag) else None,inactive_loss_change=-ig if number(ig) else None,active_abs_change=abs(ag) if number(ag) else None,inactive_abs_change=abs(ig) if number(ig) else None,active_start_loss=before.get(active),inactive_start_loss=before.get(inactive),inactive_to_active=ig/ag if number(ag) and ag>0 and number(ig) else None,source=reader.ref(name,path+['segments',i]))
   for label,gain in [(active,ag),(inactive,ig)]:
    if label and number(gain) and number(before.get(label)) and number(after.get(label)) and abs((before[label]-after[label])-gain)>1e-5:warnings.append(tid+': reported gain differs from before/after arithmetic')
   blocks.append(br);tables['blocks'].append(br)
   contrast=b.get('signed_same_weight_entry_difference')
   if tid+'/boundaries.json' not in reader.manifest and number(contrast):tables['switches'].append(dict(base,step=b.get('start_step'),incoming_context=active,kind='same_weight_context_contrast',signed_effect=contrast,absolute_effect=abs(contrast),source=reader.ref(name,path+['segments',i])))
  row.update(observed_blocks=len(blocks),expected_blocks=expected,active_gain_mean=mean([b['active_gain'] for b in blocks]),inactive_gain_mean=mean([b['inactive_gain'] for b in blocks]),selectivity_mean=mean([b['selectivity'] for b in blocks]),inactive_negative_count=sum(number(b['inactive_gain']) and b['inactive_gain']<0 for b in blocks),selective_block_count=sum(number(b['selectivity']) and b['selectivity']>0 for b in blocks))
  tables['trials'].append(row)
  for phase in ['early','middle','late']:
   for active in sorted({str(b['active_context']) for b in blocks}):
    bs=[b for b in blocks if b['phase']==phase and str(b['active_context'])==active]
    if not bs:continue
    a=stats([b['active_gain'] for b in bs]);b=stats([b['inactive_gain'] for b in bs])
    tables['phases'].append(dict(base,phase=phase,active_context=active,n_blocks=len(bs),active_gain_mean=a['mean'],inactive_gain_mean=b['mean'],selectivity_mean=mean([b['selectivity'] for b in bs]),active_positive=a['positive'],active_negative=a['negative'],active_zero=a['zero'],inactive_positive=b['positive'],inactive_negative=b['negative'],inactive_zero=b['zero'],active_start_loss_mean=mean([b['active_start_loss'] for b in bs]),source=source))
  # Auxiliary files are optional; do not reinterpret absent records as zero effects.
  for suffix in ['boundaries.json','diagnostics.json']:
   filename=tid+'/'+suffix
   if filename not in reader.manifest:continue
   data=reader.get(filename)
   if not isinstance(data,list):warnings.append(filename+': unsupported auxiliary schema');continue
   for j,event in enumerate(data):
    if not isinstance(event,dict):continue
    ref=reader.ref(filename,[j]);step=event.get('step');contrast=event.get('signed_next_minus_previous_loss')
    if number(contrast):tables['switches'].append(dict(base,step=step,incoming_context=event.get('next_context'),kind='same_weight_context_contrast',signed_effect=contrast,absolute_effect=abs(contrast),source=ref))
    forks=event.get('one_update_forks',{});forks=forks if isinstance(forks,dict) else {};g=forks.get('matched_gradient_interventions',{})
    if isinstance(g,dict):
     for k,x in enumerate(g.get('interventions',[])):
      if not isinstance(x,dict):continue
      for context in ['A','B']:
       observed=x.get('observed_loss_gains',{}).get(context);predicted=x.get('predicted_loss_gains',{}).get(context)
       tables['interventions'].append(dict(base,step=step,trained_context=x.get('trained_context'),probe_context=context,eta=x.get('effective_eta'),multiplier=x.get('learning_rate_multiplier'),before_loss=x.get('before_losses',{}).get(context),observed_gain=observed,predicted_gain=predicted,residual=observed-predicted if number(observed) and number(predicted) else None,starting_parameter_sha256=x.get('starting_parameter_sha256'),source=reader.ref(filename,[j,'one_update_forks','matched_gradient_interventions','interventions',k])))
    measurements=event.get('measurements',{});measurements=measurements if isinstance(measurements,dict) else {};history=measurements.get('history_state_assay',{})
    if isinstance(history,dict):
     for k,entry in enumerate(history.get('preceding_histories',[])):
      for destination,values in entry.get('destinations',{}).items():
       signed=values.get('signed_switch_minus_repeat_loss')
       tables['switches'].append(dict(base,step=step,history_index=entry.get('history_index'),incoming_context=destination,kind='destination_matched_history_intervention',signed_effect=signed,absolute_effect=abs(signed) if number(signed) else None,reset_signed_effect=values.get('signed_zero_switch_minus_repeat_loss'),parameters_unchanged=history.get('parameters_unchanged'),interpretation_limit=history.get('interpretation_limit'),source=reader.ref(filename,[j,'measurements','history_state_assay','preceding_histories',k,'destinations',destination])))
 comparisons=reader.get('single_context_comparisons.json')
 if isinstance(comparisons,list):
  for i,c in enumerate(comparisons):
   if not isinstance(c,dict):continue
   for j,b in enumerate(c.get('matched_boundaries',[])):
    if not isinstance(b,dict):continue
    tables['controls'].append(dict(job_id=jid,program=program,trial_id=c.get('alternating_trial'),control_trial=c.get('single_context_trial'),context=c.get('context'),step=b.get('step'),signed_difference=b.get('signed_alternating_minus_single_loss'),alternating_loss=b.get('alternating_context_loss'),control_loss=b.get('single_context_loss'),alternating_exposure=b.get('alternating_training_exposure_to_context'),control_exposure=b.get('single_context_training_exposure'),comparison='equal_total_updates; context exposures may differ',available=c.get('available'),source=reader.ref('single_context_comparisons.json',[i,'matched_boundaries',j])))
 if 'human_sequence_trace.json' in reader.manifest:
  definition=read(Path(root)/'definition.json');protocol_path=Path(root)/definition.get('human_protocol_file','HUMAN_PROTOCOL.json')
  if sha(protocol_path)!=definition.get('human_protocol_sha256'):raise ValueError('Pinned human protocol changed')
  from experiments.srn_human_matched_v1.protocol import score_trace
  raw_human=reader.get('human_sequence_trace.json');scored=score_trace(raw_human,read(protocol_path))
  metadata={}
  for row in raw_human.get('trials',[]):
   if isinstance(row,dict) and isinstance(row.get('trial_id'),str):metadata.setdefault(row['trial_id'],[]).append(row)
  for trial in scored['trials']:
   base=dict(job_id=jid,trial_id=trial['trial_id'],seed=trial['seed'],condition=trial['condition'],schedule_complete=trial['schedule_complete'],source=reader.ref('human_sequence_trace.json',[]))
   explicit=metadata.get(trial['trial_id'],[])
   if len(explicit)==1:
    item=explicit[0];spec=item.get('model_spec',{})
    base.update(setting_metadata(item));base.update(initial_parameter_sha256=item.get('initial_parameter_sha256'),reset_policy=item.get('reset_policy'))
    if isinstance(spec,dict):base.update({'config_'+str(k):v for k,v in spec.items() if type(v) in [str,int,float,bool,type(None)]})
   for row in trial['analyzed_sequences']:tables['human_sequences'].append(dict(base,**row))
   for row in trial['boundaries']:tables['human_boundaries'].append(dict(base,**row))
   for row in trial['block_learning']:
    tables['human_learning'].append(dict(base,block=row['block'],active_context=row['active_context'],A_before=row['loss_before']['A'],B_before=row['loss_before']['B'],A_after=row['loss_after']['A'],B_after=row['loss_after']['B'],A_gain=row['gains']['A'],B_gain=row['gains']['B']))
   if trial['errors'] or trial['probe_errors']:warnings.append('Human trace incomplete for '+str(trial['trial_id']))
 identity=digest(dict(version=VERSION,job_id=jid,sources=reader.sources,program=program,status=status))
 return dict(version=VERSION,identity=identity,job_id=jid,program=program,tables=tables,sources=reader.sources,warnings=sorted(set(warnings)),coverage=dict(trials=len(tables['trials']),human_trials=len(metadata) if 'human_sequence_trace.json' in reader.manifest else 0,human_sequence_rows=len(tables['human_sequences']),human_learning_rows=len(tables['human_learning']),human_boundary_rows=len(tables['human_boundaries']),source_bytes=reader.used,unrecognized_auxiliary_fields_not_inferred=True),provenance='Host arithmetic over hash-verified program-reported JSON; no training/model/checkpoint execution. Blocks are repeated observations, not independent seeds. Same-weight contrasts and history interventions are distinct; missing values remain null.')


def query(data,request):
 allowed={'table','where','columns','group_by','aggregates','limit','offset','job_id'}
 if not isinstance(request,dict) or set(request)-allowed:raise ValueError('Only bounded declarative table queries are supported')
 table=request.get('table','trials')
 if table not in TABLES:raise ValueError('Unknown evidence table')
 rows=data['tables'][table];source_table_rows=len(rows);filter_diagnostics=[];fields={k for r in rows for k in r};where=request.get('where',[])
 if where is None:where=[]
 if isinstance(where,dict):
  where=[where] if set(where)=={'field','op','value'} else [dict(field=k,op='in' if isinstance(v,list) and all(not isinstance(r.get(k),(list,dict)) for r in rows) else 'eq',value=v) for k,v in where.items()]
 if not isinstance(where,list):raise ValueError('Filters must be a list')
 for condition in where:
  if not isinstance(condition,dict) or set(condition)!={'field','op','value'} or condition['field'] not in fields:raise ValueError('Invalid filter')
  op=condition['op'];value=condition['value'];field=condition['field']
  if op not in ['eq','ne','lt','lte','gt','gte','in']:raise ValueError('Unsupported filter operator')
  if op=='in' and not isinstance(value,list):raise ValueError('Membership filter requires a list')
  def matches(row):
   x=row.get(field)
   if op=='eq':return x==value
   if op=='ne':return x!=value
   if op=='in':return x in value
   if not number(x) or not number(value):return False
   return {'lt':x<value,'lte':x<=value,'gt':x>value,'gte':x>=value}[op]
  before=rows;rows=[r for r in rows if matches(r)]
  available=sorted({json.dumps(r.get(field),sort_keys=True) for r in before}) if not rows else []
  filter_diagnostics.append(dict(field=field,op=op,value=value,source_rows=len(before),matching_rows=len(rows),available_values=[json.loads(v) for v in available[:8]],available_value_count=len(available),available_values_complete=len(available)<=8))
 group=request.get('group_by');aggs=request.get('aggregates')
 if isinstance(group,str):group=[group]
 if isinstance(aggs,dict):aggs=[aggs]
 if group is not None or aggs is not None:
  group=group or [];aggs=aggs or []
  if not isinstance(group,list) or any(k not in fields for k in group) or not isinstance(aggs,list):raise ValueError('Invalid aggregation fields/schema')
  for a in aggs:
   if set(a)!={'field','op','as_name'} or a['field'] not in fields or a['op'] not in ['mean','sum','min','max','count','positive_count','negative_count','zero_count'] or not isinstance(a['as_name'],str) or not a['as_name'] or a['as_name'] in set(group)|{'n_rows','n_seeds'}:raise ValueError('Invalid aggregate')
  if len({a['as_name'] for a in aggs})!=len(aggs):raise ValueError('Duplicate aggregate output')
  grouped=defaultdict(list)
  for row in rows:
   key=tuple(row.get(k) for k in group)
   if any(type(x) not in [str,int,float,bool,type(None)] for x in key):raise ValueError('Group keys must be scalar')
   grouped[key].append(row)
  result=[]
  for key,values in sorted(grouped.items(),key=lambda x:str(x[0])):
   r=dict(zip(group,key));r.update(n_rows=len(values),n_seeds=len({v.get('seed') for v in values if v.get('seed') is not None}))
   for a in aggs:
    vs=[v.get(a['field']) for v in values if number(v.get(a['field']))];op=a['op'];r[a['as_name']]=len(vs) if op=='count' else sum(x>0 for x in vs) if op=='positive_count' else sum(x<0 for x in vs) if op=='negative_count' else sum(x==0 for x in vs) if op=='zero_count' else (sum(vs)/len(vs) if op=='mean' else sum(vs) if op=='sum' else min(vs) if op=='min' else max(vs)) if vs else None
    r[a['as_name']+'_n']=len(vs)
   result.append(r)
  rows=result;fields={k for r in rows for k in r}
 offset=request.get('offset',0);limit=request.get('limit');columns=request.get('columns')
 if isinstance(columns,str):columns=[columns]
 if limit is None or limit=='all':limit=len(rows)
 if type(offset) is not int or offset<0 or type(limit) is not int or limit<0:raise ValueError('Offset/limit must be nonnegative integers; null/all selects all rows')
 if columns is not None and (not isinstance(columns,list) or any(k not in fields for k in columns)):raise ValueError('Invalid columns')
 selected=rows[offset:offset+limit]
 if columns is not None:selected=[{k:r.get(k) for k in columns} for r in selected]
 total=len(rows);size_limited=False
 summary=dict(rows_analyzed=len(selected),numeric={k:stats([r.get(k) for r in selected]) for k in sorted({k for r in selected for k,v in r.items() if number(v)})},scope='Descriptive arithmetic over the complete requested result, not independent-seed inference or scientific acceptance')
 return dict(version=VERSION,identity=digest(dict(source=data['identity'],query=request)),source_identity=data['identity'],query=request,normalized_where=where,source_table_rows=source_table_rows,filter_diagnostics=filter_diagnostics,table=table,rows=selected,total_rows=total,offset=offset,returned_rows=len(selected),next_offset=offset+len(selected) if offset+len(selected)<total else None,complete=offset==0 and len(selected)==total,size_limited=size_limited,source_coverage=data.get('coverage'),analysis_summary=summary,provenance=data['provenance'])


def save(root,data):
 folder=Path(root)/'research_records/evidence_tables_v1/objects'/data['identity'];folder.mkdir(parents=True,exist_ok=True)
 path=folder/'TABLES.json';records.seal(path,data)
 for name,rows in data['tables'].items():
  p=folder/(name+'.csv')
  if p.exists():continue
  fields=sorted({k for r in rows for k in r});buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=fields);writer.writeheader()
  for row in rows:writer.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()})
  with p.open('x') as f:f.write(buffer.getvalue())
 return path
