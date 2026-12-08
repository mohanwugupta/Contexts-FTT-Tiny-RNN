"""Saved-data only. No agent calls, training, model loading or ledger writes."""
import argparse,collections,hashlib,json,math,sqlite3,statistics,time
from pathlib import Path
import pandas as pd
from .metrics import ce,boundaries,late_gains

FINAL='open-ddf41a448e6f037e40281f5a4f45c59f'

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def analyze(root,out,paper):
 root=Path(root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);sources={};issues=[]
 def source(p):
  p=Path(p);sources[str(p)]=sha(p);return json.loads(p.read_text())
 protected={n:sha(root/n) for n in ['START.json','definition.json','HUMAN_PROTOCOL.json','TRAINING.json','EVALUATION.json','FINISHED.json']}
 sequence=[];learning=[];boundary=[];summaries=[];inventories=[];assays=[];traces={};duplicates=[];logical={};matching=[]
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;jobs=[dict(r) for r in db.execute('SELECT * FROM open_jobs ORDER BY rowid')];programs={r['id']:json.loads(r['value']) for r in db.execute('SELECT * FROM open_programs')};calls=[dict(status=s,count=n,tokens=t) for s,n,t in db.execute('SELECT status,count(*),sum(total) FROM calls GROUP BY status')]
 for job in jobs:
  if job['mode']=='evaluate':continue
  folder=root/'open_attempts'/job['id']/'artifacts';manifest=source(folder.parent/'ARTIFACTS.json')
  def artifact(name):
   if name not in manifest:return None
   p=folder/name
   if p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()) or sha(p)!=manifest[name]:raise ValueError('Artifact changed: '+str(p))
   return source(p)
  trace=artifact('human_sequence_trace.json');returned=artifact('RETURN.json') or {};request=json.loads(job['request']);result=json.loads(job['result'] or '{}');program=programs[job['program']];source_hash=hashlib.sha256(program['source'].encode()).hexdigest()
  if source_hash!=result.get('source_sha256'):issues.append(dict(job=job['id'],issue='Source identity mismatch'))
  write(out/(job['program']+'-source.json'),dict(id=job['program'],source_sha256=source_hash,source=program['source']))
  trials=(trace or {}).get('trials',[]);inventories.append(dict(job_id=job['id'],program=job['program'],status=job['status'],trials=len(trials),seeds=sorted({t.get('seed') for t in trials}),reported_updates=returned.get('completed_optimizer_updates_this_run'),CPU_seconds=result.get('CPU_seconds'),request=request.get('request'),primary_protocol_id=(trace or {}).get('protocol_id')))
  audit_path=root/'human_protocol_audits'/(job['id']+'.json');audit=source(audit_path) if audit_path.exists() else {};audits={t['trial_id']:t for t in audit.get('trials',[])}
  for t in trials:
   config=t.get('model_spec') or t.get('configuration') or {};config_id=digest(config);tid=t['trial_id'];key=job['id']+'/'+tid;shared=dict(job_id=job['id'],program=job['program'],source_sha256=source_hash,trial_id=tid,key=key,seed=t.get('seed'),condition=t['condition'],config_id=config_id,setting_index=t.get('setting_index',t.get('configuration_id')),**{'config_'+k:v for k,v in config.items() if type(v) in [str,int,float,bool,type(None)]})
   rows=[]
   for r in t.get('sequences',[]):
    item=dict(shared,block=r['block'],sequence=r['sequence'],context=r['context'],loss=ce(r['probabilities']));item['primary']=r['sequence']!=1;rows.append(item);sequence.append(item)
   bs=boundaries(rows)
   for b in bs:
    row=dict(shared,**b);row['incoming_context']=next(r['context'] for r in rows if r['block']==b['block'] and r['sequence']==2);boundary.append(row)
   probe={}
   for p in t.get('block_probes',[]):
    coord=(p['block'],p['when'])
    if coord in probe:issues.append(dict(job=job['id'],trial=tid,issue='Duplicate probe'))
    probe[coord]={c:ce(p[c]) for c in ['A','B']}
   ls=[]
   for b in range(1,11):
    if (b,'before') not in probe or (b,'after') not in probe:continue
    active=next((r['context'] for r in rows if r['block']==b),None);row=dict(shared,block=b,active_context=active)
    for c in ['A','B']:row[c+'_before']=probe[b,'before'][c];row[c+'_after']=probe[b,'after'][c];row[c+'_gain']=row[c+'_before']-row[c+'_after']
    row['active_gain']=row[active+'_gain'] if active in ['A','B'] else None;inactive='B' if active=='A' else 'A';row['inactive_gain']=row[inactive+'_gain'] if active in ['A','B'] else None;row['selectivity']=row['active_gain']-row['inactive_gain'] if active in ['A','B'] else None;row['phase']='early' if b<=3 else 'late' if b>=8 else 'middle';ls.append(row);learning.append(row)
   if tid in audits:
    expected=audits[tid];observed={(b['block']):b for b in bs}
    for b in expected['boundaries']:
     if abs(b['signed']-observed[b['block']]['signed'])>1e-12:raise ValueError('Independent boundary arithmetic differs')
    for b in expected['block_learning']:
     actual=next(x for x in ls if x['block']==b['block'])
     for c in ['A','B']:
      if abs(b['gains'][c]-actual[c+'_gain'])>1e-12:raise ValueError('Independent probe arithmetic differs')
   primary_hash=digest(dict(sequences=t.get('sequences'),probes=t.get('block_probes')));unit=(source_hash,config_id,t.get('seed'),t['condition'],t.get('initial_parameter_sha256'));duplicate_of=logical.get(unit)
   if duplicate_of:
    duplicates.append(dict(key=key,previous_key=duplicate_of['key'],identical_primary=duplicate_of['hash']==primary_hash));unique=duplicate_of['hash']!=primary_hash
   else:unique=True;logical[unit]=dict(key=key,hash=primary_hash)
   traces[key]=dict(trial=t,shared=shared,unique=unique)
   control_init=t.get('initial_parameter_sha256');initial_file='trials/'+tid+'/initial_weights.npz';blob=None
   if initial_file in manifest:
    initial=folder/initial_file
    if sha(initial)!=manifest[initial_file]:raise ValueError('Initial tensor blob changed')
    sources[str(initial)]=manifest[initial_file];blob=manifest[initial_file]
   matching.append(dict(job_id=job['id'],config_id=config_id,seed=t.get('seed'),condition=t['condition'],declared_initial=control_init,initial_blob_sha256=blob))
   late=late_gains(ls);initial=next((r['loss'] for r in rows if r['block']==1 and r['sequence']==2),None);final=next((r['loss'] for r in rows if r['block']==10 and r['sequence']==10),None)
   summaries.append(dict(shared,primary_unique=unique,initial_parameter_sha256=control_init,primary_trace_sha256=primary_hash,complete=len(rows)==100 and len(bs)==9,initial_analyzed_loss=initial,final_loss=final,mean_abs_boundary=statistics.fmean(b['absolute'] for b in bs) if bs else None,late_abs_boundary=statistics.fmean(b['absolute'] for b in bs if b['block']>=8) if bs else None,late_positive_boundaries=sum(b['signed']>0 for b in bs if b['block']>=8),late_boundaries=sum(b['block']>=8 for b in bs),late_active_gain=late['active_gain'],late_inactive_gain=late['inactive_gain'],late_inactive_negative=late['inactive_negative']))
  assay=artifact('one_update_assays.json') or {}
  for a in assay.get('records',[]):
   before=a.get('common_before_probabilities');after=a.get('after_probabilities');row=dict(job_id=job['id'],program=job['program'],source_sha256=source_hash,trial_id=a.get('trial_id'),seed=a.get('seed'),condition=a.get('condition'),block=a.get('block'),branch=a.get('branch'),update_context=a.get('update_context'),initial_hash=a.get('branch_initial_parameter_sha256'),primary_parameters_unchanged=a.get('primary_parameters_unchanged'),primary_optimizer_state_unchanged=a.get('primary_optimizer_state_unchanged'),primary_cursor_unchanged=a.get('primary_cursor_unchanged'),primary_rng_restored=a.get('primary_rng_restored'),before_probabilities_sha256=digest(before) if before else None,model_spec=a.get('effective_configuration'))
   if before and after:
    for c in ['A','B']:row[c+'_gain']=ce(before[c])-ce(after[c]);row[c+'_probability_max_change']=max(abs(x-y) for br,ar in zip(before[c],after[c]) for x,y in zip(br,ar))
    u=a.get('update_context');row['trained_context_preference']=row[u+'_gain']-row[('B' if u=='A' else 'A')+'_gain'] if u in ['A','B'] else None
   assays.append(row)
 dfs={name:pd.DataFrame(data) for name,data in [('sequences',sequence),('learning',learning),('boundaries',boundary),('trials',summaries),('assays',assays),('initialization_pairing',matching)]}
 for name,df in dfs.items():df.to_csv(out/(name+'.csv'),index=False)
 write(out/'job_inventory.json',inventories);write(out/'duplicates.json',duplicates)
 # Paired relative discontinuity uses each seed's corresponding A/B-only controls.
 ratios=[];td=dfs['trials'];selected=td[(td.program=='srn_presentation_oneupdate_v3') & td.primary_unique]
 for (config,seed),g in selected.groupby(['config_id','seed']):
  controls=g[g.condition.isin(['A_only','B_only'])];alternating=g[g.condition.isin(['alternating_A','alternating_B'])]
  if len(controls)!=2 or len(alternating)!=2:continue
  baseline=float(controls.mean_abs_boundary.mean());row=dict(config_id=config,seed=int(seed),control=float(baseline),alternating=float(alternating.mean_abs_boundary.mean()),boundary_ratio=float(alternating.mean_abs_boundary.mean()/baseline),late_active_gain=float(alternating.late_active_gain.mean()),late_inactive_gain=float(alternating.late_inactive_gain.mean()),seed_count=1)
  row.update({k:g.iloc[0][k] for k in g.columns if k.startswith('config_')});ratios.append(row)
 pd.DataFrame(ratios).to_csv(out/'fixed_setting_seed_comparisons.csv',index=False)
 rs=pd.DataFrame(ratios)
 summary=rs.groupby(['config_presentation_strength','config_cue_strength','config_learning_rate']).agg(seeds=('seed','count'),boundary_ratio_mean=('boundary_ratio','mean'),boundary_ratio_min=('boundary_ratio','min'),boundary_ratio_max=('boundary_ratio','max'),late_active_gain=('late_active_gain','mean'),late_inactive_gain=('late_inactive_gain','mean')).reset_index()
 summary['transfer_fraction']=summary.late_inactive_gain/summary.late_active_gain
 summary.to_csv(out/'fixed_setting_summary.csv',index=False)
 # Source lineage for the archived human aggregates, not a new human fit.
 human_path=Path(paper)/'references/canonical/human-behavior/transition_summary.csv'
 registry=source(Path(paper)/'config/release_manifest.json')
 def entries(value):
  if isinstance(value,dict):
   yield value
   for child in value.values():yield from entries(child)
  elif isinstance(value,list):
   for child in value:yield from entries(child)
 registered=next(x['sha256'] for x in entries(registry) if x.get('reference')=='references/canonical/human-behavior/transition_summary.csv')
 if sha(human_path)!=registered:raise ValueError('Human reference differs from release registry')
 sources[str(Path(paper)/'manuscript/manuscript.pdf')]=sha(Path(paper)/'manuscript/manuscript.pdf')
 human=pd.read_csv(human_path);sources[str(human_path)]=sha(human_path);human.to_csv(out/'human_reference_transition_summary.csv',index=False)
 baseline=float(human[human.condition.isin(['Maze','Melody'])]['mean'].mean());human_ratio=float(human[human.condition=='Maze-Melody']['mean'].iloc[0]/baseline)
 result=dict(schema='human-matched-retrospective-v1',analyzed_at=time.time(),root=str(root),final_job=FINAL,job_count=len(jobs),training_jobs=len(inventories),total_saved_primary_trials=len(summaries),unique_primary_trials=sum(x['primary_unique'] for x in summaries),explicit_seed_labels=sorted({x['seed'] for x in summaries}),duplicate_primary_records=duplicates,issues=issues,all_probability_and_host_audit_arithmetic_verified=True,human_reference_boundary_ratio=human_ratio,model_role_calls=calls,protected_hashes=protected,sources=sources,scientific_scope='Post-hoc descriptive replication audit; no new training, role call, hidden-state fit or quantitative human RT fit')
 # Verify matching first-block trajectories, which cannot encode advance mixing costs.
 first=[];sq=dfs['sequences'];sq=sq[sq.block==1]
 for (job,config,seed),g in sq.groupby(['job_id','config_id','seed']):
  for alt,control in [('alternating_A','A_only'),('alternating_B','B_only')]:
   a=g[g.condition==alt].sort_values('sequence');b=g[g.condition==control].sort_values('sequence')
   if len(a)==10 and len(b)==10:first.append(dict(job_id=job,config_id=config,seed=int(seed),alternating=alt,control=control,maximum_loss_difference=float(max(abs(a.loss.to_numpy()-b.loss.to_numpy())))))
 pd.DataFrame(first).to_csv(out/'first_block_matched_controls.csv',index=False)
 result['human_reference_registry_verified']=True
 result['first_block_matched_comparisons']=len(first)
 result['first_block_maximum_difference']=max(x['maximum_loss_difference'] for x in first)
 write(out/'AUDIT.json',result)
 if any(sha(root/n)!=v for n,v in protected.items()):raise ValueError('Protected run inputs changed')
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--paper',required=True);a=p.parse_args();print(json.dumps({k:v for k,v in analyze(a.run,a.out,a.paper).items() if k not in ['sources','protected_hashes','duplicate_primary_records']},indent=2))
