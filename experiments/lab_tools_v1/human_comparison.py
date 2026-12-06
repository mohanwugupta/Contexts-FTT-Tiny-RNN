"""Independent-unit summaries and separate-unit human/model reports. No fitting."""
import collections,json,math,random
from pathlib import Path
from research_search.common import read,sha
from . import api


def summarize(rows):
 groups=collections.defaultdict(list)
 for row in rows:groups[tuple(row.get(k) for k in ['domain','metric','unit','condition','block','configuration'])].append(row)
 out=[]
 for key,values in sorted(groups.items(),key=lambda x:str(x[0])):
  units=collections.defaultdict(list);missing=0
  for r in values:
   if r.get('unit_id') is None:missing+=1
   else:units[str(r['unit_id'])].append(r['value'])
  # Duplicate rows within a participant/initialization do not increase n.
  means=[sum(x)/len(x) for x in units.values()];est=sum(means)/len(means) if means and not missing else values[0]['value'] if len(values)==1 else None
  ci=None
  if len(means)>=2 and not missing:
   rng=random.Random(0);samples=sorted(sum(rng.choices(means,k=len(means)))/len(means) for _ in range(2000));ci=[samples[49],samples[1949]]
  out.append(dict(zip(['domain','metric','unit','condition','block','configuration'],key),mean=est,aggregation_status='ambiguous_unidentified_units' if est is None else 'available',rows=len(values),identified_units=len(units),missing_unit_rows=missing,bootstrap_95_CI=ci,interval_method='2000 independent-unit bootstrap draws, seed0' if ci else 'not estimated',reported_uncertainty=[r.get('uncertainty') for r in values if r.get('uncertainty') is not None],reported_n=[r.get('n') for r in values if r.get('n') is not None]))
 return out


def load_human(path):
 data=read(path)
 if data.get('schema')!='human-comparison-v1' or data.get('data_kind') not in ['participant','published_aggregate','digitized_aggregate']:raise ValueError('Explicit human schema and data_kind required')
 if not isinstance(data.get('source_url'),str) or not data['source_url'].startswith('https://') or not data.get('measurement_description'):raise ValueError('Human source and measurement description required')
 rows=[]
 for r in data.get('rows',[]):
  if any(k not in r for k in ['metric','unit','condition','block','value']) or type(r['value']) not in (int,float) or not math.isfinite(r['value']):raise ValueError('Invalid human observation')
  if r['metric'] not in ['learning','boundary_absolute','boundary_signed','active_gain','inactive_gain'] or r['unit'] not in ['ms','s','accuracy','error_rate']:raise ValueError('Declare supported human measurement and units; CE is a model analogue')
  if data['data_kind']=='participant' and not isinstance(r.get('participant_id'),(str,int)):raise ValueError('Participant identifier required')
  rows.append(dict(r,domain='human',configuration=data.get('dataset_id'),unit_id=r.get('participant_id') if data['data_kind']=='participant' else None))
 return data,rows


def model_rows(root,jobs):
 rows=[];sources=[]
 for jid in jobs:
  data=api.observations(root,jid);sources.append(data['source'])
  for t in data['trials']:
   meta=data['raw_trial_metadata'].get(t['trial_id'],{});config=jid+':'+str(meta.get('config_id') or meta.get('configuration_id') or 'configuration-unverified')
   # Same seed/hash reused in multiple jobs is one trained-unit identifier.
   unit=t.get('initial_parameter_sha256');unit=None if not unit or not isinstance(t.get('seed'),int) else unit
   base=dict(domain='model',unit='CE',condition=t['condition'],configuration=config,unit_id=unit,seed=t['seed'],job_id=jid,trial_id=t['trial_id'])
   by_block=collections.defaultdict(list)
   for r in t['analyzed_sequences']:by_block[r['block']].append(r['loss'])
   for block,values in by_block.items():rows.append(dict(base,metric='learning',block=block,value=sum(values)/len(values)))
   for r in t['boundaries']:
    rows.append(dict(base,metric='boundary_absolute',block=r['block'],value=r['absolute']));rows.append(dict(base,metric='boundary_signed',block=r['block'],value=r['signed']))
 return rows,sources


def report(root,jobs,destination,human_path=None):
 out=api.output_directory(destination,[root]);rows,sources=model_rows(root,jobs);human=None
 if human_path:human,hr=load_human(human_path);rows+=hr
 summaries=summarize(rows);result=dict(schema='human-model-report-v1',human_status='provided' if human else 'missing',human_provenance=dict(path=str(Path(human_path).resolve()),sha256=sha(human_path),source_url=human['source_url'],data_kind=human['data_kind'],measurement_description=human['measurement_description']) if human else None,model_sources=sources,rows=rows,summaries=summaries,claims='Separate measurements. No CE-to-RT transformation, cross-unit score, causal mechanism verdict or full human match asserted.',limits='Bootstrap units are declared participants or seed/initialization identities within explicit configuration. One lab per arm remains one lab. Digitized/aggregate data retain reported uncertainty; they do not acquire participant-level confidence intervals.')
 entry=api.export(out/'COMPARISON.json',result)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 domains=['human','model'] if human else ['model']
 fig,axes=plt.subplots(len(domains),2,figsize=(12,4*len(domains)),squeeze=False)
 for rowidx,domain in enumerate(domains):
  for col,metric in enumerate(['learning','boundary_absolute']):
   ax=axes[rowidx,col];selected=[r for r in summaries if r['domain']==domain and r['metric']==metric];groups=collections.defaultdict(list)
   for r in selected:groups[(r['condition'],r['configuration'],r['unit'])].append(r)
   # Different human measurement units get distinct panels, never mixed scales.
   units={r['unit'] for r in selected}
   if len(units)>1:ax.text(.05,.5,'Mixed units: inspect JSON or supply one measurement per report',transform=ax.transAxes);continue
   for (condition,cfg,unit),series in groups.items():
    series.sort(key=lambda r:r['block']);line=ax.plot([r['block'] for r in series],[r['mean'] for r in series],label=condition+' / '+str(cfg)[:18])[0]
    complete=[r for r in series if r['bootstrap_95_CI']]
    if complete:ax.fill_between([r['block'] for r in complete],[r['bootstrap_95_CI'][0] for r in complete],[r['bootstrap_95_CI'][1] for r in complete],color=line.get_color(),alpha=.15)
   ax.set_title(domain+' '+metric);ax.set_xlabel('Block');ax.set_ylabel(next(iter(units)) if units else 'not available')
   if not selected:ax.text(.05,.5,'Human evidence not supplied' if domain=='human' else 'No saved measurements',transform=ax.transAxes)
   if groups:ax.legend(fontsize=6)
 fig.tight_layout();image=out/'comparison.png';fig.savefig(image,dpi=130);plt.close(fig)
 patterns=pattern_table(root,jobs)
 api.export(out/'PATTERNS.json',patterns)
 text='# Behavioral pattern report\n\nThe goal is to mirror human behavioral patterns, not fit CE numerically to RT.\n\nHuman measurements: '+result['human_status']+'. Optional source data remain in their original units.\n\n'+result['claims']+'\n\n'+result['limits']+'\n\n| Feature | Model observation | Interpretation |\n|---|---|---|\n'
 for r in patterns['trials']:text+='| '+r['trial_id']+' | '+json.dumps(r['observations'])+' | Compare the corresponding human pattern; no automatic full-match verdict |\n'
 text+='\n![Behavioral trajectories](comparison.png)\n'
 path=out/'REPORT.md'
 if path.exists() and path.read_text()!=text:raise ValueError('Existing comparison report differs')
 path.write_text(text)
 return dict(report=str(path),figure=str(image),export=entry,human_status=result['human_status'],model_calls=0,numerical_jobs=0)


def pattern_table(root,jobs):
 trials=[]
 for jid in jobs:
  data=api.observations(root,jid)
  summaries={t['trial_id']:t for t in api.trial_summaries(data)}
  for t in data['trials']:
   by_block=collections.defaultdict(list)
   for r in t['analyzed_sequences']:by_block[r['block']].append(r['loss'])
   s=summaries[t['trial_id']]
   initial=by_block.get(1,[]);final=by_block.get(10,[])
   gain=s['mean_active_gain'];transfer=s['mean_inactive_gain']
   trials.append(dict(job_id=jid,trial_id=t['trial_id'],condition=t['condition'],seed=t['seed'],observations=dict(learning_CE_reduction=(sum(initial)/len(initial)-sum(final)/len(final)) if initial and final else None,active_minus_inactive_gain=gain-transfer if gain is not None and transfer is not None else None,signed_inactive_transfer=transfer,early_absolute_boundary=s['early_absolute_boundary'],late_absolute_boundary=s['late_absolute_boundary'],signed_boundary=s['mean_signed_boundary']),scientific_verdict='unassessed'))
 return dict(schema='behavioral-patterns-v1',goal='Mirror human relationships and time courses under matched task conditions; no CE/RT numerical fitting',features=['Learning trajectory','Preferential active-context learning','Signed inactive-context transfer/deterioration','Absolute boundary time course relative to single-context controls','Both context orders'],trials=trials,limitations='Source-specific human pattern and all matched controls must be assessed by the scientist. Descriptive directions alone do not prove separate representations.')
