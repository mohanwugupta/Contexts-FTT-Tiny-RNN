"""Read-only scientific export. No model calls or checkpoint deserialization."""
import argparse,collections,hashlib,json,sqlite3,time,zipfile
from pathlib import Path


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root):
 root=Path(root).resolve();study=root/'study';out=root/'analysis';out.mkdir(exist_ok=True)
 if not any((root/n).exists() for n in ['FINISHED.json','BLOCKED.json']):raise ValueError('Export only after the pilot stops')
 with sqlite3.connect((study/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;jobs=[dict(x) for x in db.execute('select * from open_jobs')]
 with sqlite3.connect((root/'lab_accounting/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  calls=[dict(id=x[0],status=x[1],tokens=x[2]) for x in db.execute('select id,status,total from calls')]
 runs=[];integrity=[]
 for job in jobs:
  folder=study/'open_attempts'/job['id'];manifest=folder/'ARTIFACTS.json'
  if manifest.exists():
   for name,expected in read(manifest).items():
    p=folder/'artifacts'/name
    valid=not p.is_symlink() and p.resolve().is_relative_to((folder/'artifacts').resolve()) and p.is_file() and sha(p)==expected
    integrity.append(dict(job_id=job['id'],artifact=name,verified=valid))
  if job['mode']=='evaluate':continue
  plan=json.loads(job['request']);p=folder/'artifacts/report.json';r=read(p) if p.exists() else {}
  dp=folder/'artifacts/diagnostics.json';diagnostics=read(dp) if dp.exists() else {}
  mp=folder/'artifacts/RESEARCH_METADATA.json';metadata=read(mp) if mp.exists() else {}
  segments=r.get('segments',[]);means={}
  for label in ['A','B']:
   rows=[s for s in segments if s.get('active_context')==label and all(type(s.get(k)) in [int,float] for k in ['active_loss_gain','inactive_loss_gain'])]
   if rows:means[label]=dict(n=len(rows),active_gain=sum(s['active_loss_gain'] for s in rows)/len(rows),inactive_gain=sum(s['inactive_loss_gain'] for s in rows)/len(rows),active_greater_fraction=sum(s['active_loss_gain']>s['inactive_loss_gain'] for s in rows)/len(rows))
  contrasts={}
  for label in ['A','B']:
   rows=[s for s in diagnostics.get('descriptive_context_contrasts',[]) if s.get('incoming_context')==label and s.get('return_switch') and type(s.get('signed_incoming_minus_outgoing')) in [int,float]]
   if rows:
    values=[s['signed_incoming_minus_outgoing'] for s in rows]
    contrasts[label]=dict(n=len(values),mean=sum(values)/len(values),positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),zero=sum(v==0 for v in values))
  ep=study/'open_evaluations'/(job['id']+'.json')
  runs.append(dict(job_id=job['id'],program=job['program'],status=job['status'],mode=job['mode'],parent=job['parent'],request=plan['request'],architecture=metadata.get('architecture'),parameter_count=metadata.get('parameter_count'),initial_parameter_sha256=metadata.get('initial_parameter_sha256'),initial_losses=r.get('initial_losses'),final_losses=r.get('final_losses'),control_final_losses=r.get('control_final_losses'),mean_segment_gains=means,return_context_contrasts=contrasts,reported_updates=r.get('completed_optimizer_updates_this_run'),main_updates=r.get('completed_main_updates_this_run'),host_evaluation=read(ep) if ep.exists() else None,process=read(folder/'PROCESS.json') if (folder/'PROCESS.json').exists() else None))
 summary=dict(exported_at=time.time(),status='completed' if (root/'FINISHED.json').exists() else 'blocked',completion=read(root/'FINISHED.json') if (root/'FINISHED.json').exists() else read(root/'BLOCKED.json'),calls=calls,accounted_tokens=sum(x['tokens'] or 0 for x in calls),unreconciled_calls=[x['id'] for x in calls if x['status']!='reconciled'],job_counts=dict(collections.Counter((j['mode']+':'+j['status']) for j in jobs)),runs=runs,artifact_integrity=integrity,all_artifact_hashes_verified=bool(integrity) and all(x['verified'] for x in integrity),visibility={p.parent.name:read(p) for p in (study/'open_rounds').glob('*/VISIBILITY.json')},scope='Host endpoint CE is independently recomputed; other measurements and update counts are source-audited program reports. Context contrasts are descriptive, not causal switch costs. Seeds are sampling units; blocks are repeated observations.')
 correction=root/'evidence-review-v2'
 if correction.exists():
  if not any((correction/n).exists() for n in ['CORRECTION_FINISHED.json','CORRECTION_BLOCKED.json']):raise ValueError('Corrective review still active; do not publish an incomplete export')
  with sqlite3.connect((correction/'lab_accounting/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
   extra=[dict(id='evidence-review-v2/'+x[0],status=x[1],tokens=x[2]) for x in db.execute('select id,status,total from calls')]
  summary['calls']+=extra;summary['accounted_tokens']+=sum(x['tokens'] or 0 for x in extra);summary['unreconciled_calls']+=[x['id'] for x in extra if x['status']!='reconciled']
  cp=correction/'CORRECTION_FINISHED.json';summary['corrective_review']=read(cp) if cp.exists() else read(correction/'CORRECTION_BLOCKED.json')
 (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
 # Static scientific figures from saved JSON; never import generated source.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(12,8));colors=plt.get_cmap('tab10')
 for i,run in enumerate(runs):
  folder=study/'open_attempts'/run['job_id']/'artifacts';dp=folder/'diagnostics.json';d=read(dp) if dp.exists() else {};label='seed '+str(run['request'].get('seed','?'))+' '+str(run['request'].get('start_context','?'))+'-first';color=colors(i%10)
  boundaries=d.get('boundaries',[])
  for context,style in [('A','-'),('B','--')]:
   rows=[b for b in boundaries if isinstance(b.get('losses',{}).get('alternating',{}).get(context),(int,float))]
   if rows:axes[0,0].plot([b['step'] for b in rows],[b['losses']['alternating'][context] for b in rows],style,color=color,label=label+' '+context)
  for context,marker in [('A','o'),('B','x')]:
   rows=[b for b in d.get('descriptive_context_contrasts',[]) if b.get('incoming_context')==context and b.get('return_switch')]
   if rows:axes[0,1].plot([b['step'] for b in rows],[b['signed_incoming_minus_outgoing'] for b in rows],marker=marker,color=color,alpha=.65,label=label+' →'+context)
  p=folder/'report.json';r=read(p) if p.exists() else {};segments=r.get('segments',[])
  if segments:
   axes[1,0].plot([s['end_step'] for s in segments],[s['active_loss_gain']-s['inactive_loss_gain'] for s in segments],color=color,label=label)
   for context,style in [('A','-'),('B','--')]:
    rows=[s for s in segments if s.get('active_context')==context and s.get('active_loss_gain',0)>0]
    axes[1,1].plot([s['end_step'] for s in rows],[s['inactive_loss_gain']/s['active_loss_gain'] for s in rows],style,color=color,label=label+' active '+context)
 for ax,title in zip(axes.flat,['Loss at saved boundaries (A solid, B dashed)','Signed return-context contrast (not causal cost)','Active minus inactive loss improvement per block','Inactive / active loss improvement']):
  ax.set_title(title);ax.set_xlabel('Main optimizer step');ax.grid(alpha=.2)
  if ax.lines:ax.legend(fontsize=6)
 axes[0,0].set_yscale('log');axes[0,1].axhline(0,color='gray',lw=.7);axes[1,0].axhline(0,color='gray',lw=.7);axes[1,1].axhline(1,color='gray',lw=.7)
 fig.suptitle('Behavior-only SRN pilot: saved program-reported trajectories');fig.tight_layout();fig.savefig(out/'behavioral_evidence.png',dpi=170);plt.close(fig)
 # Allow-list scientific data and receipts. Exclude CLI state, raw role streams,
 # authentication, runtime binaries, mounted dependencies and active databases.
 paths=[]
 for p in root.glob('*.json'):paths.append(p)
 for folder in ['analysis','requests','replies']:
  paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and p.name!='ARTIFACT_INDEX.json')
 paths.extend((root/'calls').glob('*/RECEIPT.json'))
 if correction.exists():
  paths.extend(correction.glob('*.json'))
  paths.extend((correction/'calls').glob('*/RECEIPT.json'))
  for folder in ['requests','replies']:paths.extend((correction/folder).glob('*.json'))
 for subtree in ['study','io_fixture']:
  base=root/subtree
  for p in base.rglob('*'):
   rel=p.relative_to(base).parts
   if not p.is_file() or p.is_symlink():continue
   if 'artifacts' in rel or 'research_records' in rel or 'research_cycle' in rel or 'open_programs' in rel or 'open_rounds' in rel or 'analysis_reviews' in rel or 'open_evaluations' in rel or 'role_replies' in rel or ('source' in rel and p.suffix in ['.py','.md']) or ('program' in rel and p.suffix=='.py') or p.name in ['definition.json','TRAINING.json','EVALUATION.json','EVIDENCE_BOARD.json','PROCESS.json','LIFECYCLE.json','ARTIFACTS.json','RESULT.json']:
    paths.append(p)
 paths=sorted({p for p in paths if p.is_file() and not p.is_symlink()})
 manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in paths}
 (out/'ARTIFACT_INDEX.json').write_text(json.dumps(manifest,indent=2)+'\n')
 archive=root.parent/(root.name+'-results.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in paths:z.write(p,str(p.relative_to(root)))
  z.write(out/'ARTIFACT_INDEX.json','analysis/ARTIFACT_INDEX.json')
 with zipfile.ZipFile(archive) as z:
  if z.testzip() is not None:raise ValueError('Archive integrity failure')
 print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),tokens=summary['accounted_tokens'],job_counts=summary['job_counts'],verified_artifacts=len(integrity))))
 return summary


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);export(p.parse_args().out)
