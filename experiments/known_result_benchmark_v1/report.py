"""Read saved benchmark artifacts; never run models, training or checkpoints."""
import argparse,collections,hashlib,html,json,sqlite3,time,zipfile
from pathlib import Path


def read(p):return json.loads(Path(p).read_text())
def hashed(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(root):
 root=Path(root).resolve();data=dict(at=time.time(),root=str(root),status='running',reference=None,target=None)
 if (root/'LAB_FINISHED_CORRECTED.json').exists():data['status']='completed';data['completion']=read(root/'LAB_FINISHED_CORRECTED.json')
 elif (root/'LAB_FINISHED.json').exists():data['status']='completed';data['completion']=read(root/'LAB_FINISHED.json')
 elif (root/'LAB_BLOCKED.json').exists():data['status']='blocked';data['blocked']=read(root/'LAB_BLOCKED.json')
 data['authorization']=read(root/'AUTHORIZATION.json')
 if (root/'analysis/REFERENCE_SUMMARY.json').exists():data['reference']=read(root/'analysis/REFERENCE_SUMMARY.json')
 if (root/'REFERENCE_ASSESSMENT.json').exists():data['reference_agent_interpretation']=read(root/'REFERENCE_ASSESSMENT.json')
 target=root/'target-only';db=target/'data/campaign.sqlite'
 if db.exists():
  with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
   c.row_factory=sqlite3.Row;rows=[dict(x) for x in c.execute('select * from open_jobs')]
  jobs=[]
  for row in rows:
   plan=json.loads(row['request']);folder=target/'open_attempts'/row['id']
   item=dict(job_id=row['id'],status=row['status'],request=plan,report=read(folder/'artifacts/report.json') if (folder/'artifacts/report.json').exists() else None)
   if (folder/'PROCESS.json').exists():item['process']=read(folder/'PROCESS.json')
   jobs.append(item)
  data['target']=dict(unique_jobs=len(jobs),counts=dict(collections.Counter(x['status'] for x in jobs)),jobs=jobs,development_assessment=read(target/'CORRECTED_DEVELOPMENT_ASSESSMENT.json') if (target/'CORRECTED_DEVELOPMENT_ASSESSMENT.json').exists() else read(target/'DEVELOPMENT_ASSESSMENT.json') if (target/'DEVELOPMENT_ASSESSMENT.json').exists() else None,heldout=read(target/'HOLDOUT_CORRECTED.json') if (target/'HOLDOUT_CORRECTED.json').exists() else read(target/'HOLDOUT.json') if (target/'HOLDOUT.json').exists() else None)
 with sqlite3.connect((root/'lab_accounting/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as c:
  data['calls']=[dict(id=x[0],status=x[1],actual_tokens=x[2],reserved_estimate=x[3]) for x in c.execute('select id,status,total,reserved from calls')]
  data['weekly_allowance']=json.loads(c.execute("select value from meta where key='weekly_allowance'").fetchone()[0])
 if (root/'analysis/TARGET_SUMMARY.json').exists():data['heldout_summary']=read(root/'analysis/TARGET_SUMMARY.json')
 data['accounted_tokens']=sum(x['actual_tokens'] or 0 for x in data['calls']);data['unresolved_calls']=[x['id'] for x in data['calls'] if x['status']!='reconciled']
 role_receipts=[]
 for p in sorted((root/'calls').glob('*/RECEIPT.json')):
  r=read(p);role_receipts.append(dict(path=str(p.relative_to(root)),passed=r.get('passed'),cleanup=r.get('resources_removed'),CPU_seconds=r.get('CPU_seconds'),relay_CPU_seconds=r.get('relay_CPU_seconds'),isolation_passed=r.get('isolation',{}).get('passed'),wall_seconds=r.get('wall_seconds')))
 data['role_receipts']=role_receipts
 data['information_boundary_checks']=[dict(path=str(p.relative_to(root)),prompt_sha256=read(p)['prompt_sha256'],answer_withheld=read(p)['answer_withheld']) for p in sorted((root/'requests').glob('target*.json'))]
 return data


def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out).resolve();data=summarize(root);analysis=root/'analysis';analysis.mkdir(exist_ok=True)
 (analysis/'BENCHMARK_SUMMARY.json').write_text(json.dumps(data,indent=2)+'\n')
 ref=data.get('reference') or {};rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [x['condition'],round(x['mean_absolute_boundary_change'],5),round(x['mean_final_centroid_distance'],5),round(x['mean_final_ce'],5)])+'</tr>' for x in ref.get('cells',[]))
 body='<h1>Known-result benchmark</h1><p>Status: '+html.escape(data['status'])+'</p><p>The reference-assisted pilot uses original reference code, five paired seeds and four factorial conditions. It is separate from the linear-activation task. The target-only pilot searches configurations in the same fixed tanh SRN class; it is not unrestricted architecture discovery.</p><h2>Reference numerical pilot</h2><table><tr><th>Scale/context</th><th>Absolute boundary gap</th><th>Centroid distance</th><th>Final CE</th></tr>'+rows+'</table><img src="reference_factorial.png" style="max-width:100%"><p>Absolute boundary change is not a positive signed switching cost. All seeds and higher-error outcomes are retained. Twenty initial infrastructure failures occurred before training, were preserved and corrected; they are not independent scientific negative results.</p>'
 if data.get('reference_agent_interpretation'):body+='<h2>Reference coordinator interpretation</h2><p>'+html.escape(data['reference_agent_interpretation']['interpretation']['assessment'])+'</p><p>'+html.escape(data['reference_agent_interpretation']['interpretation']['limitations'])+'</p>'
 if data.get('target'):
  t=data['target'];body+='<h2>Behavioral-target recovery</h2><p>Unique numerical attempts: '+str(t['unique_jobs'])+'; statuses: '+html.escape(str(t['counts']))+'. Development uses seeds101/102; any held-out assessment uses103/104/105, with results withheld from agents.</p>'
  if t.get('development_assessment'):body+='<p>'+html.escape(t['development_assessment']['assessment'])+'</p><p>'+html.escape(t['development_assessment']['limitations'])+'</p>'
 if data.get('heldout_summary'):
  body+='<h2>Held-out observations</h2><img src="target_heldout.png" style="max-width:100%"><p>The selected regime averaged active-context loss improvement0.11874 versus inactive-context improvement0.06176 per block over three new seeds. This is preferential learning with substantial shared improvement. Its mean signed B→A change was negative in seed105. Lowering context-input scale weakened selectivity in each matched seed; lowering global scale did not uniformly weaken it. These results are partial support, not a complete recovery of the behavioral target or the paper’s full interaction.</p>'
 if (root/'EVIDENCE_REPAIR.json').exists():
  body+='<h2>System finding and repair</h2><p>The original compact view evicted all measured experiment bodies while retaining long planning text. Reviewers correctly withheld judgment and the coordinator reused completed work. The corrected view prioritizes measurements, seed/configuration mappings, signed effects and geometry; it changes no saved experimental result. One additional final-critic review nominated a candidate from the same four development jobs. Both original two-loop coordinator records remain unchanged; no third coordinator loop or deadline reset occurred.</p>'
 body+='<h2>Accounting and limits</h2><p>Accounted model tokens: '+str(data['accounted_tokens'])+'. Unresolved calls: '+html.escape(str(data['unresolved_calls']))+'. Last provider weekly usage: '+str(data['weekly_allowance']['last_percent'])+'%. Original records and failures are retained. One initial preflight has unknown relay CPU with80seconds held; no zero actual usage is fabricated. Model pretraining exposure to the paper cannot be ruled out. Held-out seeds are new initializations, not new sequence items.</p>'
 (analysis/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>Known-result benchmark</title><style>body{font:17px/1.55 system-ui;max-width:1000px;margin:40px auto;padding:20px;color:#203047}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}h2{margin-top:32px}</style>'+body)
 # Scientific artifacts and sanitized summaries only. Never include auth, binaries,
 # credential renewals, private launch streams or CLI state.
 paths=[]
 for name in ['AUTHORIZATION.json','LAB_PROTOCOL.json','INFRASTRUCTURE_CORRECTION.json','PREFLIGHT_CORRECTED_SUMMARY.json','LAB_FINISHED.json','LAB_FINISHED_CORRECTED.json','EVIDENCE_REPAIR.json','LAB_BLOCKED.json','REFERENCE_ASSESSMENT.json','WITHHELD_EVALUATOR.json']:
  if (root/name).is_file():paths.append(root/name)
 for folder in ['analysis','replies','requests']:
  paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and not p.is_symlink() and p.name!='ARTIFACT_INDEX.json')
 for folder in ['reproduction','reproduction-corrected','mount-validation','target-only']:
  base=root/folder
  for p in base.rglob('*'):
   if p.is_symlink() or not p.is_file():continue
   rel=p.relative_to(base).parts
   if p.name in ['PROTOCOL.json','RESULT.json','PROCESS.json','LIFECYCLE.json','ARTIFACTS.json','HOLDOUT.json','HOLDOUT_CORRECTED.json','DEVELOPMENT_ASSESSMENT.json','CORRECTED_DEVELOPMENT_ASSESSMENT.json','EVIDENCE_BOARD.json'] or ('artifacts' in rel and p.suffix in ['.json','.pt','.log']) or ('program' in rel and p.suffix=='.py') or 'research_records' in rel or 'research_cycle' in rel:paths.append(p)
 for p in (root/'calls').glob('*/RECEIPT.json'):paths.append(p)
 paths=sorted(set(paths));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashed(p)) for p in paths}
 (analysis/'ARTIFACT_INDEX.json').write_text(json.dumps(manifest,indent=2)+'\n')
 zip_path=root.parent/'known-result-benchmark-v1-results.zip'
 with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
  for path in paths:z.write(path,str(path.relative_to(root)))
  z.write(analysis/'ARTIFACT_INDEX.json','analysis/ARTIFACT_INDEX.json')
 print(json.dumps(dict(status=data['status'],calls=len(data['calls']),tokens=data['accounted_tokens'],target_jobs=(data.get('target') or {}).get('unique_jobs'),archive=str(zip_path),archive_bytes=zip_path.stat().st_size)))

if __name__=='__main__':main()
