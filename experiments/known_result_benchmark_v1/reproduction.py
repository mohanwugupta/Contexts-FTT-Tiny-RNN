"""Bounded original-sweep factorial pilot with independently signed CPU receipts."""
import concurrent.futures,json,time,shutil,hashlib,subprocess
from pathlib import Path
from research_search.common import write,read,sha
from experiments.cloud_open_research_v1.transport import execute
from .worker import clean
IMAGE='sha256:d497f3e5689c500c07dd6c13dee73cd21ed4da604e09ecd99059843c09ab8cd6'
CELLS={'LL':(.02,.02),'LH':(.02,2.),'HL':(2.,.02),'HH':(2.,2.)}


def summarize(runs):
 return dict(scientific_status='pilot_only',full_paper_replication=False,attempts=len(runs),completed=sum(x['passed'] for x in runs),failed=sum(not x['passed'] for x in runs),runs=runs,notice='All seeds/cells/failures retained. Published absolute change is distinct from signed switch cost. Transitions are not independent seeds.')


def readable_tree(root):
 for p in [Path(root),*Path(root).rglob('*')]:
  if p.is_symlink():raise ValueError('Baseline symlink')
  p.chmod(0o755 if p.is_dir() else 0o644)


def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--reference',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
 root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=False)
 source=root/'source';source.mkdir();ref=Path(a.reference).resolve();code=Path(__file__).resolve().parents[2]
 shutil.copytree(ref/'srn',source/'srn',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copytree(code/'experiments/worker_isolation_preflight_v1',source/'experiments/worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 readable_tree(source)
 worker=Path(__file__).with_name('worker.py').read_text()
 definition=dict(numerical_image=IMAGE,dependencies='/workspace/lab-restart-assets/python-deps')
 protocol=dict(recorded_at=time.time(),deadline=a.deadline,reference_commit=subprocess.check_output(['git','-C',str(ref),'rev-parse','HEAD'],text=True).strip(),reference_hashes={str(x.relative_to(source)):sha(x) for x in source.rglob('*.py')},worker_sha256=hashlib.sha256(worker.encode()).hexdigest(),seeds=list(range(5)),cells=CELLS,sequence_passes=500,block_length=10,cpu_per_job=60,wall_per_job=90,workers=4,primary_comparisons=['HH versus LL','HH versus LH','HH versus HL'],primary_metrics=['published absolute boundary loss change','context trajectory separation'],failure_policy='all outcomes retained; no retries or threshold retuning',no_model_calls=True)
 write(root/'PROTOCOL.json',protocol,True)
 program={'source':worker}
 def work(cell,seed):
  if time.time()>=a.deadline:return dict(condition=cell,seed=seed,passed=False,error='not_admitted_deadline')
  jid='factorial-'+cell+'-seed-'+str(seed);w,c=CELLS[cell]
  job=dict(id=jid,mode='pilot',cpu_seconds=60,wall_seconds=90,request=dict(condition=cell,weight_scale=w,context_scale=c,seed=seed))
  try:
   receipt=execute(root,definition,program,job)
   result=dict(condition=cell,seed=seed,job_id=jid,passed=receipt['passed'],receipt=receipt,cleanup=read(root/'open_attempts'/jid/'LIFECYCLE.json')['resources_removed'])
   if receipt['passed']:result['report']=read(root/'open_attempts'/jid/'artifacts/report.json')
   else:result['stderr']=str((root/'open_attempts'/jid/'artifacts/STDERR.log').read_text())[-1500:]
  except Exception as e:result=dict(condition=cell,seed=seed,job_id=jid,passed=False,error=str(e))
  write(root/'runs'/(jid+'.json'),result,True);return result
 # One complete sequential run validates integration before the remaining batch.
 first=work('LL',0);results=[first]
 if first['passed']:
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   futures=[pool.submit(work,c,s) for s in range(5) for c in CELLS if (c,s)!=('LL',0)]
   results.extend(f.result() for f in futures)
 result=summarize(results);write(root/'RESULT.json',clean(result),True)
 print(json.dumps({k:result[k] for k in ['attempts','completed','failed','scientific_status']}))

if __name__=='__main__':main()
