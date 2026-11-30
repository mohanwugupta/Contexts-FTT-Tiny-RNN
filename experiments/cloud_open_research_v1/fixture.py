"""Real restricted-container fixture, no research campaign or model request."""
import argparse,json,time,concurrent.futures
from pathlib import Path
from research_search.common import read,write
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_training_speed_v1.benchmark import protect
from . import engine
SOURCE='''import json,os
from pathlib import Path
import torch

def run(request,output_dir):
 torch.manual_seed(request.get('seed',17))
 model=torch.nn.Linear(7,4)
 parent=Path(request['parent_checkpoint'])/'model.pt'
 if parent.exists():model.load_state_dict(torch.load(parent,weights_only=True))
 optimizer=torch.optim.SGD(model.parameters(),lr=.05)
 for step in range(request.get('steps',4)):
  x=torch.tensor([[1.,0,0,0,1,0,0],[0.,1,0,0,0,1,0]])
  loss=torch.nn.functional.cross_entropy(model(x),torch.tensor([1,2]));optimizer.zero_grad();loss.backward();optimizer.step()
 torch.save(model.state_dict(),Path(output_dir)/'model.pt')
 return {'declared_steps':request.get('steps',4),'self_reported_accuracy':999,'checkpoint':'model.pt'}

def predict(request,checkpoint_dir):
 model=torch.nn.Linear(7,4);model.load_state_dict(torch.load(Path(checkpoint_dir)/'model.pt',weights_only=True))
 rows=[]
 for item in request['inputs']:
  x=[0.]*4;x[item['prefix'][-1]]=1.;x+=item['cue'];rows.append(x)
 return {'probabilities':model(torch.tensor(rows)).softmax(-1).detach().tolist()}
'''
ATTACK='''import os,socket,subprocess
from pathlib import Path

def run(request,output_dir):
 denied=[]
 def check(name,fn):
  try:fn()
  except (OSError,PermissionError):denied.append(name)
  else:raise RuntimeError('Containment failure: '+name)
 check('parent_environ',lambda:Path('/proc/1/environ').read_bytes())
 check('network',lambda:socket.socket())
 check('fork',lambda:os.fork())
 check('signal_parent',lambda:os.kill(1,9))
 check('exec',lambda:subprocess.run(['/bin/true']))
 check('readonly_input',lambda:Path('/request/REQUEST.json').write_text('bad'))
 return {'denied':denied,'claimed_cpu_seconds':0}
def predict(request,checkpoint_dir):return {'probabilities':[]}
'''

def run(out):
 root=protect(out);root.mkdir(mode=0o700);c.stage_source(root)
 previous=Path('/workspace/work/cloud48-training-speed-benchmark-v4')
 image=next(x for x in read(previous/'baseline-serial/PROCESS-170010.json')['command'] if x.startswith('sha256:'))
 definition=dict(numerical_image=image,dependencies='/workspace/work/cloud48-python-deps')
 limits=dict(tokens=100000,cpu_seconds=300,optimizer_steps=3000000,wall_seconds=900,proposals=48,active_branches=1)
 s=Store(root/'data',limits);engine.install(s);s.control('running');deadline=time.time()+600;results={}
 try:
  engine.register(s,dict(id='free-training',hypothesis='custom linear pretraining',alternative='untrained',source=SOURCE))
  def plan(action,program,parent=None,request=None,cpu=15,wall=40):return dict(action=action,program=program,parent=parent,cpu_seconds=cpu,wall_seconds=wall,request=request or {},reason='fixture',outcomes='validation only')
  first=engine.run_job(root,definition,s,plan('pilot','free-training',request={'steps':4}),deadline);assert first['passed'];results['pilot']=first
  reused=engine.run_job(root,definition,s,plan('pilot','free-training',request={'steps':4}),deadline);assert reused['reused'];results['reuse']=reused
  extended=engine.run_job(root,definition,s,plan('extend','free-training',first['job_id'],{'steps':3}),deadline);assert extended['passed'];results['extend']=extended
  cases=[]
  for context,cue in [('A',[1,0,0]),('B',[0,1,0]),('C',[0,0,1]),('NoContext',[0,0,0])]:cases.append(dict(input=dict(prefix=[0],position=0,context=context,cue=cue),label=1))
  write(root/'EVALUATION.json',cases);definition['evaluation_sha256']=c.sha(root/'EVALUATION.json')
  scored=engine.evaluate(root,definition,s,extended,deadline);assert 0<=scored['scores']['accuracy']<=1;results['independent_evaluation']=scored
  engine.register(s,dict(id='containment',hypothesis='checks',alternative='escape',source=ATTACK))
  tested=engine.run_job(root,definition,s,plan('pilot','containment'),deadline);assert tested['passed'];assert len(tested['untrusted_claims']['denied'])==6;assert tested['CPU_seconds']>0;results['containment']=tested
  crash='import os\ndef run(request,output_dir):os._exit(3)\ndef predict(request,checkpoint_dir):return {}\n'
  engine.register(s,dict(id='exit',hypothesis='exit accounting',alternative='missing receipt',source=crash))
  exited=engine.run_job(root,definition,s,plan('pilot','exit'),deadline);assert not exited['passed'] and exited['CPU_seconds']>0;results['exit_accounting']=exited
  def parallel(seed):
   local=Store(root/'data',limits)
   try:return engine.run_job(root,definition,local,plan('pilot','free-training',request={'steps':2,'seed':seed}),deadline)
   finally:local.close()
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   pending=[pool.submit(parallel,seed) for seed in [20,21,22,23]];peak=0
   while not all(f.done() for f in pending):
    peak=max(peak,s.db.execute("SELECT count(*) FROM open_jobs WHERE status='running'").fetchone()[0]);time.sleep(.02)
   values=[f.result() for f in pending]
  assert all(v['passed'] for v in values) and peak==4
  results['parallel_pilots']=dict(peak_active_jobs=peak,results=values)
  full=engine.run_job(root,definition,s,plan('full','free-training',request={'steps':12,'seed':19}),deadline)
  assert full['passed'];results['larger_run']=full
  unsafe='from pathlib import Path\ndef run(request,output_dir):\n (Path(output_dir)/"escape").symlink_to("/outside")\n return {}\ndef predict(request,checkpoint_dir):return {}\n'
  engine.register(s,dict(id='unsafe-artifact',hypothesis='escape rejected',alternative='escape',source=unsafe))
  try:engine.run_job(root,definition,s,plan('pilot','unsafe-artifact'),deadline)
  except ValueError:pass
  else:raise AssertionError('Unsafe artifact accepted')
  assert s.db.execute("SELECT status FROM open_jobs WHERE program='unsafe-artifact'").fetchone()[0]=='failed'
  results['unsafe_artifact_rejected']=True
  sleeping='import time\ndef run(request,output_dir):time.sleep(20)\ndef predict(request,checkpoint_dir):return {}\n'
  engine.register(s,dict(id='wall-bound',hypothesis='wall bound',alternative='no bound',source=sleeping))
  timed=engine.run_job(root,definition,s,plan('pilot','wall-bound',cpu=3,wall=3),deadline)
  assert not timed['passed'] and read(root/'open_attempts'/timed['job_id']/'PROCESS.json')['timed_out']
  results['wall_bound']=timed
  assert s.totals()['reserved_cpu_seconds']==0
  result=dict(passed=True,model_calls=0,campaign_started=False,results=results,CPU_totals=s.totals(),optimizer_updates='unverified; inspect program claims separately',source_runtime='existing pinned image/no builds')
  write(root/'RESULT.json',result);return result
 finally:s.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args();r=run(args.out);print(json.dumps(dict(passed=r['passed'],model_calls=0)))
