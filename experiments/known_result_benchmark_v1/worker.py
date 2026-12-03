"""Runs only inside the existing restricted numerical child."""
import json,hashlib,random,dataclasses
from pathlib import Path
import numpy as np
import torch


def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.generic):x=x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x


def load_reference():
 # Avoid package __init__ importing unrelated plotting/pipeline code under seccomp.
 # The exact model, configuration, metrics and sweep files are unchanged.
 import sys,types,importlib
 package=types.ModuleType('srn');package.__path__=['/baseline/srn'];sys.modules['srn']=package
 return importlib.import_module('srn.sweeps')


def run(request,output_dir):
 sweeps=load_reference()
 from srn.config import ModelConfig,FIXED_SEQUENCE,VOCAB_SIZE
 from srn.model import sequence_to_gaussian
 cfg=ModelConfig(name=request['condition'],hidden_dim=6,init_scale=request['weight_scale'],context_init_scale=request['context_scale'],learning_rate=request.get('learning_rate',.005),context_alpha=1.,sigma=.7)
 seed=request['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 cues={'Context A':torch.tensor([1.,0.]),'Context B':torch.tensor([0.,1.])}
 capture={};boundaries=[];counter=[0];block_size=request.get('block_size',10)
 old_steps,old_block=sweeps._MAX_EPOCHS,sweeps._BLOCK_SIZE
 sweeps._MAX_EPOCHS=request.get('steps',500);sweeps._BLOCK_SIZE=block_size
 original_model=sweeps.ContextSequenceRNN;original_adam=torch.optim.Adam
 x=sequence_to_gaussian(FIXED_SEQUENCE[:-1],VOCAB_SIZE,cfg.sigma);y=torch.tensor(FIXED_SEQUENCE[1:])
 def losses(model):
  prior=model.training;model.eval()
  with torch.no_grad():v={k:float(torch.nn.functional.cross_entropy(model(x,c.unsqueeze(0))[0].squeeze(0),y)) for k,c in cues.items()}
  model.train(prior);return v
 def model_factory(*a,**k):
  m=original_model(*a,**k);capture['model']=m
  capture['initial_sha256']=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
  boundaries.append(dict(step=0,losses=losses(m)))
  return m
 def adam_factory(*a,**k):
  opt=original_adam(*a,**k);capture['optimizer']=opt;step=opt.step
  def instrumented(*args,**kwargs):
   value=step(*args,**kwargs);counter[0]+=1
   if counter[0]%block_size==0:boundaries.append(dict(step=counter[0],losses=losses(capture['model'])))
   return value
  opt.step=instrumented;return opt
 try:
  sweeps.ContextSequenceRNN=model_factory;torch.optim.Adam=adam_factory
  rows=sweeps._sweep_run_one(cfg,cues,FIXED_SEQUENCE,VOCAB_SIZE)
 finally:
  sweeps.ContextSequenceRNN=original_model;torch.optim.Adam=original_adam
  sweeps._MAX_EPOCHS,sweeps._BLOCK_SIZE=old_steps,old_block
 if boundaries[-1]['step']!=counter[0]:boundaries.append(dict(step=counter[0],losses=losses(capture['model'])))
 folder=Path(output_dir)
 torch.save(dict(model_state=capture['model'].state_dict(),optimizer_state=capture['optimizer'].state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),config=dataclasses.asdict(cfg),completed_updates=counter[0]),folder/'checkpoint.pt')
 (folder/'training_history.json').write_text(json.dumps(clean(rows),allow_nan=False))
 signed=[dict(destination_block=rows[i]['block_id'],direction=rows[i-1]['context']+'->'+rows[i]['context'],signed_boundary_change=rows[i]['loss']-rows[i-1]['loss'],absolute_boundary_change=abs(rows[i]['loss']-rows[i-1]['loss'])) for i in range(1,len(rows)) if rows[i]['block_id']!=rows[i-1]['block_id']]
 segments=[]
 for i in range(1,len(boundaries)):
  before,after=boundaries[i-1],boundaries[i];active=list(cues)[(before['step']//block_size)%2];inactive=next(k for k in cues if k!=active)
  segments.append(dict(start_step=before['step'],end_step=after['step'],active_context=active,active_loss_gain=before['losses'][active]-after['losses'][active],inactive_loss_gain=before['losses'][inactive]-after['losses'][inactive]))
 last=rows[-1];report=dict(initial_losses=boundaries[0]['losses'],segments=segments,measurement_scope='same supplied sequence; frozen per-context loss probes at training block boundaries',seed=seed,config=dataclasses.asdict(cfg),completed_updates=counter[0],initial_parameter_sha256=capture['initial_sha256'],final_losses=boundaries[-1]['losses'],context_losses_at_block_boundaries=boundaries,published_mean_absolute_boundary_change=last.get('tc_loss_mean_switch'),final_centroid_distance=last.get('centroid_ctx_distance'),final_trajectory_separation=last.get('trajectory_separation'),learning_failure=bool(last.get('final_loss',float('inf'))>1.2),signed_boundary_events=signed,scope='regular-schedule factorial pilot using original published sweep; not full human-matched reproduction or a frozen switched-versus-repeat assay')
 (folder/'report.json').write_text(json.dumps(clean(report),allow_nan=False))
 return dict(completed_optimizer_updates_this_run=counter[0],checkpoint='checkpoint.pt',report='report.json',training_history='training_history.json',initial_parameter_sha256=capture['initial_sha256'],scope=report['scope'])


def predict(request,checkpoint_dir):
 raise ValueError('Published-metric pilot uses saved training measurements, not the unrelated development evaluator')
