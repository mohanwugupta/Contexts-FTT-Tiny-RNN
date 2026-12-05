"""Analytical transport fixture, not a neural model or scientific experiment."""
import json,math
from pathlib import Path

def generate(protocol,delta=0):
 targets=protocol['sequence'][1:];trials=[]
 def probabilities(loss):
  true=math.exp(-loss)
  return [[true if k==target else (1-true)/3 for k in range(4)] for target in targets]
 for condition,schedule in protocol['conditions'].items():
  sequences=[dict(block=b,sequence=s,context=schedule[b-1],probabilities=probabilities(1.5-.001*(10*b+s)+delta)) for b in range(1,11) for s in range(1,11)]
  probes=[]
  for b in range(1,11):
   for when in ['before','after']:probes.append(dict(block=b,when=when,A=probabilities(1.5-(.1 if when=='after' else 0)),B=probabilities(1.5-(.03 if when=='after' else 0))))
  trials.append(dict(trial_id=condition,seed=1,config_id='analytical_fixture',condition=condition,initial_parameter_sha256='synthetic-identity-not-a-checkpoint',reset_policy='synthetic-independent-rows',sequences=sequences,block_probes=probes))
 return dict(protocol_id=protocol['id'],trials=trials,fixture=True,optimizer_updates=0)

def run(request,output_dir):
 trace=generate(request['provided_human_protocol'],request.get('delta',0));Path(output_dir,'human_sequence_trace.json').write_text(json.dumps(trace));print('Analytical fixture; no model or optimizer created')
 return dict(fixture=True,optimizer_updates=0,neural_training=False)

def predict(request,checkpoint_dir):return {'probabilities':[[.25]*4 for _ in request.get('inputs',[])]}
