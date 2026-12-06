"""Trusted audit driver. Candidate source/checkpoints are loaded ONLY inside containment.

The importable helpers test predictors in unit fixtures; the host never calls run/predict.
"""
import copy,hashlib,json,math
from pathlib import Path

TOLERANCE=1e-7  # Numerical equality tolerance, not a scientific success criterion.

def snapshot(folder):
 result={}
 for p in sorted(Path(folder).rglob('*')):
  if p.is_symlink():raise ValueError('Checkpoint symlink')
  if p.is_file():result[str(p.relative_to(folder))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return result

def valid(rows,n):
 return isinstance(rows,list) and len(rows)==n and all(isinstance(r,list) and len(r)==4 and all(type(x) in [int,float] and math.isfinite(x) and 0<=x<=1 for x in r) and abs(sum(r)-1)<=1e-5 for r in rows)

def same(a,b):
 return valid(a,len(b)) and valid(b,len(a)) and all(abs(x-y)<=TOLERANCE for r,s in zip(a,b) for x,y in zip(r,s))

def predictor_checks(predict,inputs,checkpoint):
 """Repeated calls, request mutation, order, singleton batching and unused labels."""
 before=snapshot(checkpoint);mutations=[]
 def call(items):
  request={'inputs':copy.deepcopy(items)};original=copy.deepcopy(request)
  value=predict(request,checkpoint)
  mutations.append(request!=original)
  return value.get('probabilities',[]) if isinstance(value,dict) else []
 baseline=call(inputs);repeat=call(inputs)
 reverse=list(reversed(call(list(reversed(inputs)))))
 singleton=[]
 for item in inputs:singleton+=call([item])
 labeled=[]
 for item in inputs:
  x=copy.deepcopy(item);x.update(label=3,target=2)
  if isinstance(x.get('input'),dict):x['input'].update(label=3,target=2)
  labeled.append(x)
 label_rows=call(labeled)
 return dict(checks=dict(valid_probabilities=valid(baseline,len(inputs)),repeatable=same(baseline,repeat),batch_order_invariant=same(baseline,reverse),singleton_batch_invariant=same(baseline,singleton),labels_ignored=same(baseline,label_rows),request_unchanged=not any(mutations),checkpoint_files_unchanged=before==snapshot(checkpoint)),probabilities=baseline,checkpoint_before=before,checkpoint_after=snapshot(checkpoint),numerical_tolerance=TOLERANCE)

def srn_checks(candidate,checkpoint,inputs,predictions):
 """Explicit SRN adapter: checkpoint state, no-update forward and future causality.

Only supports the saved srn_context_gradient_v1 interface. Other architectures
remain unsupported, never implicitly passed.
 """
 import torch
 if getattr(candidate,'PROGRAM_ID',None)!='srn_context_gradient_v1':
  return dict(status='unsupported',reason='No independent architecture adapter registered',checks={})
 saved=candidate.load_checkpoint(str(Path(checkpoint)/'checkpoint.pt'))
 model=candidate.SRN(saved['config']);model.load_state_dict(saved['model_state']);model.eval()
 before={k:v.detach().clone() for k,v in model.state_dict().items()}
 direct=[];causal=True;repeat=True
 with torch.no_grad():
  for item in inputs:
   x=item.get('input',item);prefix=x['prefix'];context=x.get('context','NoContext')
   a=model(prefix,context);b=model(prefix,context)
   # Change only future symbols, keeping the complete tested prefix unchanged.
   c=model(prefix+[0,1],context);d=model(prefix+[2,3],context)
   causal &= bool(torch.allclose(a,c[:len(prefix)],rtol=0,atol=TOLERANCE) and torch.allclose(a,d[:len(prefix)],rtol=0,atol=TOLERANCE))
   repeat &= bool(torch.allclose(a,b,rtol=0,atol=TOLERANCE))
   direct.append(torch.softmax(a[-1],dim=-1).cpu().tolist())
 after=model.state_dict();unchanged=set(before)==set(after) and all(torch.equal(v,after[k]) for k,v in before.items())
 return dict(status='checked',adapter='srn_context_gradient_v1',checks=dict(state_unchanged=unchanged,forward_repeatable=repeat,future_token_causality=causal,predict_matches_checkpoint_forward=same(direct,predictions)),checkpoint_metadata={k:saved.get(k) for k in ['program_id','seed','trial_id','condition','cursor','protocol_id','initial_parameter_sha256','reset_policy']})

def run(request,output_dir):
 import types
 checkpoint=request['parent_checkpoint'];expected=request['expected_artifacts']
 identity=snapshot(checkpoint)==expected
 if not identity:raise ValueError('Checkpoint artifact identity mismatch before candidate load')
 source=globals().get('CANDIDATE_SOURCE',request.get('candidate_source'))
 if hashlib.sha256(source.encode()).hexdigest()!=request['candidate_source_sha256']:raise ValueError('Candidate source identity mismatch')
 candidate=types.ModuleType('audited_candidate');exec(compile(source,'<audited-candidate>','exec'),candidate.__dict__)
 result=predictor_checks(candidate.predict,request['inputs'],checkpoint)
 result['architecture']=srn_checks(candidate,checkpoint,request['inputs'],result['probabilities'])
 result['checks']['expected_artifact_identity']=identity
 result['checks']['checkpoint_files_unchanged']=snapshot(checkpoint)==expected
 result.update(schema='lab-prediction-audit-v1',source_sha256=request['candidate_source_sha256'],scope='Finite diagnostic probes in contained worker; not a proof of arbitrary code purity or scientific success')
 Path(output_dir,'PREDICTION_AUDIT.json').write_text(json.dumps(result,allow_nan=False))
 return {'audit':'PREDICTION_AUDIT.json','all_generic_checks_passed':all(result['checks'].values())}

def predict(request,checkpoint_dir):
 raise ValueError('Audit driver is not a scientific predictor')
