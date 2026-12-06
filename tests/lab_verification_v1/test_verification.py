import pytest

def test_rejects_label_dependent_predictor(tmp_path):
 from experiments.lab_tools_v1.verification_worker import predictor_checks
 def predict(r,p):return {'probabilities':[[.7,.1,.1,.1] if 'label' not in x else [.1,.7,.1,.1] for x in r['inputs']]}
 r=predictor_checks(predict,[{'prefix':[0], 'context':'A'}],str(tmp_path))
 assert not r['checks']['labels_ignored']


def test_repeat_batch_request_and_checkpoint_mutations_detected(tmp_path):
 from experiments.lab_tools_v1.verification_worker import predictor_checks
 inputs=[{'prefix':[0]},{'prefix':[1]}]
 def stable(r,p):return {'probabilities':[[.7,.1,.1,.1] for _ in r['inputs']]}
 assert all(predictor_checks(stable,inputs,str(tmp_path))['checks'].values())
 count=[0]
 def stateful(r,p):
  count[0]+=1
  return {'probabilities':[[.7,.1,.1,.1] if count[0]%2 else [.1,.7,.1,.1] for _ in r['inputs']]}
 assert not predictor_checks(stateful,inputs,str(tmp_path))['checks']['repeatable']
 def batch(r,p):return {'probabilities':[[.7,.1,.1,.1] if len(r['inputs'])>1 else [.1,.7,.1,.1] for _ in r['inputs']]}
 assert not predictor_checks(batch,inputs,str(tmp_path))['checks']['singleton_batch_invariant']
 def mutating(r,p):
  from pathlib import Path
  Path(p,'state').write_text('changed');r['inputs'][0]['prefix'].append(3)
  return stable(r,p)
 checks=predictor_checks(mutating,inputs,str(tmp_path))['checks']
 assert not checks['checkpoint_files_unchanged'] and not checks['request_unchanged']


def test_changed_checkpoint_rejected_before_loading_source(tmp_path):
 from experiments.lab_tools_v1.verification_worker import run
 with pytest.raises(ValueError,match='artifact identity'):
  run(dict(parent_checkpoint=str(tmp_path),expected_artifacts={'missing':'abc'},candidate_source='raise Exception("must not load")'),str(tmp_path))


def test_srn_adapter_detects_noncausality_and_state_mutation(tmp_path):
 import types,torch
 from experiments.lab_tools_v1.verification_worker import srn_checks
 class Model(torch.nn.Module):
  def __init__(self,cfg):super().__init__();self.w=torch.nn.Parameter(torch.ones(1))
  def forward(self,prefix,context):
   self.w.add_(1)
   return torch.ones(len(prefix),4)*len(prefix)
 candidate=types.SimpleNamespace(PROGRAM_ID='srn_context_gradient_v1',SRN=Model,load_checkpoint=lambda p:dict(config={},model_state={'w':torch.ones(1)}))
 r=srn_checks(candidate,str(tmp_path),[dict(prefix=[0],context='A')],[[.25]*4])
 assert not r['checks']['state_unchanged'] and not r['checks']['future_token_causality']
 candidate.PROGRAM_ID='other'
 assert srn_checks(candidate,str(tmp_path),[],[])['status']=='unsupported'


def test_invalid_probabilities_not_a_pass(tmp_path):
 from experiments.lab_tools_v1.verification_worker import predictor_checks
 r=predictor_checks(lambda r,p:{'probabilities':[[float('nan')]*4]},[dict(prefix=[0])],str(tmp_path))
 assert not r['checks']['valid_probabilities']


def test_missing_or_forged_saved_audit_never_passes(tmp_path):
 import json
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1 import engine
 from experiments.lab_tools_v1.verification import saved_checks
 from research_search.common import write,sha
 store=Store(tmp_path/'data',LIMITS);engine.install(store);store.control('running')
 candidate=dict(id='p',hypothesis='test',alternative='other',source='def run(r,o):pass\ndef predict(r,p):pass\n')
 engine.register(store,candidate)
 store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',('parent','p','pilot',None,'completed','cpu-parent','{}','{}'));store.db.commit()
 assert saved_checks(tmp_path,'parent')['status']=='not_run'
 candidate['id']='independent_prediction_audit_v1';engine.register(store,candidate)
 store.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',('forged',candidate['id'],'pilot','parent','completed','cpu-forged',json.dumps({'request':{}}),'{}'));store.db.commit();store.close()
 folder=tmp_path/'open_attempts/parent/artifacts';folder.mkdir(parents=True);write(folder.parent/'ARTIFACTS.json',{})
 write(tmp_path/'EVALUATION.json',[]);write(tmp_path/'definition.json',{'evaluation_sha256':sha(tmp_path/'EVALUATION.json')})
 value=saved_checks(tmp_path,'parent')
 assert value['passed'] is None and value['workers'][0]['status']=='unrecognized_provenance'
