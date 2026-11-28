import copy
import pytest
from experiments.cloud_development_search_v1 import controller as c

def test_tanh_proposal_is_ineligible_and_linear_grammar_is_pinned():
    config=copy.deepcopy(c.DEFAULT);config['model']['activation']='tanh'
    p=dict(id='tanh-proposal',hypothesis='test',prediction='test',alternative='test',config=config)
    assert c.classify_proposal(p)['status']=='invalid'
    assert c.registered_operators()['model.activation']==['linear']

def test_numeric_guard_rejects_tanh_and_accepts_linear():
    c.require_linear(c.DEFAULT)
    config=copy.deepcopy(c.DEFAULT);config['model']['activation']='tanh'
    with pytest.raises(ValueError,match='linear'):c.require_linear(config)

@pytest.mark.parametrize('hidden_dim',[8,32])
def test_registered_linear_model_executes_identity_recurrence(hidden_dim):
    import torch
    import torch.nn.functional as F
    from research_search.runners.candidate import build_model
    config=copy.deepcopy(c.DEFAULT);config['model']['hidden_dim']=hidden_dim
    model=build_model(config,21000).double()
    tokens=torch.eye(4,dtype=torch.float64)[[0,1,2]].unsqueeze(0)
    context=torch.tensor([[1.,0.,0.]],dtype=torch.float64)
    with torch.no_grad():
        logits,hidden,_=model(tokens,context)
        packed=torch.cat([tokens,context[:,None,:].expand(1,3,3)],dim=-1)
        h=torch.zeros(1,hidden_dim,dtype=torch.float64);states=[]
        for t in range(3):
            h=F.linear(packed[:,t],model.recurrent.weight_ih_l0,model.recurrent.bias_ih_l0)+F.linear(h,model.recurrent.weight_hh_l0,model.recurrent.bias_hh_l0)
            states.append(h)
        expected=torch.stack(states,dim=1)
        torch.testing.assert_close(hidden,expected,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(logits,model.sequence_head(expected),rtol=1e-12,atol=1e-12)
