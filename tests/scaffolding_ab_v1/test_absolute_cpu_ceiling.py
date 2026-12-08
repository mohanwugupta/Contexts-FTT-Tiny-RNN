import pytest
from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
from research_search.common import write,read

@pytest.mark.parametrize('ceiling,valid',[(400,True),(202,False),(2000,False)])
def test_absolute_ceiling_is_pinned_before_store_creation(tmp_path,ceiling,valid):
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 resources=dict(allowance=dict(spent=134,last_percent=82,reset=2000000000),actual_CPU_seconds=3,holds=[dict(id='historical',reserved=200,actual=None,status='reserved')])
 kwargs=dict(runtime_path=runtime,owner_instruction='Fresh catalogue test, preserve85/83 and inherited CPU ceiling',window_seconds=1800,weekly_ceiling=85,cpu_ceiling=ceiling)
 root=tmp_path/'run'
 if not valid:
  with pytest.raises(ValueError):prepare_arm(root,'catalogue',resources,1,tmp_path/'backup','unused',**kwargs)
  assert not root.exists()
  return
 d=prepare_arm(root,'catalogue',resources,1,tmp_path/'backup','unused',**kwargs)
 assert d['limits']['cpu_seconds']==ceiling
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 s=open_usage_store(root/'data',d)
 assert s.get('limits')['cpu_seconds']==ceiling
 assert s.totals()['cpu_seconds']==3 and s.totals()['reserved_cpu_seconds']==200
 s.close()
