import pytest
from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy
from experiments.cloud_open_research_v1.control import Spec


def test_90_policy_preserves_checkpoint_and_buffer():
 old=dict(last_percent=85,spent=137,reset=1796888287)
 d=ResourcePolicy.catalogue90(old,'Owner: run candidate for30minutes up to90percent').definition()
 assert d['owner_weekly_limit']==90 and d['stop_dispatch_percent']==88
 assert d['weekly_max_percentage_points']==142 and d['weekly_cumulative_dispatch_stop']==140
 assert d['arm_additional_percentage_points']==3
 assert ResourcePolicy.from_definition(d).definition()==d
 d['quota_provenance']['checkpoint']=dict(old,spent=0)
 with pytest.raises(ValueError):ResourcePolicy.from_definition(d)
 assert ResourcePolicy.catalogue85(old,'Prior authorization').definition()['stop_dispatch_percent']==83


def test_90_requires_owner_instruction_and_never_resets_allowance():
 with pytest.raises(ValueError):ResourcePolicy.catalogue90(dict(last_percent=85,spent=137,reset=1),'')
 d=ResourcePolicy.catalogue90(dict(last_percent=88,spent=140,reset=1),'Owner90').definition()
 assert d['arm_additional_percentage_points']==0
 assert d['weekly_cumulative_dispatch_stop']==140
