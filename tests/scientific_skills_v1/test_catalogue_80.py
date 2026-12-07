import copy
import pytest
from experiments.cloud_development_search_v1.resource_policy import ResourcePolicy


def test_explicit_80_policy_preserves_spend_and_reset():
 previous=dict(last_percent=74,spent=126,reset=1796888287)
 d=ResourcePolicy.catalogue(previous,'Owner says we can go up to eighty percent').definition()
 assert d['owner_weekly_limit']==80 and d['stop_dispatch_percent']==78
 assert d['weekly_max_percentage_points']==132 and d['weekly_cumulative_dispatch_stop']==130
 assert d['quota_provenance']['checkpoint']==previous
 assert ResourcePolicy.from_definition(d).definition()==d
 bad=copy.deepcopy(d);bad['stop_dispatch_percent']=80
 with pytest.raises(ValueError):ResourcePolicy.from_definition(bad)
 with pytest.raises(ValueError):ResourcePolicy.catalogue(previous,'')
 assert ResourcePolicy.pair(dict(last_percent=70,spent=122,reset=1796888287),3,'old authorization').ceiling==75


def test_one_hour_catalogue_preparation_pins_80_policy(tmp_path):
 from research_search.common import write
 from experiments.srn_scaffolding_ab_v1.launch import prepare_arm
 from experiments.cloud_open_research_v1.manifest import validate
 runtime=tmp_path/'runtime.json';write(runtime,dict(image='sha256:'+'a'*64))
 resources=dict(allowance=dict(last_percent=74,spent=126,reset=1796888287),actual_CPU_seconds=10,holds=[dict(id='inherited_unknown_preflight_CPU',reserved=320,actual=None)])
 d=prepare_arm(tmp_path/'run','catalogue',resources,4,tmp_path/'backup','archive',runtime_path=runtime,owner_instruction='Owner says eighty percent; one hour',window_seconds=3600,weekly_ceiling=80)
 assert d['limits']['wall_seconds']==3600 and d['owner_weekly_limit']==80 and d['stop_dispatch_percent']==78
 assert validate(tmp_path/'run',d)['resource_policy']['owner_weekly_limit']==80
 assert d['scientific_skills']['version']=='scientific-skills-v1'
