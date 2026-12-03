import pytest
from experiments.srn_behavior_discovery_v2.protocol import PATTERNS,INTERFACE,cases,safe_prompt

def test_observations_are_not_a_fixed_model_recipe():
 assert safe_prompt(PATTERNS+'\n'+INTERFACE)
 for text in ['six-unit','Gaussian-smoothed','Adam learning_rate','weight_scale','context_scale','sigma0.7']:
  assert text not in PATTERNS+INTERFACE

def test_same_targets_and_isomorphic_sequence_under_both_contexts():
 rows=cases();a=[x for x in rows if x['input']['context']=='A'];b=[x for x in rows if x['input']['context']=='B']
 assert len(a)==len(b)==7
 assert [(x['input']['prefix'],x['label']) for x in a]==[(x['input']['prefix'],x['label']) for x in b]
 assert {k for x in rows for k in x['input']}=={'prefix','position','context'}

def test_old_source_and_winning_recipe_fail_boundary_checks():
 for text in ['RICH_CONFIG','srn.sweeps','High_monotonic_seed']:
  with pytest.raises(ValueError):safe_prompt(PATTERNS+text)
