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


def test_saved_data_packet_preserves_both_directions_and_control_failures():
 from experiments.srn_behavior_discovery_v2.correction import measurements
 report={'segments':[{'active_context':'A','start_step':0,'end_step':20,'active_loss_gain':.2,'inactive_loss_gain':.15}], 'initial_losses':{'A':1.,'B':1.1},'final_losses':{'A':.8,'B':.95},'control_final_losses':{'context_blind':{'A':.5,'B':.5}}}
 diagnostics={'boundaries':[{'step':0,'losses':{'alternating':{'A':1.,'B':1.1}},'cumulative_context_exposures':{}}],'directional_assays':[{'available':False,'reason':'budget'}],'descriptive_context_contrasts':[{'incoming_context':'A','signed_incoming_minus_outgoing':-.2},{'incoming_context':'B','signed_incoming_minus_outgoing':.1}]}
 actual=measurements(report,diagnostics,{})
 assert actual['descriptive_context_contrasts']==diagnostics['descriptive_context_contrasts']
 assert actual['directional_assays'][0]['available'] is False
 assert actual['control_final_losses']==report['control_final_losses']
 assert actual['segments']==report['segments']
