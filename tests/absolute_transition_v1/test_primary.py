import pytest
from experiments.cloud_open_research_v1.research_cycle import _training_boundaries

def test_absolute_before_mean_prevents_cancellation():
 x=_training_boundaries({'signed_boundary_events':[{'direction':'A','signed_boundary_change':.2},{'direction':'A','signed_boundary_change':-.2}]})['A']
 assert x['mean_absolute_change']==pytest.approx(.2)
 assert x['mean_signed_change']==0
 assert x['primary_metric']=='mean_absolute_change'

def test_guidance_does_not_require_positive_signed_cost():
 from experiments.srn_human_matched_v1.protocol import CONTRACT
 assert 'Signed change is diagnostic only' in CONTRACT
 assert 'not abs(mean' in CONTRACT

def test_human_scorer_keeps_both_directions_in_absolute_metric():
 import math
 from experiments.srn_human_matched_v1.protocol import protocol,score_trace,SEQUENCE
 def row(block,sequence,loss,context):
  probabilities=[]
  for label in SEQUENCE[1:]:
   p=math.exp(-loss);r=[(1-p)/3]*4;r[label]=p;probabilities.append(r)
  return dict(block=block,sequence=sequence,context=context,probabilities=probabilities)
 trace=dict(protocol_id=protocol()['id'],trials=[dict(trial_id='x',seed=0,condition='alternating_A',sequences=[row(1,10,1,'A'),row(2,2,1.2,'B'),row(2,10,1.2,'B'),row(3,2,1,'A')],block_probes=[])])
 boundaries=score_trace(trace,protocol())['trials'][0]['boundaries']
 assert [x['signed'] for x in boundaries]==pytest.approx([.2,-.2])
 assert [x['absolute'] for x in boundaries]==pytest.approx([.2,.2])

def test_diagnostics_expose_absolute_and_signed_means_separately():
 from experiments.cloud_open_research_v1.decision_support import diagnostic_query
 from experiments.cloud_open_research_v1.evidence_tables import TABLES
 tables={k:[] for k in TABLES};tables['switches']=[dict(trial_id='t',seed=0,kind='boundary',step=1,signed_effect=x,absolute_effect=abs(x)) for x in [.2,-.2]]
 data=dict(job_id='j',identity='fixture',tables=tables,sources={},warnings=[],coverage={},provenance='fixture')
 r=diagnostic_query(data,dict(section='switching',columns=['absolute_mean','signed_mean']))
 assert r['rows'][0]['absolute_mean']==pytest.approx(.2)
 assert r['rows'][0]['signed_mean']==0
