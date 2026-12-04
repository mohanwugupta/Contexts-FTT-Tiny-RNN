import pytest
from experiments.srn_behavior_discovery_v2.protocol import SEQUENCE


def test_schedule_and_targets_match_across_contexts():
 from experiments.srn_human_matched_v1.protocol import protocol,cases
 p=protocol();assert p['blocks']==10 and p['sequences_per_block']==10 and p['break_seconds']==10
 assert p['conditions']['alternating_A']==['A','B']*5 and p['conditions']['alternating_B']==['B','A']*5
 assert p['primary_boundary']=={'new_sequence':2,'previous_sequence':10,'absolute':True}
 c=cases();assert len(c)==21
 assert [x['label'] for x in c[:7]]==[x['label'] for x in c[7:14]]==[x['label'] for x in c[14:]]


def test_boundary_signed_and_absolute_and_warmup_are_distinct():
 from experiments.srn_human_matched_v1.protocol import score_trace,protocol
 p=protocol();rows=[]
 for b in range(1,11):
  for s in range(1,11):
   probability=.2 if s==1 else .9 if b==2 and s==2 else .5
   probs=[]
   for y in SEQUENCE[1:]:
    v=[(1-probability)/3]*4;v[y]=probability;probs.append(v)
   rows.append(dict(block=b,sequence=s,context='A',probabilities=probs))
 trace={'protocol_id':p['id'],'trials':[dict(trial_id='t',seed=1,condition='A_only',sequences=rows)]}
 report=score_trace(trace,p);r=report['trials'][0]
 assert r['schedule_complete'] and r['boundaries'][0]['signed']<0
 assert r['boundaries'][0]['absolute']==pytest.approx(abs(r['boundaries'][0]['signed']))
 assert len(r['analyzed_sequences'])==90 and len(r['boundaries'])==9
 bad=dict(trace,trials=[dict(trace['trials'][0],sequences=rows[:-1])]);assert not score_trace(bad,p)['trials'][0]['schedule_complete']


def test_context_mismatch_is_recorded_without_throwing():
 from experiments.srn_human_matched_v1.protocol import score_trace,protocol
 r=score_trace({'protocol_id':protocol()['id'],'trials':[{'trial_id':'t','condition':'alternating_A','sequences':[{'block':2,'sequence':1,'context':'A','probabilities':[]}]}]},protocol())
 assert r['trials'][0]['errors'] and not r['trials'][0]['schedule_complete']
