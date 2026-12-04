import math
import pytest
from experiments.srn_human_retrospective_v1.metrics import ce,boundaries,late_gains


def test_independent_ce_and_warmup_boundary_sign():
 labels=[3,0,2,1,3,0,1];p=[[.25]*4 for _ in labels]
 assert ce(p)==pytest.approx(math.log(4))
 rows=[{'block':1,'sequence':10,'loss':1.},{'block':2,'sequence':1,'loss':99.},{'block':2,'sequence':2,'loss':.5}]
 b=boundaries(rows)[0];assert b['signed']==-.5 and b['absolute']==.5


def test_transfer_and_deterioration_are_not_zeroed():
 r=late_gains([{'block':8,'active_context':'A','A_gain':.2,'B_gain':-.1},{'block':9,'active_context':'B','A_gain':.1,'B_gain':.2}])
 assert r['active_gain']==pytest.approx(.2) and r['inactive_gain']==pytest.approx(0.) and r['inactive_negative']==1
