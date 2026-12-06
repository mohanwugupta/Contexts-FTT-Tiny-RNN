import math
import pytest
from experiments.lab_tools_v1.saved_analysis import summarize_cloned
from experiments.srn_human_matched_v1.protocol import SEQUENCE


def probabilities(p):return [[p if k==target else (1-p)/3 for k in range(4)] for target in SEQUENCE[1:]]


def test_cloned_branches_recompute_negative_gain_and_keep_exact_paths():
    before={c:{'probabilities':probabilities(.5),'loss':math.log(2)} for c in ['A','B','NoContext']}
    after={c:{'probabilities':probabilities(.25 if c=='A' else .5),'loss':math.log(4) if c=='A' else math.log(2)} for c in ['A','B','NoContext']}
    data={'records':[{'trial_id':'t','block':5,'when':'after','before_probes':before,'branches':[{'update_context':'A','requested_updates':1,'before_probes':before,'after_probes':after,'signed_loss_gains':{'A':-math.log(2),'B':0,'NoContext':0},'parameter_update_l2':.1}]}]}
    r=summarize_cloned(data)
    assert r['rows'][0]['path']==['records',0,'branches',0]
    assert r['rows'][0]['active_minus_other_gain']==pytest.approx(-math.log(2))
    assert r['rows'][0]['ce_recomputed']
    assert r['rows'][0]['max_reported_CE_discrepancy']==pytest.approx(0,abs=1e-14)


def test_disabled_assay_is_not_negative_scientific_evidence():
    r=summarize_cloned({'status':'disabled','records':[],'unavailable_reason':'not requested'})
    assert r['coverage']['branch_rows']==0
    assert r['availability']['status']=='disabled'


def test_missing_arrays_remain_unverified():
    r=summarize_cloned({'records':[{'trial_id':'t','branches':[{'update_context':'A','requested_updates':1,'signed_loss_gains':{'A':1,'B':0}}]}]})
    assert not r['rows'][0]['ce_recomputed']
    assert r['rows'][0]['probability_errors']


def test_discovery_finds_separate_artifact_and_marks_unknown_format(monkeypatch):
    from experiments.lab_tools_v1 import saved_analysis as s
    monkeypatch.setattr(s.api,'source_identity',lambda *a:(None,{'cloned_update_assay.json':'a','other_assay.json':'b'}))
    monkeypatch.setattr(s,'load',lambda root,jid,name:({'records':[],'status':'disabled'} if name.startswith('cloned') else {'unknown':True},{'artifact':name}))
    r=s.assay_summary(None,'saved')
    assert r['availability'][0]['artifact']=='cloned_update_assay.json'
    assert r['coverage']['assay_objects']==1 and not r['coverage']['complete']
    assert r['coverage_gaps'][0]['artifact']=='other_assay.json'
