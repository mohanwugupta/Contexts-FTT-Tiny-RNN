import json
from experiments.cloud_development_search_v1.working_memory import history_view,pi_view,backlog_view

def test_three_hundred_failure_rounds_do_not_expand_working_history():
    history=[dict(round=n,status='diagnostic_plan_unavailable',issues={'pi':{'reason':'x'*1000}}) for n in range(300)]
    view=history_view(history)
    assert len(json.dumps(view))<2000
    assert view['operational_status_counts']=={'diagnostic_plan_unavailable':300}
    assert len(view['latest_operational_warnings'])==2

def test_scientific_negative_numbers_and_missingness_remain():
    h=[dict(round=1,proposal={'id':'c','config':{}},result={'arms':{'candidate':{'means':{'B_to_A':-3.2},'counts':{}}}})]
    view=history_view(h)['scientific_comparisons']['c']['arms']['candidate']
    assert -3.2 in view['metrics'] and None in view['metrics']

def test_pi_and_backlog_narratives_are_bounded():
    assert len(json.dumps(pi_view({'decision':{'reason':'x'*100000},'history_summary':{'x':'y'*100000}})))<1000
    records=[dict(key=str(n),status='backlog',proposal={'id':str(n),'config':{'model':{'hidden_dim':32}},'hypothesis':'x'*10000}) for n in range(300)]
    assert len(backlog_view({'proposals':records})['proposals'])==1

def test_real_300_attempt_history_fits_all_deliberation_phases(tmp_path):
    import os,pytest,copy
    from pathlib import Path
    from experiments.cloud_development_search_v1 import deliberation as d,controller as c
    from experiments.cloud_development_search_v1.continuation import restore_saved_rounds
    from experiments.cloud_development_search_v1.diagnostics import build_evidence_packet
    source=os.environ.get('CLOUD48_RECOVERY_SOURCE')
    recovered=os.environ.get('CLOUD48_RECOVERED_REPLIES')
    if not source or not recovered:pytest.skip('Captured recovery inputs not supplied')
    source=Path(source);recovered=Path(recovered)
    history=restore_saved_rounds(source,300,max_rounds=300)['history']
    sizes={};seen=set();pitches={role:json.loads((recovered/('round-45-'+role+'.json')).read_text())['reply'] for role in d.PROPOSER_ROLES}
    def call(label,role,context):
        assert label.endswith('-memory-v6')
        packed=c.rich_context(context,max_chars=64000)
        assert not packed.get('context_abridged'),role
        sizes[role]=len(json.dumps(packed))
        if role=='delib_pi_diagnostics':return json.loads((source/'replies/round-45-delib_pi_diagnostics.json').read_text())
        if role in pitches:return copy.deepcopy(pitches[role])
        if role=='delib_comparison_critic':return {'comparison':'fixture','explanations':[],'feedback':'fixture'}
        if role=='delib_pool_revision':return {'proposals':[],'reason':'retain'}
        if role=='delib_pi_select':return {'action':'select','selected':next(iter(context['proposals'].values()))['id'],'reason':'fixture','diagnostic_requests':[]}
        if role=='delib_result_critic':return {'recommendation':'fixture'}
        if role=='delib_pi_decision':return {'decision':'retain','reason':'fixture'}
        raise AssertionError(role)
    callbacks=dict(call_role=call,classify_proposal=c.classify_proposal,diagnostic_packet=lambda:build_evidence_packet(source),
                   execute_requests=lambda x:[],evaluate_candidate=lambda x:{'classification':'fixture'},
                   register_predictions=lambda *x:{'fixture':True},assess_predictions=lambda *x:{'label':'unassessed'})
    out=d.run_round(tmp_path,{'proposal_pool_size':4,'memory_protocol':'bounded-v6','phase_epoch':'memory-v6'},None,None,None,45,history,seen,float('inf'),callbacks)
    assert len(sizes)==10 and max(sizes.values())<64000 and out['result']['classification']=='fixture'
