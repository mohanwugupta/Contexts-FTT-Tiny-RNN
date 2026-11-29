import json
from pathlib import Path
import pytest
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.continuation import restore_saved_rounds

def test_headroom_preserves_large_pool_and_negative_evidence():
    value={'pool':[{'config':{'id':str(i)},'evidence':list(range(-900,900))} for i in range(4)]}
    assert c.rich_context(value,max_chars=64000)==value
    assert c.execution_limits({'max_rounds':300,'prompt_context_chars':64000,'per_call_reservation':32000})==(300,64000,32000)

@pytest.mark.parametrize('value',[0,False,301,1.5])
def test_limits_reject_unapproved_rounds(value):
    with pytest.raises(ValueError): c.execution_limits({'max_rounds':value})

def test_resume_beyond_old_cap(tmp_path):
    for n in range(1,25):
        d=tmp_path/'rounds'/f'{n:02}';d.mkdir(parents=True)
        (d/'CONTINUATION.json').write_text(json.dumps({'history_entry':{'round':n,'status':'selection_unavailable'},'seen_configs':[]}))
    assert len(restore_saved_rounds(tmp_path,25,max_rounds=300)['history'])==24

def test_captured_round_nine_fits_new_allowance(tmp_path):
    import os,shutil
    from experiments.cloud_development_search_v1 import deliberation as d
    from research_search.common import read
    source=os.environ.get('CLOUD48_CAPTUREDROOT')
    if not source:pytest.skip('Saved campaign not supplied')
    source=Path(source);folder=tmp_path/'rounds/09';folder.mkdir(parents=True)
    for name in ['DELIBERATION_INPUT.json','INITIAL_DIAGNOSTICS.json']:
        shutil.copyfile(source/'rounds/09'/name,folder/name)
    pitches={role:read(source/'rounds/09'/(role+'.json')) for role in d.PROPOSER_ROLES}
    sizes={};evaluations=[]
    def call(label,role,context):
        packed=c.rich_context(context,max_chars=64000)
        assert not packed.get('context_abridged'),role
        sizes[role]=len(json.dumps(packed))
        if role in pitches:return pitches[role]
        if role=='delib_pi_diagnostics':return read(source/'rounds/09/delib_pi_diagnostics.json')
        if role=='delib_comparison_critic':return dict(comparison='captured pool',explanations=[],feedback='retain')
        if role=='delib_pool_revision':return dict(proposals=[],reason='retain original eligible pool')
        if role=='delib_pi_select':return dict(action='select',selected=next(iter(context['proposals'].values()))['id'],reason='fixture',diagnostic_requests=[])
        if role=='delib_result_critic':return dict(recommendation='unassessed')
        if role=='delib_pi_decision':return dict(decision='revise',reason='fixture')
        raise AssertionError(role)
    callbacks=dict(call_role=call,classify_proposal=c.classify_proposal,
                   evaluate_candidate=lambda x:evaluations.append(x) or {'classification':'fixture'},
                   register_predictions=lambda *x:{'status':'fixture'},assess_predictions=lambda *x:{'status':'unassessed'})
    out=d.run_round(tmp_path,{'proposal_pool_size':4},None,None,None,9,[],set(),float('inf'),callbacks)
    assert len(evaluations)==1 and not out['stop']
    assert len(sizes)==10 and max(sizes.values())<=64000

def test_authorized_extension_requires_completed_cap_and_preserved_clock(tmp_path):
    import hashlib,time
    from research_search.common import write
    old=tmp_path/'old';root=tmp_path/'new';old.mkdir();root.mkdir()
    started=time.time()-100;deadline=started+c.LIMITS['wall_seconds']
    prior=dict(round=24,status='completed',started=started,deadline=deadline)
    write(old/'state.json',prior);write(old/'definition.json',{})
    write(root/'state.json',prior);write(root/'definition.json',{'max_rounds':300})
    marker=dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(old),
                predecessor_hashes={'state.json':hashlib.sha256((old/'state.json').read_bytes()).hexdigest()},
                inherited_started=started,inherited_deadline=deadline,resume_round=25,resume_after_completed_round=True)
    write(root/'MIGRATION.json',marker)
    assert c.validate_recovery(root)['resume_round']==25
    marker['resume_after_completed_round']=False;write(root/'MIGRATION.json',marker)
    with pytest.raises(ValueError,match='cursor'):c.validate_recovery(root)
    marker['resume_after_completed_round']=True;write(root/'MIGRATION.json',marker)
    write(old/'definition.json',{'max_rounds':30})
    with pytest.raises(ValueError,match='cursor'):c.validate_recovery(root)
