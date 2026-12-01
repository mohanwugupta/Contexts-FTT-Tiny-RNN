import pytest
from research_search.common import read,write
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.research_contract import VERSION,role_policy,TARGET


def test_old_definitions_unchanged_and_unknown_version_rejected():
    assert role_policy({},'delib_pi_select')==''
    with pytest.raises(ValueError):role_policy({'research_contract_version':'unknown'},'initialization')

@pytest.mark.parametrize('role',['initialization','learning','delib_alternative','delib_pi_diagnostics','delib_pi_select','delib_result_critic'])
def test_all_roles_receive_target_and_efficient_test_policy(role):
    text=role_policy({'research_contract_version':VERSION},role)
    assert TARGET in text
    for phrase in ['cheapest permitted test','change the decision','saved evidence','inconclusive','not confirmation']:
        assert phrase in text


def test_fresh_prepare_records_target_version_without_training(tmp_path,monkeypatch):
    runtime=tmp_path/'runtime.json';write(runtime,{})
    deps=tmp_path/'deps';(deps/'torch').mkdir(parents=True)
    monkeypatch.setattr(c,'import_archive',lambda *args:None)
    c.prepare(tmp_path/'new',runtime,'sha256:'+'a'*64,deps,workflow='legacy')
    assert read(tmp_path/'new/definition.json')['research_contract_version']==VERSION

@pytest.mark.parametrize('role',['initialization','delib_pi_select'])
def test_policy_reaches_complete_prompt_before_dispatch(tmp_path,monkeypatch,role):
    import time
    from experiments.cloud_development_search_v1 import native_auth
    class Captured(Exception):pass
    seen=[]
    monkeypatch.setattr(c,'quarantine_saved_role',lambda *args:False)
    monkeypatch.setattr(c,'reuse_completed_role',lambda *args:None)
    monkeypatch.setattr(native_auth,'refresh_auth',lambda *args:b'fixture-not-auth')
    monkeypatch.setattr(c,'quota_check',lambda *args:({},1))
    def capture(prompt,runtime):
        assert prompt.count(TARGET)==1
        assert 'cheapest permitted test' in prompt
        seen.append(prompt)
        raise Captured()
    monkeypatch.setattr(c,'validate_complete_prompt',capture)
    monkeypatch.setattr(c,'launch',lambda *args,**kwargs:pytest.fail('No model call allowed'))
    with pytest.raises(Captured):
        c.call_role(tmp_path,{'research_contract_version':VERSION},None,{},tmp_path/'unused',1,role,{},time.time()+60)
    assert len(seen)==1


def test_v2_allows_small_spillover_but_keeps_context_specificity_and_C_transfer():
    text=role_policy({'research_contract_version':'owner-success-and-efficient-tests-v2'},'delib_pi_select')
    assert 'Small beneficial spillover' in text
    assert 'substantial cross-context gains' in text
    assert 'C and NoContext should also improve' in text
    assert 'no small-spillover restriction on that desired transfer' in text
    assert 'Quantitative tolerances' in text


def test_explicit_v1_keeps_original_target_when_latest_target_is_amended():
    text=role_policy({'research_contract_version':'owner-success-and-efficient-tests-v1'},'initialization')
    assert 'Training in context A should improve A while B stays essentially unchanged.' in text
    assert 'Small beneficial spillover' not in text


def test_v3_makes_loss_primary_without_an_accuracy_prerequisite():
    assert VERSION == 'owner-success-and-efficient-tests-v3'
    text=role_policy({'research_contract_version':VERSION},'delib_pi_select')
    for phrase in ['cross-entropy loss is the primary', 'Accuracy is a secondary',
                   'matched repeat-context baseline', 'accuracy stays flat',
                   'Mixed=[0.5,0.5,0]', 'NoContext=[0,0,0]',
                   'no particular Mixed ordering', 'Small beneficial spillover']:
        assert phrase in text
    assert 'no accuracy floor' in text


def test_explicit_v2_keeps_its_target_when_loss_priority_is_amended():
    from experiments.cloud_development_search_v1.research_contract import TARGET_V2
    text=role_policy({'research_contract_version':'owner-success-and-efficient-tests-v2'},'initialization')
    assert TARGET_V2 in text
    assert 'Small beneficial spillover' in text
    assert 'cross-entropy loss is the primary' not in text
