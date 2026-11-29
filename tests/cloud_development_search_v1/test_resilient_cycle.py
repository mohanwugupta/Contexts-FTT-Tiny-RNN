import copy
from experiments.cloud_development_search_v1 import controller as c

def proposal():
    return dict(id='test',hypothesis='test',prediction='test',alternative='test',config=copy.deepcopy(c.DEFAULT))

def test_baseline_is_abstention_and_does_not_raise():
    result=c.classify_proposal(proposal())
    assert result['status']=='abstained' and result['proposal'] is None

def test_invalid_proposal_does_not_discard_valid_peer():
    a=proposal();a['config']['model']['centered']=True
    b=proposal();b['config']['model']['centered']=True;b['config']['model']['gate']=True
    assert c.classify_proposal(a)['status']=='eligible'
    assert c.classify_proposal(b)['status']=='invalid'
    assert c.resolve_selection({'selected':'initialization'},{'initialization':a})==a

def test_coordinator_cannot_select_ineligible_role():
    import pytest
    with pytest.raises(ValueError):c.resolve_selection({'selected':'learning'},{'initialization':proposal()})

def test_registered_catalogue_exposes_missing_learning_operators():
    grammar=c.registered_operators()
    assert grammar['target.update_rule']==['native','slow_recurrence','reset_first_moment','freeze_context','readout_only']
    for rule in grammar['target.update_rule'][1:]:
        p=proposal();p['config']['target']['update_rule']=rule
        assert c.classify_proposal(p)['status']=='eligible'

def run_mocked_round(tmp_path,monkeypatch,quota_failure=False):
    import json,time
    from pathlib import Path
    from research_search.orchestration.store import Store
    from research_search.common import sha,write
    old=tmp_path/'old';old.mkdir();root=tmp_path/'new';root.mkdir()
    start=time.time()-10;state=dict(status='stopped',round=3,started=start,deadline=start+c.LIMITS['wall_seconds'])
    write(old/'state.json',state);write(root/'state.json',state)
    runtime=tmp_path/'runtime.json';write(runtime,{})
    definition=dict(version='cloud-development-search-v1',new_run=True,output_root=str(root),limits=c.LIMITS,
                    runtime=str(runtime),runtime_sha256=sha(runtime),controller_hashes={})
    write(root/'definition.json',definition)
    write(root/'MIGRATION.json',dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(old),
        predecessor_hashes={'state.json':sha(old/'state.json')},inherited_started=start,inherited_deadline=state['deadline'],resume_round=3))
    auth=tmp_path/'auth.json';write(auth,{'auth_mode':'chatgpt','tokens':{'access_token':'synthetic_fixture_only'}})
    store=Store(root/'data',c.LIMITS);store.set('started',start);store.set('status','running');store.close()
    import experiments.cloud_development_search_v1.continuation as continuation
    monkeypatch.setattr(continuation,'restore_saved_rounds',lambda *args,**kwargs:dict(history=[],seen=set()))
    seen=[]
    valid=proposal();valid['config']['model']['centered']=True
    def role(*args):
        round_number,name,context=args[5:8];seen.append((round_number,name))
        if name=='initialization':return valid
        if name=='learning':return proposal()
        if name=='coordinator_select':
            assert set(context)=={'initialization','_recoverable_errors'}
            if quota_failure:raise ValueError('unknown quota')
            return {'selected':'learning','reason':'unavailable role'}
        if name=='coordinator_recovery':return dict(action='continue',selected='initialization',reason='use valid peer',next_hypothesis='test')
        if name=='proposal_critic':return dict(accept=True)
        if name=='result_critic':return dict(recommendation='test')
        if name=='coordinator_decision':return dict(decision='stop',reason='fixture finished',next_hypothesis='none')
        raise AssertionError(name)
    monkeypatch.setattr(c,'call_role',role)
    evaluated=[]
    def evaluate(root,store,candidate,round_number,deadline):
        evaluated.append(round_number);return dict(classification='fixture_only',candidate=candidate['id'])
    monkeypatch.setattr(c,'evaluate_round',evaluate)
    import experiments.cloud_development_search_v1.storage as storage
    monkeypatch.setattr(storage,'measure_storage',lambda root:dict(stop_new_work=False))
    import experiments.cloud_development_search_v1.audit as audit
    monkeypatch.setattr(audit,'generate_report',lambda root:None)
    monkeypatch.setattr(c,'launch',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No model transport')))
    return root,auth,seen,evaluated

def test_resume_cursor_keeps_valid_peer_and_coordinator_repairs_selection(tmp_path,monkeypatch):
    root,auth,seen,evaluated=run_mocked_round(tmp_path,monkeypatch)
    result=c.run(root,auth,recover_authorized=True)
    assert result['status']=='completed'
    assert all(round_number==3 for round_number,role in seen)
    assert (3,'coordinator_recovery') in seen
    assert evaluated==[3]

def test_accounting_error_is_not_misclassified_as_proposal_failure(tmp_path,monkeypatch):
    import pytest
    root,auth,seen,evaluated=run_mocked_round(tmp_path,monkeypatch,quota_failure=True)
    with pytest.raises(ValueError,match='unknown quota'):c.run(root,auth,recover_authorized=True)
    assert (3,'coordinator_recovery') not in seen
    assert evaluated==[]

def test_only_fully_accounted_isolated_numeric_failures_are_quarantined(tmp_path):
    from research_search.orchestration.store import Store
    s=Store(tmp_path/'data',c.LIMITS);s.control('running')
    receipt={'passed':False,'isolation':{'passed':True},'cpu_seconds':0.5}
    try:
        assert c.can_quarantine_numeric_failure(s,'job',receipt)
        s.charge_step('job',1)
        assert not c.can_quarantine_numeric_failure(s,'job',receipt)
        s.complete_step('job',1,'hash')
        assert c.can_quarantine_numeric_failure(s,'job',receipt)
        receipt['isolation']['passed']=False
        assert not c.can_quarantine_numeric_failure(s,'job',receipt)
    finally:s.close()

def test_metered_schema_failure_is_saved_and_never_retried(tmp_path,monkeypatch):
    import json,time
    from research_search.orchestration.store import Store
    from research_search.common import write
    from experiments.cloud_development_search_v1 import native_auth
    root=tmp_path/'run';root.mkdir();s=Store(root/'data',c.LIMITS);s.control('running')
    usage=dict(input_tokens=100,cached_input_tokens=0,output_tokens=5)
    monkeypatch.setattr(native_auth,'refresh_auth',lambda *a,**k:b'fixture')
    monkeypatch.setattr(c,'quota_check',lambda *a,**k:({},58))
    monkeypatch.setattr(c,'assess',lambda *a,**k:dict(passed=True,usage=usage,reply={}))
    launched=[]
    def launch(runtime,attempt,*a,**k):
        launched.append(attempt)
        write(attempt/'RECEIPT.json',dict(resources_removed=True,isolation={'passed':True}))
        return dict(passed=True,resources_removed=True,isolation={'passed':True},CPU_seconds=.1,relay_CPU_seconds=.1,stdout='',returncode=0)
    monkeypatch.setattr(c,'launch',launch)
    import pytest
    try:
        for i in range(2):
            with pytest.raises(c.RecoverableRoleError):
                c.call_role(root,{},s,{},root/'auth',3,'initialization',[],time.time()+100)
        assert len(launched)==1
        assert s.totals()['tokens']==105 and s.totals()['reserved_tokens']==0
    finally:s.close()
