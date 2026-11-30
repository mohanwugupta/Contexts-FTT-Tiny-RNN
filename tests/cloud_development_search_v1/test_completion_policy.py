from types import SimpleNamespace
import pytest
from experiments.cloud_development_search_v1 import completion_policy as p
from experiments.cloud_development_search_v1.controller import LIMITS

def test_grace_extends_only_explicit_administrative_wall_budget():
    definition=dict(limits=dict(LIMITS,wall_seconds=187200),finish_active_grace_seconds=14400,finish_active_owner_approved=True)
    assert p.validated_limits(definition,LIMITS)['tokens']==LIMITS['tokens']
    with pytest.raises(ValueError):p.validated_limits(dict(definition,finish_active_owner_approved=False),LIMITS)

def test_deadline_blocks_new_admissions_but_allows_final_review():
    start=1000;admission=start+172800
    active=dict(candidate_id='a',round=45,admitted_at=admission-1)
    store=SimpleNamespace(get=lambda k:start if k=='started' else active if k=='active_comparison' else None)
    definition=dict(finish_active_grace_seconds=14400,finish_active_owner_approved=True)
    assert p.deadlines(store,definition)==(admission,admission+14400)
    with pytest.raises(p.AdmissionClosed):p.require_new_admission(store,definition,admission)
    p.require_role_admission(store,definition,'delib_pi_decision',admission+10)
    with pytest.raises(p.AdmissionClosed):p.require_role_admission(store,definition,'delib_learning',admission+10)
    with pytest.raises(p.AdmissionClosed):p.require_role_admission(store,definition,'delib_pi_decision',admission+14400)

def test_no_grace_without_admitted_comparison():
    store=SimpleNamespace(get=lambda k:1000 if k=='started' else None)
    with pytest.raises(p.AdmissionClosed):p.require_role_admission(store,dict(finish_active_owner_approved=True,finish_active_grace_seconds=14400),'delib_pi_decision',200000)

def test_frozen_worker_store_can_finish_after_admission_deadline(tmp_path):
    import time
    from research_search.orchestration.store import Store
    limits=dict(LIMITS,wall_seconds=187200)
    store=Store(tmp_path,limits)
    try:
        store.control('running');store.set('started',time.time()-172805)
        store.check()
        with pytest.raises(p.AdmissionClosed):p.require_new_admission(store,{'finish_active_owner_approved':True,'finish_active_grace_seconds':14400})
        store.reserve_cpu('finishing',1);store.reconcile_cpu('finishing',.01)
    finally:store.close()

def test_admission_closed_is_graceful_not_controller_failure(tmp_path,monkeypatch):
    from experiments.cloud_development_search_v1 import controller as c,deliberation as d
    from research_search.orchestration.store import Store
    def closed(*args,**kwargs):raise p.AdmissionClosed('done admitting')
    monkeypatch.setattr(d,'run_round',closed)
    store=Store(tmp_path/'data',LIMITS);store.control('running')
    try:
        assert c.deliberation_step(tmp_path,{},store,{},tmp_path/'auth',45,[],set(),9999999999)
        assert store.totals()['optimizer_steps']==0
        assert 'admission_closed' in (tmp_path/'events.jsonl').read_text()
    finally:store.close()

def test_live_recovered_round_contexts_survive_completion_policy_handoff(tmp_path):
    import os,json,hashlib,shutil,copy
    from pathlib import Path
    from experiments.cloud_development_search_v1 import controller as c,deliberation as d
    from experiments.cloud_development_search_v1.continuation import restore_saved_rounds
    from research_search.common import read,write,fingerprint
    source=os.environ.get('CLOUD48_FINISH_SOURCE')
    if not source:pytest.skip('Live recovered round not supplied')
    old=Path(source);new=tmp_path/'new';folder=new/'rounds/45';folder.mkdir(parents=True)
    for name in ('DELIBERATION_INPUT.json','INITIAL_DIAGNOSTICS.json','ADDITIONAL_DIAGNOSTICS.json'):
        if (old/'rounds/45'/name).exists():shutil.copyfile(old/'rounds/45'/name,folder/name)
    hashes={str(q.relative_to(old)):hashlib.sha256(q.read_bytes()).hexdigest() for q in (old/'rounds/45').glob('*.json')}
    write(new/'MIGRATION.json',dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(old),resume_round=45,predecessor_hashes=hashes))
    restored=restore_saved_rounds(old,45,max_rounds=300);history=[dict(status='completed_background_inconclusive')]+restored['history'];seen=restored['seen']
    rotation=copy.deepcopy(c.DEFAULT);rotation['prior']['cue_rotation']=True;seen.add(fingerprint(rotation))
    roles=[]
    def call(label,role,context):
        request=old/'calls'/(label+'-request.json')
        if request.exists():assert read(request)['context']==context,role
        roles.append(role)
        return read(old/'rounds/45'/(role+'.json'))
    class ReachedActiveComparison(Exception):pass
    def evaluate(candidate):raise ReachedActiveComparison
    callbacks=dict(call_role=call,classify_proposal=c.classify_proposal,evaluate_candidate=evaluate,register_predictions=lambda *x:{'fixture':True})
    definition=dict(memory_protocol='bounded-v6',phase_epoch='memory-v6',proposal_pool_size=4,recovered_role_slots={'present':True})
    with pytest.raises(ReachedActiveComparison):d.run_round(new,definition,None,None,None,45,history,seen,float('inf'),callbacks)
    assert len(roles)>=8
