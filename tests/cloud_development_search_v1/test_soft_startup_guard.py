import pytest
from experiments.cloud_development_search_v1 import controller as c
from research_search.orchestration.store import Store
from research_search.common import write,sha
from unittest.mock import patch

def test_total_prompt_size_is_advisory_and_counts_utf8_bytes():
    assert not c.validate_complete_prompt('x'*66819,{'prompt_max_bytes':131072})['exceeded']
    assert c.validate_complete_prompt('x'*131073,{'prompt_max_bytes':131072})['exceeded']
    value=c.validate_complete_prompt('é'*70000,{'prompt_advisory_bytes':131072})
    assert value['actual_bytes']==140000 and value['exceeded'] and value['advisory_only']

def test_quarantined_unknown_call_is_not_retried_or_erased(tmp_path):
    label='round-36-delib_initialization';root=tmp_path;store=Store(root/'data',c.LIMITS)
    try:
        store.control('running');store.reserve_call('failed','pilot_agent',32000,False);store.reserve_cpu('held',120)
        store.reconcile_call('failed',None)
        receipt=root/'calls'/(label+'-exec')/'RECEIPT.json';write(receipt,dict(passed=False,resources_removed=True))
        hold=dict(call_id='failed',cpu_id='held',receipt_sha256=sha(receipt),reserved_tokens=32000,reserved_cpu_seconds=120)
        relative=str(receipt.relative_to(root));definition={'quarantined_roles':{label:hold}}
        write(root/'MIGRATION.json',dict(owner_authorized=True,quarantined_roles={label:hold},predecessor_hashes={relative:sha(receipt)}))
        with patch.object(c,'launch') as launch:
            with pytest.raises(c.RecoverableRoleError,match='quarantined'):
                c.call_role(root,definition,store,{},root/'auth',36,'delib_initialization',{},9999999999)
            launch.assert_not_called()
        assert store.totals()['reserved_tokens']==32000
        assert store.totals()['reserved_cpu_seconds']==120
        assert store.db.execute("SELECT status,total FROM calls WHERE id='failed'").fetchone()['status']=='unknown'
    finally:store.close()

def test_proven_pre_model_rejection_is_recoverable_and_not_replayed(tmp_path):
    import time
    from experiments.cloud_development_search_v1 import native_auth
    root=tmp_path;store=Store(root/'data',c.LIMITS);store.control('running')
    label='round-36-delib_learning';attempt=root/'calls'/(label+'-exec')
    result=dict(passed=False,returncode=3,resources_removed=True,effective_configuration_verified=True,
                startup_rejected=True,process={'no_model_started':True},CPU_seconds=.01,relay_CPU_seconds=.01)
    def launch(*args,**kwargs):write(attempt/'RECEIPT.json',result);return result
    try:
        with patch.object(native_auth,'refresh_auth',return_value=b'{}'),patch.object(c,'quota_check',return_value=({},64)),patch.object(c,'launch',side_effect=launch),patch.object(c,'assess') as assess:
            with pytest.raises(c.RecoverableRoleError,match='before model dispatch'):
                c.call_role(root,{},store,{},root/'auth',36,'delib_learning',{},time.time()+100)
            assess.assert_not_called()
        assert store.get('status')=='running' and store.totals()['tokens']==0 and store.totals()['reserved_tokens']==0
        with patch.object(c,'launch') as launched:
            with pytest.raises(c.RecoverableRoleError,match='no retry'):
                c.call_role(root,{},store,{},root/'auth',36,'delib_learning',{},time.time()+100)
            launched.assert_not_called()
    finally:store.close()
