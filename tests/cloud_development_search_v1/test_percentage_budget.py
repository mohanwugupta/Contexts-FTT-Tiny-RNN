import pytest
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore,open_usage_store
from research_search.orchestration.budget import BudgetError

def test_percentage_mode_accounts_beyond_legacy_token_cap_and_call_estimate(tmp_path):
    limits=dict(c.LIMITS,tokens=100)
    with_store=PercentageUsageStore(tmp_path,limits)
    try:
        with_store.control('running')
        for n in range(2):
            with_store.reserve_call(f'call{n}','pilot_agent',50,False)
            with_store.reconcile_call(f'call{n}',dict(input_tokens=90,output_tokens=10,cached_input_tokens=0))
        assert with_store.totals()['tokens']==200
        assert with_store.get('status')=='running'
        assert with_store.get('limits')==limits
    finally:with_store.close()

def test_unknown_usage_still_blocks_dispatch(tmp_path):
    s=PercentageUsageStore(tmp_path,c.LIMITS)
    try:
        s.control('running');s.reserve_call('a','pilot_agent',50,False);s.reconcile_call('a',None)
        assert s.get('status')=='manual_checkpoint'
        with pytest.raises(BudgetError):s.reserve_call('b','pilot_agent',50,False)
    finally:s.close()

def test_percentage_mode_preserves_deadline_and_cpu_guards(tmp_path):
    import time
    s=PercentageUsageStore(tmp_path,c.LIMITS)
    try:
        s.control('running');s.set('started',time.time()-c.LIMITS['wall_seconds']-1)
        with pytest.raises(BudgetError,match='Wall-clock'):s.reserve_call('a','pilot_agent',50,False)
    finally:s.close()

def test_mode_requires_explicit_owner_policy(tmp_path):
    with pytest.raises(ValueError):open_usage_store(tmp_path,{'usage_budget_mode':'weekly_percentage'})

def test_explicit_percentage_policy_selects_host_store(tmp_path):
    definition=dict(limits=c.LIMITS,usage_budget_mode='weekly_percentage',aggregate_token_cap=None,
                    percentage_budget_owner_approved=True,weekly_baseline=58,owner_weekly_limit=95,
                    stop_dispatch_percent=93,weekly_max_percentage_points=37,weekly_cumulative_dispatch_stop=35)
    s=open_usage_store(tmp_path,definition)
    try:assert isinstance(s,PercentageUsageStore)
    finally:s.close()

def test_fifty_percent_policy_requires_consistent_inherited_checkpoint(tmp_path):
 d=dict(limits=c.LIMITS,usage_budget_mode='weekly_percentage',aggregate_token_cap=None,percentage_budget_owner_approved=True,weekly_baseline=58,percentage_policy_version='weekly-total-ceiling-v2',owner_weekly_limit=50,stop_dispatch_percent=48,weekly_max_percentage_points=57,weekly_cumulative_dispatch_stop=55,weekly_limit_owner_approval={'total_weekly_ceiling':50,'inherited_allowance':{'spent':12,'last_percent':5,'reset':100}},quota_provenance={'checkpoint':{'spent':12,'last_percent':5,'reset':100}})
 s=open_usage_store(tmp_path,d)
 try:assert isinstance(s,PercentageUsageStore)
 finally:s.close()
 for key,value in [('owner_weekly_limit',95),('stop_dispatch_percent',50),('weekly_max_percentage_points',99)]:
  with pytest.raises(ValueError):open_usage_store(tmp_path,dict(d,**{key:value}))
