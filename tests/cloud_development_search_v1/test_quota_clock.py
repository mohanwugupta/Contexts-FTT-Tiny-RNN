import pytest
from experiments.cloud_development_search_v1.controller import advance_allowance

def test_future_reset_timestamp_wobble_is_not_a_new_week():
 previous=dict(reset=10000,last_percent=13,spent=20)
 a=advance_allowance(previous,dict(resetsAt=10002,usedPercent=14),58,observed_at=1000)
 assert a==dict(reset=10000,last_percent=14,spent=21)
 b=advance_allowance(a,dict(resetsAt=10000,usedPercent=14),58,observed_at=1001)
 assert b==a

def test_jitter_does_not_hide_usage_decrease_or_large_future_jump():
 p=dict(reset=10000,last_percent=14,spent=21)
 for w in [dict(resetsAt=10002,usedPercent=13),dict(resetsAt=20000,usedPercent=14)]:
  with pytest.raises(ValueError):advance_allowance(p,w,58,observed_at=1000)

def test_real_rollover_charges_new_usage_and_retains_prior_spend():
 p=dict(reset=10000,last_percent=14,spent=21)
 assert advance_allowance(p,dict(resetsAt=614800,usedPercent=2),58,observed_at=10001)==dict(reset=614800,last_percent=2,spent=23)


def test_provider_advanced_epoch_with_usage_drop_keeps_all_prior_spend():
 previous=dict(reset=1796586847,last_percent=27,spent=34)
 assert advance_allowance(previous,dict(resetsAt=1796791904,usedPercent=1),58,observed_at=1796215160)==dict(reset=1796791904,last_percent=1,spent=35)
