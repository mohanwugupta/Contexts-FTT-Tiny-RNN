from experiments.cloud_role_runner_v1.accounting import assess

def events():return [{'type':'turn.started'},{'type':'item.completed','item':{'type':'agent_message','text':'{"ok":true}'}},{'type':'turn.completed','usage':{'input_tokens':31292,'output_tokens':1160,'cached_input_tokens':0}}]

def test_percentage_budget_reservation_is_not_acceptance_ceiling():
    assert not assess(events(),0,32000)['passed']
    result=assess(events(),0,32000,enforce_reservation=False)
    assert result['passed'] and result['reservation_overrun'] and result['reported_tokens']==32452

def test_percentage_budget_keeps_other_failure_checks():
    assert not assess(events(),1,32000,enforce_reservation=False)['passed']
    assert not assess(events()[:-1],0,32000,enforce_reservation=False)['passed']
