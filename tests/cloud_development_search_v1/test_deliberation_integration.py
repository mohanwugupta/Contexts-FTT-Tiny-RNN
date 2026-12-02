import copy
import json
import time
from pathlib import Path
from unittest.mock import patch

from experiments.cloud_development_search_v1 import controller as c
from research_search.orchestration.store import Store


def test_rich_packets_keep_all_four_candidates_and_signed_numeric_rows():
    packet={'proposals':[{'id':str(i),'hypothesis':'x'*3000,'gain':-float(i)} for i in range(4)]}
    original=copy.deepcopy(packet)
    packed=c.rich_context(packet,4000)
    content=packed.get('evidence',packed)
    assert len(content['proposals'])==4
    assert [v['gain'] for v in content['proposals']]==[0.,-1.,-2.,-3.]
    assert len(json.dumps(packed))<=4000 and packet==original


def test_new_role_schema_and_source_are_distinct_from_legacy():
    from experiments.cloud_development_search_v1.deliberation import instruction_source
    assert instruction_source('delib_pi_select')=='coordinator'
    assert instruction_source('delib_initialization')=='initialization'
    assert instruction_source('delib_comparison_critic')=='critic'
    assert 'diagnostic_requests' in c.role_schema('delib_pi_diagnostics')['properties']
    assert 'addressed_message_ids' in c.role_schema('delib_pi_decision')['properties']
    assert 'selected' in c.role_schema('coordinator_select')['properties']


def test_controller_persists_assessed_result_without_duplicate_registration(tmp_path):
    from experiments.cloud_development_search_v1 import deliberation,audit
    root=tmp_path/'run';root.mkdir();store=Store(root/'data',c.LIMITS);store.control('running')
    config=copy.deepcopy(c.DEFAULT);config['model']['centered']=True
    candidate=dict(id='round-09-delib_initialization',hypothesis='test',prediction='test',alternative='test',config=config)
    base=dict(candidate=candidate['id'],classification='fixture_only')
    final=dict(base,prediction_assessment={'label':'prospective'})
    calls=[]
    def fake_round(*args):
        callbacks=args[-1]
        callbacks['register_candidate'](candidate)
        assert callbacks['evaluate_candidate'](candidate)==base
        calls.append('round')
        return dict(stop=False,history_entry=dict(proposal=candidate,result=final,decision={'decision':'revise'}),selected=candidate,result=final)
    history=[]
    try:
        with patch.object(deliberation,'run_round',fake_round),patch.object(c,'evaluate_round',return_value=base),patch.object(audit,'generate_report',return_value={}):
            assert c.deliberation_step(root,{},store,{},root/'auth',9,history,set(),time.time()+100) is False
        assert store.db.execute('SELECT count(*) FROM nodes').fetchone()[0]==1
        saved=json.loads(store.db.execute('SELECT value FROM results').fetchone()[0]);assert saved==final
        assert store.totals()['optimizer_steps']==0
        assert len(history)==1
    finally:store.close()

def test_targeted_guidance_routes_to_new_specialist_names():
    from experiments.cloud_development_search_v1 import messaging
    assert messaging._matches('initialization','delib_initialization')
    assert messaging._matches('learning','delib_learning')
    assert not messaging._matches('learning','delib_pi_select')

def test_invalid_message_ack_is_feedback_not_a_research_stop(tmp_path):
    from experiments.cloud_development_search_v1 import native_auth,messaging
    from research_search.common import write
    root=tmp_path/'run';root.mkdir();store=Store(root/'data',c.LIMITS);store.control('running')
    usage=dict(input_tokens=100,cached_input_tokens=0,output_tokens=5)
    reply=dict(reason='fixture',open_questions=[],addressed_message_ids=['not-in-inbox'],diagnostic_requests=[])
    result=dict(passed=True,resources_removed=True,isolation={'passed':True},CPU_seconds=.1,relay_CPU_seconds=.1,stdout='',returncode=0)
    def launch_fixture(runtime,attempt,*args,**kwargs):
        write(attempt/'RECEIPT.json',dict(passed=True,resources_removed=True,effective_configuration_verified=True,isolation={'passed':True}))
        return result
    try:
        with patch.object(native_auth,'refresh_auth',return_value=b'fixture'),patch.object(c,'quota_check',return_value=({},58)),patch.object(c,'assess',return_value=dict(passed=True,usage=usage,reply=reply)),patch.object(c,'launch',side_effect=launch_fixture),patch.object(messaging,'freeze_guidance',return_value=[]),patch.object(messaging,'mark_included'),patch.object(messaging,'acknowledge_messages',side_effect=ValueError('Unknown message ID')):
            assert c.call_role(root,{'communication_enabled':True},store,{},root/'auth',9,'delib_pi_diagnostics',{},time.time()+100)==reply
        assert store.get('status')=='running' and store.totals()['tokens']==105
        assert 'message_ack_rejected' in (root/'events.jsonl').read_text()
    finally:store.close()
