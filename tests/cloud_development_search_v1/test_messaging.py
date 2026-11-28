import json
from pathlib import Path
import pytest
from experiments.cloud_development_search_v1 import messaging as m

def root(tmp_path):
    r=tmp_path/'run';r.mkdir()
    (r/'definition.json').write_text(json.dumps(dict(version='cloud-development-search-v1',new_run=True,output_root=str(r))))
    return r

def test_queue_is_idempotent_and_delivery_is_not_claimed_early(tmp_path):
    r=root(tmp_path)
    a=m.queue_message(r,'Please explain competence','coordinator',True,'msg-1')
    assert m.queue_message(r,'Please explain competence','coordinator',True,'msg-1')['id']==a['id']
    assert len(m.list_messages(r))==1
    assert not m.list_messages(r)[0]['deliveries']
    assert m.freeze_guidance(r,'round-04-learning','learning')==[]
    packet=m.freeze_guidance(r,'round-04-coordinator_select','coordinator_select')
    assert packet[0]['id']==a['id']
    assert m.list_messages(r)[0]['deliveries'][0]['status']=='staged'
    m.mark_included(r,'round-04-coordinator_select','call-1')
    assert m.list_messages(r)[0]['deliveries'][0]['status']=='included'

def test_packet_is_immutable_when_new_messages_arrive(tmp_path):
    r=root(tmp_path);m.queue_message(r,'first','all',True,'a')
    packet=m.freeze_guidance(r,'round-04-initialization','initialization')
    m.queue_message(r,'second','all',True,'b')
    assert m.freeze_guidance(r,'round-04-initialization','initialization')==packet
    assert len(m.freeze_guidance(r,'round-04-learning','learning'))==2

def test_bounds_and_path_safety(tmp_path):
    r=root(tmp_path)
    for text,target,cid in [('x'*3001,'all','a'),('ok','unknown','b'),('ok','all','../escape')]:
        with pytest.raises(ValueError):m.queue_message(r,text,target,True,cid)
    m.queue_message(r,'old','all',True,'same')
    with pytest.raises(ValueError):m.queue_message(r,'different','all',True,'same')

def test_prompt_context_is_bounded_without_mutating_original():
    from experiments.cloud_development_search_v1.controller import bounded_context
    large=[{'hypothesis':'x'*20000,'negative_gain':-0.5,'descriptive_seed_intervals':{'huge':'y'*20000}}]
    before=json.dumps(large)
    packed=bounded_context(large)
    assert len(json.dumps(packed))<=12000
    assert json.dumps(large)==before
    assert packed['summary'][0]['negative_gain']==-0.5
