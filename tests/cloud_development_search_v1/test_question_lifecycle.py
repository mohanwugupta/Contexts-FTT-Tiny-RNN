import json
import pytest
from experiments.cloud_development_search_v1 import messaging as m


def root(tmp_path):
    r=tmp_path/'run';r.mkdir()
    (r/'definition.json').write_text(json.dumps(dict(version='cloud-development-search-v1',new_run=True,output_root=str(r))))
    return r


def completion(r,label,ids):
    (r/'replies').mkdir(exist_ok=True)
    (r/'replies'/(label+'.json')).write_text(json.dumps(dict(addressed_message_ids=ids,report='answered')))
    (r/'events.jsonl').write_text(json.dumps(dict(kind='role_completed',value=dict(label=label,call_id='c1')))+'\n')


def test_inclusion_is_not_answer_and_resolved_question_stops_recurring(tmp_path):
    r=root(tmp_path)
    m.queue_message(r,'Explain transfer','all',True,'q')
    m.queue_message(r,'Keep controls fixed','all',False,'g')
    label='round-01-coordinator_decision'
    packet=m.freeze_guidance(r,label,'coordinator_decision')
    m.mark_included(r,label,'c1')
    assert not m.list_messages(r)[0]['resolved']
    completion(r,label,['q','g'])
    m.acknowledge_messages(r,label,['q','g'],'c1')
    assert [x['id'] for x in m.freeze_guidance(r,'round-02-learning','learning')]==['g']
    rows={x['id']:x for x in m.list_messages(r)}
    assert rows['q']['resolved'] is True and rows['g']['resolved'] is False
    assert rows['g']['persistent'] is True
    assert m.freeze_guidance(r,label,'coordinator_decision')==packet
    m.acknowledge_messages(r,label,['q','g'],'c1')
    assert len(m.list_messages(r)[0]['resolutions'])==1


def test_ack_requires_included_actual_reply_and_verified_ids(tmp_path):
    r=root(tmp_path);m.queue_message(r,'Question','coordinator',True,'q')
    label='round-01-coordinator_decision'
    m.freeze_guidance(r,label,'coordinator_decision')
    completion(r,label,['q'])
    with pytest.raises(ValueError):m.acknowledge_messages(r,label,['q'],'c1')
    m.mark_included(r,label,'c1')
    with pytest.raises(ValueError):m.acknowledge_messages(r,label,['missing'],'c1')
    with pytest.raises(ValueError):m.acknowledge_messages(r,label,['q'],'different-call')
    completion(r,label,[])
    with pytest.raises(ValueError):m.acknowledge_messages(r,label,['q'],'c1')


def test_explicit_persistent_question_stays_active(tmp_path):
    r=root(tmp_path)
    record=m.queue_message(r,'Report each round','all',True,'g',persistent=True)
    assert record['persistent'] is True
    assert record['kind']=='guidance'


def test_deliberation_pi_routes_and_can_acknowledge_but_pool_cannot(tmp_path):
    r=root(tmp_path);m.queue_message(r,'Explain the decision','coordinator',True,'q')
    assert m.freeze_guidance(r,'round-02-delib_pool_revision','delib_pool_revision')==[]
    label='round-02-delib_pi_decision'
    assert m.freeze_guidance(r,label,'delib_pi_decision')[0]['id']=='q'
    m.mark_included(r,label,'c1');completion(r,label,['q'])
    m.acknowledge_messages(r,label,['q'],'c1')
    assert m.list_messages(r)[0]['resolved'] is True


def test_snapshot_clears_finished_job_and_missing_actual_usage_is_unknown(tmp_path):
    from research_search.orchestration.store import Store
    r=root(tmp_path)
    (r/'state.json').write_text(json.dumps(dict(phase='deliberation',active_job='finished')))
    store=Store(r/'data',{})
    store.db.execute("INSERT INTO jobs VALUES('finished','a','{}','completed',NULL,NULL)")
    store.db.execute("INSERT INTO calls VALUES('pending','pilot_agent',100,'unknown',NULL,NULL,NULL)")
    snapshot=m.progress_snapshot(r)
    assert snapshot['active_job'] is None
    assert snapshot['active_job_progress'] is None
    assert snapshot['totals']['tokens'] is None
    store.db.execute("INSERT INTO jobs VALUES('actual','a','{}','running',NULL,NULL)")
    assert m.progress_snapshot(r)['active_job']=='actual'
    store.close()
