import json
from experiments.cloud_open_research_v1.table_companion import completed_run


def test_continuation_completion_drains(tmp_path):
    (tmp_path/'state.json').write_text(json.dumps({'status':'completed'}))
    (tmp_path/'OWNER_CONTINUATION_FINISHED.json').write_text(json.dumps({'status':'completed'}))
    assert completed_run(tmp_path)


def test_historical_finish_does_not_stop_running_continuation(tmp_path):
    (tmp_path/'state.json').write_text(json.dumps({'status':'running'}))
    (tmp_path/'FINISHED.json').write_text(json.dumps({'status':'completed'}))
    assert not completed_run(tmp_path)


def test_blocked_is_not_completed(tmp_path):
    (tmp_path/'state.json').write_text(json.dumps({'status':'blocked'}))
    assert not completed_run(tmp_path)


def test_completed_state_without_receipt_does_not_drain(tmp_path):
    (tmp_path/'state.json').write_text(json.dumps({'status':'completed'}))
    assert not completed_run(tmp_path)


def test_normal_and_input_repair_receipts(tmp_path):
    (tmp_path/'state.json').write_text(json.dumps({'status':'completed'}))
    for name in ['FINISHED.json','INPUT_REPAIR_FINISHED.json']:
        p=tmp_path/name
        p.write_text(json.dumps({'status':'completed'}))
        assert completed_run(tmp_path)
        p.unlink()


def test_service_exits_after_completed_continuation_without_waiting_for_deadline(tmp_path, monkeypatch):
    from experiments.cloud_open_research_v1 import table_companion as service
    (tmp_path/'START.json').write_text(json.dumps({'completion_grace_ends':service.time.time()+86400}))
    (tmp_path/'state.json').write_text(json.dumps({'status':'completed'}))
    (tmp_path/'OWNER_CONTINUATION_FINISHED.json').write_text(json.dumps({'status':'completed'}))
    (tmp_path/'OWNER_CONTINUATION_LAUNCH.json').write_text('{}')
    (tmp_path/'OWNER_CONTINUATION.json').write_text(json.dumps({'completion_grace_ends':service.time.time()+86400}))
    calls=[]
    monkeypatch.setattr(service,'cycle',lambda *a: calls.append('cycle'))
    def unexpected_sleep(*a):
        raise AssertionError('Completed continuation must drain immediately')
    monkeypatch.setattr(service.time,'sleep',unexpected_sleep)
    service.run(tmp_path)
    assert calls==['cycle']
    receipt=json.loads((tmp_path/'research_records/evidence_tables_v1/OWNER_CONTINUATION_FINISHED.json').read_text())
    assert receipt['model_calls']==0 and receipt['deadline_unchanged']
