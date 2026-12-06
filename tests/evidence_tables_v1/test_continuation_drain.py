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
