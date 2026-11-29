import json
import sqlite3
from experiments.cloud_development_search_v1.audit import build_report


def test_eleven_admission_events_are_seven_candidates_and_exact_unique_calls(tmp_path):
    (tmp_path/'state.json').write_text('{}')
    events=[]
    for i in list(range(7))+[0,1,2,3]:
        events.append(dict(kind='proposal_admission',value=dict(candidate_id=f'round-{i}',round=i,accepted=True)))
    for _ in range(2):
        events.append(dict(kind='role_completed',value=dict(label='round-01-critic',call_id='c1',usage=dict(total_tokens=12))))
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    with sqlite3.connect(tmp_path/'campaign.sqlite') as db:
        db.executescript('CREATE TABLE nodes(id TEXT,status TEXT);CREATE TABLE calls(id TEXT,status TEXT,total INTEGER);')
        db.executemany('INSERT INTO nodes VALUES(?,?)',[(f'round-{i}','active') for i in range(7)])
        db.execute("INSERT INTO calls VALUES('c1','reconciled',12)")
    r=build_report(tmp_path)
    assert r['proposals']['admitted']==7
    assert r['raw_events']['proposal_admission']==11
    assert r['costs']['total_tokens']==12
    assert r['errors']['attempted']==1


def test_event_only_costs_and_results_deduplicate_identity(tmp_path):
    (tmp_path/'state.json').write_text('{}')
    events=[dict(kind='role_completed',value=dict(call_id='c',usage=dict(total_tokens=12))),
            dict(kind='role_completed',value=dict(call_id='c',usage=dict(total_tokens=12))),
            dict(kind='result',value=dict(candidate_id='a',round=1,tested=True,new_result=True,useful=False)),
            dict(kind='result',value=dict(candidate_id='a',round=1,tested=True,new_result=True,useful=False))]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    r=build_report(tmp_path)
    assert r['costs']['total_tokens']==12
    assert r['results']['observed_records']==1
    assert r['results']['tests_executed']==1


def test_job_provenance_does_not_change_status_counts(tmp_path):
    (tmp_path/'state.json').write_text('{}')
    with sqlite3.connect(tmp_path/'campaign.sqlite') as db:
        db.execute('CREATE TABLE jobs(id TEXT,candidate TEXT,payload TEXT,status TEXT)')
        db.executemany('INSERT INTO jobs VALUES(?,?,?,?)',[
            ('old','imported-native-trial','{}','completed'),
            ('new','a','{}','completed'),('failed','a','{}','failed')])
    r=build_report(tmp_path)
    assert r['jobs']['completed']==2 and r['jobs']['failed']==1
    assert r['job_provenance']['cached_jobs']==1
    assert r['job_provenance']['new_jobs']==2


def test_duplicate_role_records_do_not_erase_failure(tmp_path):
    (tmp_path/'state.json').write_text('{}')
    events=[dict(kind='role_failed',value=dict(call_id='c',passed=False,usage=dict(total_tokens=12))),
            dict(kind='role_completed',value=dict(call_id='c',usage=dict(total_tokens=12)))]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    r=build_report(tmp_path)
    assert r['costs']['total_tokens']==12
    assert r['errors']['attempted']==1 and r['errors']['failed']==1
