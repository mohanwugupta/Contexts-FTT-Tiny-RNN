import gzip
import hashlib
import json
import sqlite3
from types import SimpleNamespace

import pytest

from experiments.cloud_development_search_v1.storage import compact_completed, measure_storage
from experiments.cloud_development_search_v1.audit import generate_report


def run_root(tmp_path):
    root = tmp_path / 'newrun'
    root.mkdir()
    (root / 'definition.json').write_text(json.dumps(dict(
        version='cloud-development-search-v1', new_run=True, output_root=str(root))))
    return root


def trace(root, job, content=b'{"loss": 1}\n' * 100):
    path = root / 'jobs' / job / 'prior_practice.jsonl'
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return path


def test_completed_lossless_and_repeated_compaction(tmp_path):
    root = run_root(tmp_path)
    content = bytes(range(256)) * 200
    path = trace(root, 'done', content)
    active = trace(root, 'active')
    protected = root / 'jobs' / 'done' / 'progress.pt'
    protected.write_bytes(b'Adam and RNG')
    result = compact_completed(root, ['done'])
    assert result['compacted'][0]['sha256'] == hashlib.sha256(content).hexdigest()
    assert not path.exists()
    assert gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes()) == content
    assert active.exists() and protected.read_bytes() == b'Adam and RNG'
    assert compact_completed(root, ['done'])['compacted'] == []
    json.dumps(result)


def test_refuses_historical_escapes_and_symlinks(tmp_path):
    root = run_root(tmp_path)
    path = trace(root, 'done')
    with pytest.raises(ValueError):
        compact_completed(root, ['../done'])
    assert path.exists()
    (root / 'definition.json').unlink()
    with pytest.raises(ValueError):
        compact_completed(root, ['done'])
    (root / 'definition.json').write_text(json.dumps(dict(
        version='cloud-development-search-v1', new_run=True, output_root=str(root))))
    outside = tmp_path / 'outside'
    outside.mkdir()
    (root / 'jobs' / 'escape').symlink_to(outside, target_is_directory=True)
    (outside / 'prior_practice.jsonl').write_bytes(b'historical')
    with pytest.raises(ValueError):
        compact_completed(root, ['escape'])
    assert (outside / 'prior_practice.jsonl').read_bytes() == b'historical'


def test_conflicting_gzip_preserves_original(tmp_path):
    root = run_root(tmp_path)
    path = trace(root, 'done')
    path.with_suffix('.jsonl.gz').write_bytes(gzip.compress(b'other bytes'))
    with pytest.raises(ValueError):
        compact_completed(root, ['done'])
    assert path.exists()


def test_budget_and_symlink_measurement(tmp_path, monkeypatch):
    root = run_root(tmp_path)
    path = trace(root, 'active')
    (root / 'alias').symlink_to(path)
    from experiments.cloud_development_search_v1 import storage
    monkeypatch.setattr(storage.shutil, 'disk_usage', lambda p: SimpleNamespace(free=4 * 1024**3))
    measured = measure_storage(root)
    assert measured['stop_new_work'] is True
    assert measured['regular_file_bytes'] == sum(p.stat().st_size for p in [path, root / 'definition.json'])
    assert measured['symlinks_skipped'] == 1


def test_audit_preserves_unknown_usage_and_counts(tmp_path):
    root = run_root(tmp_path)
    (root / 'state.json').write_text(json.dumps(dict(
        phase='development', candidates=[dict(id='a', status='admitted'), dict(id='b', status='rejected')],
        checkpoints=[dict(path='jobs/a/pretrained.pt', pinned=True)])))
    events = [
        dict(kind='role_completed', phase='critic', candidate='a', usage=None, passed=True),
        dict(kind='role_completed', phase='critic', candidate='b', usage=dict(total_tokens=12), passed=False),
        dict(kind='scientific_revision', candidate='a'),
        dict(kind='decision_reversal', candidate='b'),
        dict(kind='result', data=dict(id='r', useful=True, new_result=True, candidate='a')),
    ]
    (root / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    report = generate_report(root)
    assert report['proposals']['admitted'] == 1
    assert report['proposals']['rejected'] == 1
    assert report['decisions']['revisions'] == 1
    assert report['decisions']['reversals'] == 1
    assert report['results']['useful_new_results'] == 1
    assert report['costs']['total_tokens'] is None
    assert report['costs']['known_total_tokens'] == 12
    assert report['costs']['by_phase']['critic']['total_tokens'] is None
    assert report['errors']['failed'] == 1 and report['errors']['attempted'] == 2
    assert report['errors']['rate'] == .5
    assert json.loads((root / 'POSTHOC_AUDIT.json').read_text()) == report
    md = (root / 'POSTHOC_AUDIT.md').read_text()
    assert ':' not in md and ';' not in md


def test_audit_original_sqlite_read_only(tmp_path):
    root = run_root(tmp_path)
    dbpath = root / 'campaign.sqlite'
    with sqlite3.connect(dbpath) as db:
        db.executescript('CREATE TABLE nodes(id TEXT,status TEXT,revisions INTEGER);'
                         'CREATE TABLE calls(id TEXT,activity TEXT,total INTEGER,cached INTEGER,status TEXT);'
                         'CREATE TABLE results(id TEXT,value TEXT);'
                         'CREATE TABLE jobs(id TEXT,status TEXT,error TEXT);')
        db.execute("INSERT INTO nodes VALUES('a','active',1)")
        db.execute("INSERT INTO calls VALUES('c','critic',NULL,NULL,'unknown')")
        db.execute('INSERT INTO results VALUES(?,?)', ('r', json.dumps(dict(useful=False))))
        db.execute("INSERT INTO jobs VALUES('j','failed','retained')")
    before = dbpath.read_bytes()
    report = generate_report(root)
    assert report['sqlite']['tables']['nodes'] == 1
    assert report['costs']['total_tokens'] is None
    assert report['jobs']['failed'] == 1
    assert dbpath.read_bytes() == before


def test_native_layout_active_veto_and_optional_target_archive(tmp_path):
    root = run_root(tmp_path)
    data = root / 'data'
    data.mkdir()
    done = trace(data, 'target')
    active = trace(data, 'active')
    states = done.parent / 'states.pt'
    states.write_bytes(b'exact state archive' * 400)
    for name in ['progress.pt', 'pretrained.pt']:
        (done.parent / name).write_bytes(b'raw retained')
    with sqlite3.connect(data / 'campaign.sqlite') as db:
        db.execute('CREATE TABLE jobs(id TEXT,status TEXT,payload TEXT)')
        db.executemany('INSERT INTO jobs VALUES(?,?,?)', [
            ('target', 'completed', json.dumps(dict(kind='target'))),
            ('active', 'running', json.dumps(dict(kind='prior')))])
    result = compact_completed(root, ['target', 'active'], include_target_states=True)
    assert len(result['compacted']) == 2
    assert active.exists()
    assert not states.exists()
    assert gzip.decompress(states.with_suffix('.pt.gz').read_bytes()) == b'exact state archive' * 400
    assert (done.parent / 'progress.pt').read_bytes() == b'raw retained'
    assert (done.parent / 'pretrained.pt').read_bytes() == b'raw retained'
    catalog = json.loads((root / 'STORAGE_CATALOG.json').read_text())
    assert catalog['files']['data/jobs/target/states.pt.gz']['sha256'] == hashlib.sha256(b'exact state archive' * 400).hexdigest()


def test_controller_event_wrapper_and_known_replay_are_not_new_results(tmp_path):
    root = run_root(tmp_path)
    (root / 'state.json').write_text('{}')
    events = [dict(kind='role_completed', value=dict(label='round-1-critic', phase='critic', usage=dict(total_tokens=4))),
              dict(kind='result', value=dict(id='old', useful=True, new_result=True, known_replay=True)),
              dict(kind='diagnostic_proposed', value=dict(id='not-tested'))]
    (root / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events) + '{bad\n')
    report = generate_report(root)
    assert report['costs']['total_tokens'] == 4
    assert report['results']['useful_new_results'] == 0
    assert report['results']['known_replays'] == 1
    assert report['results']['tests_executed'] == 0
    assert report['sources']['malformed_event_lines'] == 1


def test_controller_proposals_admission_decisions_and_phase_attribution(tmp_path):
    root = run_root(tmp_path)
    (root / 'state.json').write_text('{}')
    events = [
        ('proposal', dict(candidate_id='a', status='proposed', role='learning', round=1)),
        ('proposal', dict(candidate_id='b', status='proposed', role='initialization', round=1)),
        ('proposal_admission', dict(candidate_id='a', accepted=True)),
        ('proposal_admission', dict(candidate_id='b', accepted=False)),
        ('role_completed', dict(call_id='c1', label='round-01-result_critic', usage=dict(total_tokens=5))),
        ('decision', dict(candidate_id='a', revision=True, reversal=True)),
        ('result', dict(candidate_id='a', tested=True, new_result=True, classification='background_inconclusive'))]
    (root / 'events.jsonl').write_text(''.join(json.dumps(dict(kind=k, value=v)) + '\n' for k, v in events))
    report = generate_report(root)
    assert report['proposals']['admitted'] == 1
    assert report['proposals']['rejected'] == 1
    assert report['decisions']['revisions'] == 1
    assert report['decisions']['reversals'] == 1
    assert report['results']['tests_executed'] == 1
    assert report['results']['useful_new_results'] == 0
    assert report['costs']['by_phase']['result_critic']['total_tokens'] == 5


def test_catalog_failure_never_removes_original(tmp_path, monkeypatch):
    root = run_root(tmp_path)
    path = trace(root, 'done')
    (root / 'STORAGE_CATALOG.json').write_text('malformed existing catalog')
    with pytest.raises(ValueError):
        compact_completed(root, ['done'])
    assert path.exists()


def test_audit_checkpoint_census_and_unreported_role_attempt(tmp_path):
    root = run_root(tmp_path)
    (root / 'state.json').write_text('{}')
    data = root / 'data'
    path = trace(data, 'done')
    (path.parent / 'pretrained.pt').write_bytes(b'never deserialize this')
    (path.parent / 'progress.pt').write_bytes(b'Adam and RNG')
    with sqlite3.connect(data / 'campaign.sqlite') as db:
        db.execute('CREATE TABLE calls(id TEXT,activity TEXT,total INTEGER,status TEXT)')
        db.execute("INSERT INTO calls VALUES('unknown','pilot_agent',NULL,'unknown')")
    report = generate_report(root)
    assert report['checkpoints']['count'] == 2
    assert report['checkpoints']['pinned'] is None
    assert report['errors']['unreported_role_attempts'] == 1
    assert report['errors']['rate'] is None


def test_verification_failure_retains_original_and_cleans_temp(tmp_path, monkeypatch):
    root = run_root(tmp_path)
    path = trace(root, 'done')
    from experiments.cloud_development_search_v1 import storage
    def corrupt_digest(stream):
        return 'wrong-sha', 0
    monkeypatch.setattr(storage, '_digest', corrupt_digest)
    with pytest.raises(ValueError):
        compact_completed(root, ['done'])
    assert path.exists()
    assert not path.with_suffix('.jsonl.gz').exists()
    assert not list(path.parent.glob('*.tmp'))


def test_concurrent_compactors_are_serialized(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    root = run_root(tmp_path)
    path = trace(root, 'done', b'preserve bytes\n' * 10000)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: compact_completed(root, ['done']), range(2)))
    assert sum(len(r['compacted']) for r in results) == 1
    assert gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes()) == b'preserve bytes\n' * 10000


def test_native_usage_sums_input_and_output_without_double_counting_cache(tmp_path):
    root = run_root(tmp_path)
    (root / 'state.json').write_text(json.dumps(dict(role_records=[
        dict(phase='critic', usage=dict(input_tokens=10, output_tokens=2, cached_input_tokens=8))])))
    assert generate_report(root)['costs']['total_tokens'] == 12
    (root / 'state.json').write_text(json.dumps(dict(role_records=[
        dict(phase='critic', usage=dict(input_tokens=10, cached_input_tokens=8))])))
    assert generate_report(root)['costs']['total_tokens'] is None
