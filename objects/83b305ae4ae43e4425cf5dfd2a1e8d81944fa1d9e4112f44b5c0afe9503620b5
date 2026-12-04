"""Saved-only operational audit with explicit missingness and source counts."""
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile


def _rows(value):
    if isinstance(value, list):
        return [r for r in value if isinstance(r, dict)]
    if isinstance(value, dict):
        return [dict(v, id=k) for k, v in value.items() if isinstance(v, dict)]
    return []


def _flatten(row):
    data = row.get('data', row.get('value', {}))
    return dict(data if isinstance(data, dict) else {}, **{k: v for k, v in row.items() if k not in {'data', 'value'}})


def _kind(row):
    return str(row.get('kind', row.get('type', row.get('event', '')))).lower()


def _phase(row):
    if row.get('phase') or row.get('role'):
        return row.get('phase') or row.get('role')
    match = re.fullmatch(r'round-\d+-(.+)', str(row.get('label', '')))
    return match.group(1) if match else row.get('activity')


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _cost(row):
    usage = row.get('usage', row.get('provider_usage'))
    usage = usage if isinstance(usage, dict) else {}
    tokens = _number(usage.get('total_tokens', usage.get('total', row.get('total_tokens', row.get('total')))))
    if tokens is None:
        incoming, outgoing = (_number(usage.get(k)) for k in ('input_tokens', 'output_tokens'))
        if incoming is not None and outgoing is not None:
            tokens = incoming + outgoing
    cpu = _number(row.get('cpu_seconds', usage.get('cpu_seconds')))
    return tokens, cpu


def _summarize_cost(rows):
    tokens = [_cost(r)[0] for r in rows]
    cpu = [_cost(r)[1] for r in rows]
    return dict(records=len(rows),
                total_tokens=sum(tokens) if rows and all(x is not None for x in tokens) else None,
                known_total_tokens=sum(x for x in tokens if x is not None) if any(x is not None for x in tokens) else None,
                missing_token_receipts=sum(x is None for x in tokens),
                cpu_seconds=sum(cpu) if rows and all(x is not None for x in cpu) else None,
                known_cpu_seconds=sum(x for x in cpu if x is not None) if any(x is not None for x in cpu) else None)


def _sqlite(path, warnings):
    tables = {}
    if path is None or not path.exists():
        return tables
    if path.is_symlink():
        warnings.append('SQLite symlink was not read')
        return tables
    try:
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            present = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for name in ('nodes', 'calls', 'call_links', 'jobs', 'results', 'events', 'cpu', 'steps'):
                if name in present:
                    tables[name] = [dict(r) for r in db.execute('SELECT * FROM ' + name)]
    except sqlite3.Error as ex:
        warnings.append('SQLite read failed ' + str(ex))
    return tables


def _decode(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _read_state(path, warnings):
    if not path.exists():
        warnings.append('Run state is missing')
        return {}
    try:
        state = json.loads(path.read_text())
        if isinstance(state, dict):
            return state
    except (OSError, ValueError) as ex:
        warnings.append('State read failed ' + str(ex))
    warnings.append('Run state is not a JSON object')
    return {}


def _failed(row):
    status = str(row.get('status', '')).lower()
    return row.get('_observed_failure') is True or row.get('passed') is False or bool(row.get('error')) or status in {
        'failed', 'error', 'uncertain', 'failed_or_unknown', 'technical_or_numerical_failure'}


def _identity(row):
    candidate=next((row[k] for k in ('candidate_id','candidate','id') if row.get(k) is not None),None)
    if candidate is not None:return ('candidate',str(candidate),str(row.get('round','')))
    if row.get('label') is not None:return ('label',str(row['label']))
    return None


def _unique(rows, identity=_identity):
    """Keep distinct entities and retain rows with no usable identity separately."""
    values={}
    for index,row in enumerate(rows):
        key=identity(row)
        values[key if key is not None else ('unidentified',index)]=row
    return list(values.values())


def _role_identity(row):
    return (('call',row['call_id']) if row.get('call_id') is not None
            else ('label',row['label']) if row.get('label') is not None else None)


def build_report(directory, state_file=None, events_file=None, sqlite_path=None):
    """Read saved records only and return a JSON-safe retrospective summary.

    SQLite tables, when present, are authoritative for their record category.
    Otherwise state lists take precedence over event-derived lists. Sources are
    not summed together, avoiding duplicate counts of an event and its snapshot.
    Unknown usefulness or result novelty is never inferred from a successful job.
    """
    root = Path(directory)
    warnings = []
    state_path = Path(state_file) if state_file is not None else root / 'state.json'
    events_path = Path(events_file) if events_file is not None else root / 'events.jsonl'
    database = Path(sqlite_path) if sqlite_path is not None else (
        root / 'data' / 'campaign.sqlite' if (root / 'data' / 'campaign.sqlite').exists()
        else root / 'campaign.sqlite')
    state = _read_state(state_path, warnings)
    events = []
    malformed = 0
    if events_path.exists():
        with events_path.open() as source:
            for line in source:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('Event must be an object')
                    events.append(_flatten(row))
                except ValueError:
                    malformed += 1
        if malformed:
            warnings.append('Malformed event lines retained as an explicit count')
    else:
        warnings.append('Event stream is missing')
    tables = _sqlite(database, warnings)
    db_events = [_flatten(dict(r, data=_decode(r.get('data')))) for r in tables.get('events', [])]
    # The outer event stream governs role/controller work. Store events provide
    # numeric work only when there is no outer stream for that record category.
    proposal_events = [r for r in events if _kind(r) in {
        'proposal', 'proposal_admitted', 'proposal_rejected', 'registered', 'candidate_admitted', 'candidate_rejected'}]
    admissions = [r for r in events if _kind(r) == 'proposal_admission']
    candidates = tables.get('nodes', _rows(state.get('candidates', state.get('proposals'))))
    if not candidates:
        candidates = proposal_events
    admitted = sum(str(r.get('status', '')).lower() in {'admitted', 'active', 'completed', 'accepted'}
                   or _kind(r) in {'proposal_admitted', 'candidate_admitted', 'registered'} for r in candidates)
    rejected_events = [r for r in proposal_events if str(r.get('status', '')).lower() == 'rejected'
                       or _kind(r) in {'proposal_rejected', 'candidate_rejected'}]
    rejected = sum(str(r.get('status', '')).lower() == 'rejected' for r in candidates)
    if 'nodes' in tables:
        # Original Store admits nodes only, rejected proposals live in events.
        rejected = max(rejected, len(rejected_events))
    elif not rejected:
        rejected = len(rejected_events)
    if admissions:
        admissions=_unique(admissions)
        admitted = sum(r.get('accepted') is True for r in admissions)
        rejected = sum(r.get('accepted') is False for r in admissions)
    candidates=_unique(candidates)
    # The ledger contains immutable admitted candidates, irrespective of later
    # frontier retirement. Recovery may repeat admission events without nodes.
    ledger_nodes=_unique(tables.get('nodes',[]),lambda r: ('node',r['id']) if r.get('id') is not None else None)
    if ledger_nodes:
        admitted=len(ledger_nodes)
    elif not admissions:
        admitted=sum(str(r.get('status','')).lower() in {'admitted','active','completed','accepted'}
                     or _kind(r) in {'proposal_admitted','candidate_admitted','registered'} for r in candidates)
        rejected=len(_unique(rejected_events)) or sum(str(r.get('status','')).lower()=='rejected' for r in candidates)
    roles = _rows(state.get('role_records'))
    if not roles:
        roles = [r for r in events if _kind(r) in {
            'role_completed', 'role_failed', 'role_result', 'phase_completed', 'phase_failed',
            'agent_completed', 'agent_failed', 'call_completed'}]
    phase_records = _rows(state.get('phase_records'))
    if not roles:
        roles = phase_records
    failed_identities={_role_identity(r) for r in roles if _failed(r) and _role_identity(r) is not None}
    roles = _unique([dict(r, phase=_phase(r),_observed_failure=_failed(r) or _role_identity(r) in failed_identities)
                     for r in roles],_role_identity)
    costs = roles
    if 'calls' in tables and tables['calls']:
        links = {r['call']: r.get('candidate') for r in tables.get('call_links', [])}
        events_by_call = {r.get('call_id'): r for r in roles if r.get('call_id') is not None}
        costs = []
        for row in _unique(tables['calls'],lambda r: ('call',r['id']) if r.get('id') is not None else None):
            metadata = events_by_call.get(row.get('id'), {})
            row=dict(row)
            if row.get('status')!='reconciled':row['total']=None;row['total_tokens']=None
            costs.append(dict(row, phase=_phase(metadata) or row.get('activity'),
                              candidate=links.get(row.get('id')) or metadata.get('candidate_id', metadata.get('candidate'))))
    cost_summary = _summarize_cost(costs)
    for field in ('phase', 'candidate'):
        groups = defaultdict(list)
        for row in costs:
            groups[str(row.get(field) or row.get(field + '_id') or 'unattributed')].append(row)
        cost_summary['by_' + field] = {k: _summarize_cost(v) for k, v in sorted(groups.items())}
    if tables.get('cpu'):
        actual = [_number(r.get('actual')) for r in tables['cpu']]
        cost_summary['cpu_seconds'] = sum(actual) if all(v is not None for v in actual) else None
        cost_summary['known_cpu_seconds'] = sum(v for v in actual if v is not None) if any(v is not None for v in actual) else None
    raw_results = tables.get('results', _rows(state.get('results')))
    results = []
    for row in raw_results:
        value = _decode(row.get('value', row))
        if isinstance(value, dict):
            results.append(dict(value, id=row.get('id', value.get('id'))))
    if not results:
        results = [r for r in events if _kind(r) in {'result', 'scientific_result', 'worker_result'}]
    results=_unique(results)
    replay = lambda r: r.get('known_replay') is True or r.get('replay') is True or r.get('kind') in {'cached_fixture', 'archived_replay'}
    useful = [r for r in results if r.get('useful') is True and r.get('new_result') is True and not replay(r)]
    decisions = _unique(events or db_events,lambda r: (_kind(r),_identity(r)) if _identity(r) is not None else None)
    revisions = sum(_kind(r) in {'scientific_revision', 'decision_revision', 'scientific_revision_requires_new_id'}
                    or (_kind(r) == 'decision' and r.get('revision') is True) for r in decisions)
    if tables.get('nodes'):
        revisions = max(revisions, sum(int(r.get('revisions') or 0) for r in tables['nodes']))
    jobs = _unique(tables.get('jobs', _rows(state.get('jobs'))),lambda r: ('job',r['id']) if r.get('id') is not None else None)
    job_counts = dict(Counter(str(r.get('status', 'unknown')) for r in jobs))
    imported={}
    imported_path=root/'IMPORTED_CACHE.json'
    if imported_path.is_file() and not imported_path.is_symlink():
        try:
            cache=_decode(imported_path.read_text())
            imported={r.get('job') for r in cache.get('jobs',cache.get('records',[])) if isinstance(r,dict)} if isinstance(cache,dict) else set()
        except (ValueError,TypeError):imported=set()
    cached_jobs=[];new_jobs=[];unknown_jobs=[]
    for job in jobs:
        payload=_decode(job.get('payload',{}))
        if not isinstance(payload,dict):payload={}
        if (job.get('candidate')=='imported-native-trial' or job.get('id') in imported
                or payload.get('known_replay') is True or payload.get('kind')=='cached_fixture'):
            cached_jobs.append(job)
        elif job.get('candidate') is not None or payload:
            new_jobs.append(job)
        else:unknown_jobs.append(job)
    failed = sum(_failed(r) for r in roles)
    unreported = max(0, len(costs) - len(roles))
    checkpoints = _rows(state.get('checkpoints'))
    explicit_checkpoints = bool(checkpoints)
    if not checkpoints:
        jobroot = root / 'data' / 'jobs' if (root / 'data' / 'jobs').exists() else root / 'jobs'
        if jobroot.is_dir() and not jobroot.is_symlink():
            for folder in sorted(jobroot.iterdir()):
                if not folder.is_dir() or folder.is_symlink():
                    continue
                for path in sorted(folder.iterdir()):
                    if (not path.is_symlink() and path.is_file()
                            and (path.name in {'pretrained.pt', 'progress.pt', 'states.pt', 'states.pt.gz'}
                                 or (path.name.startswith('failed_state_') and path.suffix == '.pt'))):
                        checkpoints.append(dict(path=str(path.relative_to(root)), bytes=path.stat().st_size,
                                                pinned=None, job=folder.name))
    # Discovery records are explicit classifications, independent of job success.
    report = dict(
        version='cloud-development-posthoc-audit-v1', phase=state.get('phase'), status=state.get('status'),
        sources=dict(state=str(state_path), events=str(events_path), sqlite=str(database) if database.exists() else None,
                     event_records=len(events), malformed_event_lines=malformed, role_records=len(roles), phase_records=len(phase_records)),
        sqlite=dict(tables={k: len(v) for k, v in tables.items()}, read_only=True),
        raw_events=dict(Counter(_kind(r) for r in events)),
        proposals=dict(observed_records=len(candidates), admitted=admitted, rejected=rejected,
                       proposed_tests=sum(_kind(r) in {'test_proposed', 'diagnostic_proposed', 'proposal'} for r in decisions)),
        errors=dict(attempted=len(roles) + unreported, failed=failed, unreported_role_attempts=unreported,
                    controller_failures=sum(_kind(r) == 'stopped_on_error' for r in events),
                    rate=failed / len(roles) if roles and not unreported else None,
                    by_phase={phase: dict(attempted=len(rows), failed=sum(_failed(r) for r in rows),
                                         rate=sum(_failed(r) for r in rows) / len(rows))
                              for phase, rows in _group(roles, 'phase').items()}),
        results=dict(observed_records=len(results), useful_new_results=len(useful),
                     useful_new_result_ids=[r.get('id') for r in useful],
                     known_replays=sum(replay(r) for r in results),
                     classifications=dict(Counter(str(r.get('classification', 'unknown')) for r in results)),
                     explicitly_not_useful=sum(r.get('useful') is False for r in results),
                     tests_executed=sum(_kind(r) in {'test_executed', 'diagnostic_executed'} for r in decisions)
                                    +sum(r.get('tested') is True and not replay(r) for r in results),
                     missing_novelty=sum('new_result' not in r and not replay(r) for r in results),
                     missing_usefulness=sum('useful' not in r for r in results)),
        decisions=dict(revisions=revisions, reversals=sum(_kind(r) in {'decision_reversal', 'decision_reversed'}
                       or (_kind(r) == 'decision' and r.get('reversal') is True) for r in decisions)),
        costs=cost_summary, jobs=job_counts,
        job_provenance=dict(cached_jobs=len(cached_jobs),new_jobs=len(new_jobs),unknown_jobs=len(unknown_jobs),
                            cached_statuses=dict(Counter(r.get('status','unknown') for r in cached_jobs)),
                            new_statuses=dict(Counter(r.get('status','unknown') for r in new_jobs)),
                            reuse_event_records=sum(_kind(r) in {'job_reused','role_reused','cache_reused'} for r in events),
                            unique_reused_jobs=len(_unique([r for r in events if _kind(r) in {'job_reused','cache_reused'}],
                                lambda r: ('job',r.get('job',r.get('job_id'))) if r.get('job',r.get('job_id')) is not None else None))),
        checkpoints=dict(records=checkpoints, count=len(checkpoints),
                         pinned=sum(r.get('pinned') is True for r in checkpoints) if explicit_checkpoints else None),
        warnings=warnings,
        interpretation='Exploratory saved evidence only. Missing usage and missing outcomes remain unknown. Proposed tests and archived replays do not establish new scientific results.')
    return report


def _group(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or 'unattributed')].append(row)
    return groups


def _atomic(path, content):
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def generate_report(directory, state_file=None, events_file=None, sqlite_path=None):
    """Export machine JSON and a short readable report without executing science."""
    root = Path(directory)
    report = build_report(root, state_file, events_file, sqlite_path)
    _atomic(root / 'POSTHOC_AUDIT.json', json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    p, r, e, c = (report[k] for k in ('proposals', 'results', 'errors', 'costs'))
    tokens = str(c['total_tokens']) if c['total_tokens'] is not None else 'unknown'
    text = (
        '# Development search retrospective\n\n'
        f"Observed {p['admitted']} admitted proposals and {p['rejected']} rejected proposals.\n\n"
        f"Retained {r['observed_records']} result records including {r['useful_new_results']} explicitly useful new results "
        f"and {r['known_replays']} known replays.\n\n"
        f"Recorded {p['proposed_tests']} proposed tests and {r['tests_executed']} executed tests.\n\n"
        f"Observed {e['failed']} failed role attempts across {e['attempted']} recorded attempts.\n\n"
        f"Recorded {report['decisions']['revisions']} scientific revisions and {report['decisions']['reversals']} decision reversals.\n\n"
        f"Actual total token usage is {tokens}. Missing usage remains unknown.\n\n"
        f"Retained {report['checkpoints']['count']} checkpoint records. "
        f"The explicit pinned count is {report['checkpoints']['pinned'] if report['checkpoints']['pinned'] is not None else 'unknown'}.\n\n"
        'The JSON artifact provides phase and candidate costs, source coverage and missingness. '
        'Successful infrastructure and archived replay do not establish a new discovery. '
        'This retrospective does not establish launch readiness.\n')
    _atomic(root / 'POSTHOC_AUDIT.md', text)
    return report
