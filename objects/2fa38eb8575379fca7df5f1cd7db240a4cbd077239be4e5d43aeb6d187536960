"""Recover verified historical proposal text, never scientific outcomes or usage."""
import json,re,sqlite3
from pathlib import Path
from research_search.common import read,write,sha,fingerprint
from experiments.cloud_role_runner_v1.accounting import assess

PROPOSERS={'delib_initialization','delib_learning','delib_capacity','delib_alternative'}

def recover_saved_outputs(source,out):
    from .controller import role_schema,classify_proposal
    import jsonschema
    source=Path(source).resolve();out=Path(out).resolve()
    if out.exists() or out==source or out.is_relative_to(source):raise ValueError('Fresh recovery directory outside historical run required')
    records=[]
    with sqlite3.connect((source/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        tested={fingerprint(json.loads(row[0])['config']) for row in db.execute('SELECT proposal FROM nodes')}
        events=[json.loads(line) for line in (source/'events.jsonl').read_text().splitlines() if line.strip()]
        for event in events:
            if event['kind']!='role_output_rejected':continue
            saved=event['value'];label=saved['label']
            if not re.fullmatch(r'round-\d+-delib_[a-z_]+',label):raise ValueError('Invalid recovery label')
            request_path=source/'calls'/(label+'-request.json');request=read(request_path);role=request['role']
            if role not in PROPOSERS:raise ValueError('Only historical proposals may be recovered')
            attempt=source/'calls'/(label+'-exec');process=read(attempt/'stage/output/PROCESS.json');receipt=read(attempt/'RECEIPT.json')
            stream=[json.loads(line) for line in (attempt/'stage/output/events.jsonl').read_text().splitlines() if line.startswith('{')]
            original=assess(stream,process['returncode'],32000,process['timed_out'])
            recovered=assess(stream,process['returncode'],32000,process['timed_out'],enforce_reservation=False)
            row=db.execute('SELECT * FROM calls WHERE id=?',(saved['call_id'],)).fetchone()
            if (original['passed'] or not recovered['passed'] or not recovered['reservation_overrun']
                or not row or row['status']!='reconciled' or json.loads(row['raw'])!=recovered['reported_usage']
                or row['total']!=recovered['reported_tokens'] or saved['usage']!=recovered['reported_usage']
                or receipt.get('passed') is not True or receipt.get('resources_removed') is not True
                or receipt.get('isolation',{}).get('passed') is not True or receipt.get('timed_out') or receipt.get('cancelled')):
                raise ValueError('Historical rejection is not a verified reservation-only failure: '+label)
            if request['schema']!=role_schema(role):raise ValueError('Historical role schema changed')
            jsonschema.validate(recovered['reply'],request['schema']);classification=classify_proposal(recovered['reply'])
            if classification['status']!='eligible':raise ValueError('Recovered proposal outside registered grammar')
            config_hash=fingerprint(recovered['reply']['config'])
            files=[request_path,attempt/'RECEIPT.json',attempt/'stage/output/PROCESS.json',attempt/'stage/output/events.jsonl']
            record=dict(version='recovered-proposal-v6',label=label,role=role,call_id=saved['call_id'],source_root=str(source),
                source_hashes={str(p.relative_to(source)):sha(p) for p in files},original_context_sha256=fingerprint(request['context']),
                original_reservation=row['reserved'],actual_usage=recovered['reported_usage'],actual_tokens=row['total'],
                reply=recovered['reply'],config_sha256=config_hash,configuration_previously_tested=config_hash in tested,
                scientific_status='proposal_only_no_new_experimental_result',new_model_calls=0,new_optimizer_updates=0)
            records.append(record)
    out.mkdir(parents=True,mode=0o700)
    index=[]
    for record in records:
        p=out/(record['label']+'.json');write(p,record,True)
        index.append(dict(label=record['label'],role=record['role'],file=p.name,sha256=sha(p),config_sha256=record['config_sha256'],
                          configuration_previously_tested=record['configuration_previously_tested'],actual_tokens=record['actual_tokens']))
    distinct={r['config_sha256'] for r in records};untested={r['config_sha256'] for r in records if not r['configuration_previously_tested']}
    summary=dict(version='reply-recovery-index-v6',source_root=str(source),records=index,recovered_replies=len(records),
                 unique_configurations=len(distinct),untested_configurations=len(untested),historical_tokens=sum(r['actual_tokens'] for r in records),
                 new_model_calls=0,new_optimizer_updates=0)
    write(out/'INDEX.json',summary,True)
    return summary

def reuse_archived_proposal(root,definition,store,label,role):
    from .controller import event,role_schema
    import jsonschema
    marker=read(root/'MIGRATION.json');slot=definition['recovered_role_slots'][label]
    if marker.get('owner_authorized') is not True or marker.get('recovered_role_slots',{}).get(label)!=slot:
        raise RuntimeError('Recovered proposal slot lacks explicit migration authorization')
    path=root/slot['artifact']
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or sha(path)!=slot['sha256']:
        raise RuntimeError('Recovered proposal artifact changed')
    record=read(path)
    if record['role']!=role or role not in PROPOSERS:raise RuntimeError('Recovered proposal role changed')
    for relative,digest in record['source_hashes'].items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts or sha(root/relative)!=digest or marker['predecessor_hashes'].get(relative)!=digest:
            raise RuntimeError('Recovered original evidence changed')
    row=store.db.execute('SELECT status,total,raw FROM calls WHERE id=?',(record['call_id'],)).fetchone()
    if not row or row['status']!='reconciled' or row['total']!=record['actual_tokens'] or json.loads(row['raw'])!=record['actual_usage']:
        raise RuntimeError('Recovered proposal usage differs from existing ledger')
    jsonschema.validate(record['reply'],role_schema(role))
    prior=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()] if (root/'events.jsonl').exists() else []
    if not any(x['kind']=='role_recovered' and x['value'].get('label')==label for x in prior):
        event(root,'role_recovered',dict(label=label,original_label=record['label'],original_call_id=record['call_id'],
              original_context_sha256=record['original_context_sha256'],artifact_sha256=slot['sha256'],
              usage_already_accounted=True,new_model_call=False,used_as_historical_proposal=True))
    return record['reply']

def validate_scientific_cursor(predecessor,cursor,marker):
    previous=read(predecessor/'state.json');last=marker['resume_from_last_evaluated_round']
    outcomes=[int(p.parent.name) for name in ('RESULT.json','NUMERIC_RESULT.json') for p in (predecessor/'rounds').glob('*/'+name)]
    if type(last) is not int or not outcomes or max(outcomes)!=last or cursor!=last+1 or previous.get('status')!='completed':
        raise ValueError('Recovery cursor must follow the last completed numerical comparison')
    allowed={'empty_pool_warning','diagnostic_plan_unavailable','selection_unavailable','comparison_critic_unavailable'}
    for number in range(cursor,previous['round']+1):
        path=predecessor/'rounds'/('%02d'%number)/'CONTINUATION.json'
        entry=read(path)['history_entry']
        if entry.get('status') not in allowed or entry.get('result') or entry.get('proposal'):
            raise ValueError('Cannot archive a completed, admitted or PI-stopped scientific round')
    return True
