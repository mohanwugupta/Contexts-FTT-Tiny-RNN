"""Read-only, descriptive research efficiency; never a dispatch rule or reward."""
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from experiments.cloud_open_research_v1 import records

VERSION='analysis-efficiency-v1'
OUTCOMES={'decision_resolved','uncertainty_narrowed','experiment_justified'}


def hashed(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(root, ref):
    path=(root/ref['path']).resolve()
    if not path.is_relative_to(root) or Path(ref['path']).parts[0] not in {'replies','research_records','open_rounds'}:
        raise ValueError('Review references must be saved public scientific evidence within the run')
    if hashed(path)!=ref['sha256']:
        raise ValueError('Review evidence hash changed')
    return path


def report(run, adjudications=None):
    root=Path(run).resolve()
    if not (root/'replies').is_dir():
        raise ValueError('Existing run replies required')
    sources=[];usage={};questions=[];commands=Counter();reply_records=[]
    for scope in ['all','analysis']:
        usage[scope]=dict(replies=0,reported_tokens=0,input_tokens=0,output_tokens=0,cached_input_tokens=0,missing_usage_replies=0)
    for path in sorted((root/'replies').glob('*.json')):
        data=json.loads(path.read_text());reply_records.append((path,data));owner='review_owner' in path.stem
        sources.append(dict(path=str(path.relative_to(root)),sha256=hashed(path)))
        u=data.get('usage',{})
        valid=all(type(u.get(k)) is int and u[k]>=0 for k in ['input_tokens','output_tokens'])
        for scope in ['all']+(['analysis'] if owner else []):
            row=usage[scope];row['replies']+=1
            if valid:
                for k in ['input_tokens','output_tokens','cached_input_tokens']:row[k]+=u.get(k,0)
                row['reported_tokens']+=u['input_tokens']+u['output_tokens']
            else:row['missing_usage_replies']+=1
        if owner:
            for command in data.get('reply',{}).get('commands',[]):commands[json.dumps(command,sort_keys=True)]+=1
    for value in usage.values():value['complete']=value['missing_usage_replies']==0
    for path in sorted((root/'research_records/analysis_owner_v1').glob('*/CURRENT.json')):
        ptr=json.loads(path.read_text());target=root/ptr['source']
        if not target.resolve().is_relative_to(root) or hashed(target)!=ptr['sha256']:raise ValueError('Question pointer hash changed')
        q=records.unseal(target)
        questions.append(dict(id=q['id'],turns=q['turn'],status=q['status'],verdict=q.get('verdict'),paused=bool(q.get('handoff'))))
        sources.extend([dict(path=str(path.relative_to(root)),sha256=hashed(path)),dict(path=ptr['source'],sha256=ptr['sha256'])])
    ledger=None
    dbpath=root/'data/campaign.sqlite'
    if dbpath.exists():
        with sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True) as db:
            ledger=dict(db.execute('select status,count(*) from calls group by status'))
    from .usage_identity import coverage as identity_coverage
    call_coverage=identity_coverage(root,reply_records)
    cost_complete=usage['all']['complete'] and call_coverage['complete']
    for name in call_coverage['sources']:
        path=root/name;sources.append(dict(path=name,sha256=hashed(path)))
    reviewed=None;coverage=None;review_source=None
    if adjudications:
        review_path=Path(adjudications);review=json.loads(review_path.read_text())
        if review.get('version')!=VERSION or Path(review.get('run','')).resolve()!=root:
            raise ValueError('Adjudication version/run mismatch')
        ids={q['id'] for q in questions};seen=set();reviewed=[]
        for entry in review['entries']:
            if entry['question_id'] not in ids or entry['decision_key'] in seen:raise ValueError('Unknown question or duplicate decision unit')
            seen.add(entry['decision_key'])
            if entry['outcome'] not in OUTCOMES|{'no_demonstrated_progress','administrative'}:raise ValueError('Unknown review outcome')
            if not entry.get('reviewer') or not entry.get('rationale') or not entry.get('evidence') or not entry.get('decision_reply'):
                raise ValueError('Named reviewer, rationale, evidence and actual decision reply required')
            for ref in entry['evidence']+[entry['decision_reply']]:reference(root,ref)
            if not entry['decision_reply']['path'].startswith('replies/') or 'open_pi' not in entry['decision_reply']['path']:
                raise ValueError('Decision reference must identify an actual PI reply')
            reviewed.append(entry)
        review_source=dict(path=str(review_path.resolve()),sha256=hashed(review_path))
        coverage=len({e['question_id'] for e in reviewed})/len(ids) if ids else None
    from experiments.cloud_open_research_v1.decision_loop import workflow
    loop_workflow=workflow(root)
    positive=[e for e in reviewed or [] if e['outcome'] in OUTCOMES]
    units=len(positive) if reviewed is not None else None
    tokens=usage['all']['reported_tokens']
    return dict(version=VERSION,run=str(root),resources=usage,ledger_call_statuses=ledger,
        call_identity_coverage=call_coverage,cost_denominator_complete=cost_complete,questions=questions,decision_loop_workflow=loop_workflow,
        workflow=dict(question_count=len(questions),concluded=sum(q['status']=='concluded' for q in questions),
            paused=sum(q['paused'] for q in questions),retrieval_commands=sum(commands.values()),
            distinct_exact_commands=len(commands),repeat_exact_command_occurrences=sum(v-1 for v in commands.values())),
        scientific_efficiency=dict(reviewed_progress_units=units,review_coverage=coverage,
            units_per_million_reported_tokens=units*1e6/tokens if units is not None and cost_complete and tokens else None,
            reported_tokens_per_unit=tokens/units if units and cost_complete else None,
            outcome_counts=dict(Counter(e['outcome'] for e in reviewed or [])),adjudications=reviewed),
        review_source=review_source,sources=sources,
        definitions='EFFICIENCY.md; reviewed distinct decision-relevant outcomes / all reported run input+output tokens. Unknown review or incomplete cost denominator => null. Cached input included, not priced. Negative/inconclusive results can qualify. Turn count, supported verdicts, coverage and successful retrieval are workflow proxies only.',
        limits=['Reviewer judgments are not independent scientific confirmation; hashes verify identity, not reasoning.',
                'No monetary, weekly-percentage or inherited CPU allocation inferred from tokens.',
                'Unreviewed outcomes remain unknown, not failures. Partial reviews yield only reviewed yield, not total true productivity.',
                'No reward, ranking, turn cap, dispatch gate or live lab modification. Compare cohorts only with matched scope and review standards.'])
