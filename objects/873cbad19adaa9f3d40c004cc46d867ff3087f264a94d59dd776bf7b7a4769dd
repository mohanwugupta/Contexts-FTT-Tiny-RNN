"""Declarative predictions, registered before execution and assessed from saved CSVs."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from .diagnostics import CUES,Evidence,digest,paired_rows


def prediction_schema():
    return dict(type='array',minItems=1,maxItems=8,items=dict(type='object',additionalProperties=False,
        required=['update','metric','cue','direction','aggregate','compare','per_seed_criterion'],properties=dict(
            update=dict(type='integer',minimum=0,maximum=330),metric=dict(type='string',enum=['ce','accuracy','ce_gain','accuracy_gain']),cue=dict(type='string',enum=list(CUES)),
            direction=dict(type='string',enum=['greater','less']),aggregate=dict(type='string',enum=['median']),compare=dict(type='string',enum=['DEFAULT']),
            per_seed_criterion=dict(type='string',enum=['all','majority']))))


def validate_specs(specs):
    import jsonschema
    jsonschema.validate(specs,prediction_schema())
    if len({digest(s) for s in specs})!=len(specs):raise ValueError('Duplicate prediction specifications')


def _registration_path(e,candidate_id):
    e.config(candidate_id)
    if candidate_id=='matched-control':raise ValueError('Predictions require a registered candidate node')
    return e.path('predictions/'+candidate_id+'/REGISTRATION.json')


def register_predictions(root,candidate_id,specs,registered_at=None):
    """Exclusive saved registration; attempted matching configurations cannot be prospective.

    registered_at is informational caller provenance. Actual capture time is always
    independently recorded and retrospective timestamps cannot alter cache facts.
    """
    validate_specs(specs);e=Evidence(root);path=_registration_path(e,candidate_id)
    attempted=[j['id'] for j in e.matching(candidate_id,completed=False) if j['attempted']]
    now=time.time()
    if registered_at is not None and (type(registered_at) not in (int,float) or not math.isfinite(registered_at) or registered_at>now+1):raise ValueError('Invalid registration timestamp')
    record=dict(version='cloud48-predictions-v1',candidate_id=candidate_id,config_sha256=digest(e.config(candidate_id)),
                specs=specs,spec_sha256=digest(specs),registered_at=now,caller_registered_at=registered_at,
                prospective=not attempted,already_attempted_jobs=attempted,registry_sha256=e.registry_hash,
                module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                limitation='Development predictions; previously available matching results are exploratory only')
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with path.open('x',encoding='utf8') as stream:
        os.chmod(path,0o600);json.dump(record,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return record


def assess_predictions(root,candidate_id,specs,registered_at=None,registration=None):
    validate_specs(specs);e=Evidence(root);path=_registration_path(e,candidate_id)
    # The caller cannot create a prospective label by supplying an invented dict/time.
    saved=json.loads(path.read_text()) if path.is_file() else None
    if registration is not None and saved!=registration:raise ValueError('Registration does not match persisted record')
    valid=bool(saved and saved.get('version')=='cloud48-predictions-v1' and saved.get('candidate_id')==candidate_id
               and saved.get('spec_sha256')==digest(specs) and saved.get('specs')==specs
               and saved.get('config_sha256')==digest(e.config(candidate_id)))
    if saved and not valid:raise ValueError('Prediction specification/config changed after registration')
    assessments=[]
    for spec in specs:
        paired=paired_rows(e,candidate_id,spec['update'],spec['cue'])
        metric=spec['metric']+'_candidate_minus_DEFAULT'
        rows=[r for r in paired['rows'] if r.get(metric) is not None]
        seeds={}
        for row in rows:seeds.setdefault(row['seed'],[]).append(row[metric])
        per_seed=[dict(seed=seed,paired_tasks=len(values),median=statistics.median(values)) for seed,values in sorted(seeds.items())]
        direction=(lambda x:x<0) if spec['direction']=='less' else (lambda x:x>0)
        count=sum(direction(r['median']) for r in per_seed)
        missing=paired['missing_candidate']+paired['missing_control']+len(paired['rows'])-len(rows)
        status='missing_paired_data' if not rows else 'partial_paired_data' if missing else 'assessed'
        supported=None if status!='assessed' else (count==len(per_seed) if spec['per_seed_criterion']=='all' else count>len(per_seed)/2)
        assessments.append(dict(spec=spec,status=status,paired_cells=len(rows),paired_median=statistics.median([r[metric] for r in rows]) if rows else None,
            per_seed=per_seed,seeds_meeting_direction=count,independent_seeds=len(per_seed),supported=supported,
            missing_candidate=paired['missing_candidate'],missing_control=paired['missing_control'],
            missing_nonfinite=len(paired['rows'])-len(rows),missing_metric_reason='Absent/nonfinite metric or absent own-step0 baseline',
            missing_initial_candidate=paired['missing_initial_candidate'],missing_initial_control=paired['missing_initial_control'],paired_rows=rows))
    return dict(candidate_id=candidate_id,label='prospective' if valid and saved.get('prospective') else 'exploratory',
                registration_sha256=digest(saved) if saved else None,spec_sha256=digest(specs),assessments=assessments,
                effect_sign='candidate minus DEFAULT; no clipping of negative effects',
                uncertainty='Two-seed development comparisons are descriptive, not confirmation; no task-level confidence interval',
                **e.receipt())
