"""Bounded, read-only queries over registered completed scientific evidence.

No model/checkpoint loading and no arbitrary paths, code, SQL or metric formulas.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import time

from experiments.cloud_native_trial_v1.control import DEFAULT

KINDS=('candidate_summary','checkpoint_metrics','competence_breakdown','bias_controls','paired_gains')
CUES=('A','B','C','Mixed-average','NoContext')
IDENTIFIER=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}')
MAX_JOBS=1024
MAX_BYTES=64*1024*1024
MAX_FILE=8*1024*1024
MAX_ROWS=200000

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

class Evidence:
    """One bounded snapshot of registry rows and verified fixed-name evidence."""
    def __init__(self,root):
        self.root=Path(root).resolve();self.start=time.monotonic();self.cpu=time.process_time()
        self.bytes=0;self.rows_read=0;self.sources={};self.cache={}
        db=self.path('data/campaign.sqlite')
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=1) as conn:
            conn.row_factory=sqlite3.Row
            conn.execute('PRAGMA query_only=ON')
            conn.set_progress_handler(lambda:int(time.monotonic()-self.start>8),1000)
            nodes=[dict(row) for row in conn.execute('SELECT id,proposal FROM nodes LIMIT 1025')]
            jobs=[dict(row) for row in conn.execute('SELECT id,candidate,payload,status FROM jobs LIMIT 1025')]
            if len(nodes)>MAX_JOBS or len(jobs)>MAX_JOBS:raise ValueError('Evidence registry bound exceeded')
            # Attempted steps matter for prospective labels, including interrupted jobs.
            attempted={row[0] for row in conn.execute('SELECT DISTINCT job FROM steps LIMIT 1025')}
        if len(attempted)>MAX_JOBS:raise ValueError('Attempt registry bound exceeded')
        self.registry_hash=digest(dict(nodes=nodes,jobs=jobs,attempted=sorted(attempted)))
        self.nodes={n['id']:json.loads(n['proposal']) for n in nodes}
        self.jobs=[]
        for row in jobs:
            if not IDENTIFIER.fullmatch(row['id']):raise ValueError('Unsafe registered job identifier')
            self.check()
            row['payload']=json.loads(row['payload']);row['attempted']=row['id'] in attempted or row['status']!='queued'
            self.jobs.append(row)
    def check(self):
        if time.monotonic()-self.start>8 or time.process_time()-self.cpu>5:raise ValueError('Diagnostic time bound exceeded')
        if self.bytes>MAX_BYTES or self.rows_read>MAX_ROWS:raise ValueError('Diagnostic read bound exceeded')
    def path(self,relative):
        p=self.root/relative
        if p.is_symlink() or not p.resolve().is_relative_to(self.root):raise ValueError('Evidence path escapes root')
        return p
    def config(self,candidate_id):
        if candidate_id=='matched-control':return DEFAULT
        if not isinstance(candidate_id,str) or not IDENTIFIER.fullmatch(candidate_id) or candidate_id not in self.nodes:
            raise ValueError('Candidate must be a registered Store node or matched-control')
        return self.nodes[candidate_id]['config']
    def matching(self,candidate_id,kind=None,completed=True):
        config=self.config(candidate_id)
        def same(p):
            # Competence is evaluated before target-only changes and can share its exact prior.
            if kind in ('prior','competence'):
                return all(p['config'][k]==config[k] for k in ('model','prior'))
            return p.get('config')==config
        return [j for j in self.jobs if same(j['payload']) and (kind is None or j['payload'].get('kind')==kind)
                and (not completed or j['status']=='completed')]
    def load(self,job,filename):
        self.check();relative='data/jobs/'+job['id']+'/'+filename
        if relative in self.cache:return self.cache[relative]
        path=self.path(relative)
        if not path.is_file():return None
        size=path.stat().st_size
        if size>MAX_FILE or self.bytes+size>MAX_BYTES:raise ValueError('Diagnostic file bound exceeded')
        raw=path.read_bytes();self.bytes+=len(raw);self.check()
        self.sources[relative]=hashlib.sha256(raw).hexdigest()
        if filename.endswith('.csv'):
            value=[]
            for row in csv.DictReader(io.StringIO(raw.decode())):
                value.append(row);self.rows_read+=1
                if self.rows_read%1000==0:self.check()
        else:value=json.loads(raw)
        self.cache[relative]=value;return value
    def metrics(self,candidate_id,update=None,cue=None,filename='metrics.csv'):
        result=[]
        for job in self.matching(candidate_id,'target'):
            payload=job['payload']
            for row in self.load(job,filename) or []:
                u=int(row['update'])
                if (update is None or u==update) and (cue is None or row['cue']==cue):
                    converted=dict(job=job['id'],seed=payload['seed'],task=payload['task']['task_id'],task_sha256=digest(payload['task']),evaluator_identity=payload.get('identity'),update=u,cue=row['cue'])
                    for key in ('ce','accuracy','correct_count','margin','gap'):
                        if key in row:
                            val=float(row[key]);converted[key]=val if math.isfinite(val) else None
                    result.append(converted)
        return result
    def receipt(self):
        return dict(registry_sha256=self.registry_hash,sources=dict(sorted(self.sources.items())),
                    module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    bytes_read=self.bytes,rows_read=self.rows_read,wall_seconds=round(time.monotonic()-self.start,6),
                    cpu_seconds=round(time.process_time()-self.cpu,6),read_only=True,training=False)

def paired_rows(evidence,candidate_id,update=None,cue=None):
    control=evidence.metrics('matched-control',update,cue)
    candidate=evidence.metrics(candidate_id,update,cue)
    def keyed(rows):
        indexed={}
        for r in rows:
            key=(r['seed'],r['task'],r['update'],r['cue'],r['task_sha256'],r['evaluator_identity'])
            if key in indexed:raise ValueError('Ambiguous duplicate paired metric cell')
            indexed[key]=r
        return indexed
    a,b=keyed(candidate),keyed(control);pairs=[]
    initial_a=keyed(evidence.metrics(candidate_id,0,cue));initial_b=keyed(evidence.metrics('matched-control',0,cue))
    missing_initial_candidate=missing_initial_control=0
    for key in sorted(a.keys()&b.keys()):
        row=dict(seed=key[0],task=key[1],update=key[2],cue=key[3],task_sha256=key[4],evaluator_identity=key[5])
        zero_key=(key[0],key[1],0,key[3],key[4],key[5])
        missing_initial_candidate+=int(zero_key not in initial_a);missing_initial_control+=int(zero_key not in initial_b)
        for metric in ('ce','accuracy'):
            av,bv=a[key].get(metric),b[key].get(metric)
            row[metric+'_candidate_minus_DEFAULT']=None if av is None or bv is None else av-bv
            initial_key=(key[0],key[1],0,key[3],key[4],key[5])
            a0,b0=initial_a.get(initial_key,{}).get(metric),initial_b.get(initial_key,{}).get(metric)
            sign=-1 if metric=='ce' else 1
            ag=None if a0 is None or av is None else sign*(av-a0)
            bg=None if b0 is None or bv is None else sign*(bv-b0)
            row[metric+'_gain_candidate']=ag;row[metric+'_gain_DEFAULT']=bg
            row[metric+'_gain_candidate_minus_DEFAULT']=None if ag is None or bg is None else ag-bg
        pairs.append(row)
    return dict(rows=pairs,candidate_cells=len(a),control_cells=len(b),missing_candidate=len(b.keys()-a.keys()),missing_control=len(a.keys()-b.keys()),missing_initial_candidate=missing_initial_candidate,missing_initial_control=missing_initial_control,sign='candidate minus DEFAULT; negative CE favors candidate')

def competence(e,candidate_id):
    rows=[]
    for job in e.matching(candidate_id,'competence'):
        saved=e.load(job,'competence.json')
        if saved:
            rows.append(dict(job=job['id'],seed=job['payload']['seed'],prior_sha=job['payload'].get('prior_sha'),
                             rows=saved['rows'],all_practiced_contexts_useful=saved['all_practiced_contexts_useful'],criterion=saved.get('criterion')))
    prior_keys=sorted({(r['seed'],r['prior_sha']) for r in rows},key=str)
    config=e.config(candidate_id)
    shared=all(config[k]==DEFAULT[k] for k in ('model','prior'))
    target_only=shared and config['target']!=DEFAULT['target']
    return dict(rows=rows,unique_prior_identities=[dict(seed=s,sha256=h) for s,h in prior_keys],
                target_only_change=target_only,competence_shared_with_DEFAULT=shared,competence_invariant_to_target_only_change=target_only,
                available=bool(rows),interpretation='Shared exact prior evidence is not an independent competence replicate')

def bias_controls(e,candidate_id,update,cue):
    static=e.metrics(candidate_id,update,cue,'static_readout_metrics.csv')
    diagnostics=[]
    for job in e.matching(candidate_id,'target'):
        grouped={}
        for row in e.load(job,'positions.csv') or []:
            if (update is None or int(row['update'])==update) and (cue is None or row['cue']==cue):
                grouped.setdefault((int(row['update']),row['cue']),[]).append(row)
        for (u,c),rows in grouped.items():
            targets=[int(r['target']) for r in rows];pred=[int(r['predicted_class']) for r in rows]
            frequencies=[targets.count(k)/len(targets) for k in range(4)]
            entropy=-sum(p*math.log(p) for p in frequencies if p)
            diagnostics.append(dict(seed=job['payload']['seed'],task=job['payload']['task']['task_id'],update=u,cue=c,
                empirical_constant_predictor_ce_floor=entropy,uniform_four_class_ce=math.log(4),
                target_frequencies=frequencies,predicted_class_frequencies=[pred.count(k)/len(pred) for k in range(4)],
                mean_saved_ce=sum(float(r['ce']) for r in rows)/len(rows)))
    return dict(available=bool(static or diagnostics),static_readout_rows=static,position_diagnostics=diagnostics,
                caveat='Empirical constant-predictor floor is a descriptive target-frequency control, not a trained-model floor or a new scientific gate')

def _request(e,request):
    if not isinstance(request,dict) or set(request)-{'kind','candidate_id','update','cue'}:raise ValueError('Unregistered diagnostic request fields')
    kind=request.get('kind');candidate=request.get('candidate_id')
    if kind not in KINDS:raise ValueError('Unregistered diagnostic kind')
    e.config(candidate);u=request.get('update');c=request.get('cue')
    if u is not None and (type(u) is not int or not 0<=u<=330):raise ValueError('Checkpoint must be integer 0..330')
    if c is not None and c not in CUES:raise ValueError('Unregistered cue')
    if kind=='checkpoint_metrics':data=dict(rows=e.metrics(candidate,u,c))
    elif kind=='paired_gains':data=paired_rows(e,candidate,u,c)
    elif kind=='competence_breakdown':data=competence(e,candidate)
    elif kind=='bias_controls':data=bias_controls(e,candidate,u,c)
    else:
        rows=e.metrics(candidate,u,c);updates=sorted({r['update'] for r in rows})
        selected={0, next((v for v in updates if v>0),0),330}
        data=dict(config=e.config(candidate),completed_target_jobs=len(e.matching(candidate,'target')),
                  checkpoints_available=updates,rows=[r for r in rows if r['update'] in selected],competence=competence(e,candidate))
    return dict(request=request,data=data,**e.receipt())

def execute_requests(root,requests,round_number=None):
    if not isinstance(requests,list) or not 1<=len(requests)<=12:raise ValueError('One to twelve bounded requests required')
    if round_number is not None and (type(round_number) is not int or not 1<=round_number<=300):raise ValueError('Invalid round number')
    e=Evidence(root)
    return [_request(e,r) for r in requests]

def build_evidence_packet(root,history=None):
    e=Evidence(root);summaries=[]
    for candidate in ['matched-control',*list(e.nodes)[-2:]]:
        rows=e.metrics(candidate);updates=sorted({r['update'] for r in rows})
        checkpoints={0,next((u for u in updates if u>0),0),330};grouped={}
        for r in rows:
            if r['update'] in checkpoints:grouped.setdefault((r['update'],r['cue']),[]).append(r)
        table=[]
        for (u,c),rs in sorted(grouped.items()):
            values=[]
            for key in ('ce','accuracy'):
                v=[r[key] for r in rs if r.get(key) is not None]
                values.append(round(statistics.median(v),6) if v else None)
            table.append([u,c,len(rs),*values])
        comp=competence(e,candidate)
        contexts={}
        for job in comp['rows']:
            for r in job['rows']:
                contexts.setdefault(r['context'],[]).append(r)
        ct=[[c,len(rs),[round(min(r['ce'] for r in rs),6),round(max(r['ce'] for r in rs),6)],[min(r['correct_count'] for r in rs),max(r['correct_count'] for r in rs)],sum(bool(r['useful']) for r in rs)] for c,rs in sorted(contexts.items())]
        config=e.config(candidate)
        summaries.append(dict(candidate_id=candidate,config_sha256=digest(config),
            changes_from_DEFAULT={section:{k:v for k,v in entries.items() if v!=DEFAULT[section].get(k)} for section,entries in config.items() if entries!=DEFAULT[section]},
            completed_target_jobs=len(e.matching(candidate,'target')),metrics=table,competence=ct,
            unique_prior_count=len(comp['unique_prior_identities']),target_only_change=comp['target_only_change'],competence_shared_with_DEFAULT=comp['competence_shared_with_DEFAULT'],
            competence_pass_planned=[sum(bool(r['all_practiced_contexts_useful']) for r in comp['rows']),len(comp['rows'])]))
    receipt=e.receipt();sources=receipt.pop('sources')
    receipt.update(all_sources_sha256=digest(sources),sources_count=len(sources),source_sample=dict(list(sources.items())[:1]))
    packet=dict(mode='saved_only',summaries=summaries,
        metric_columns=['update','cue','task_seed_cells','median_ce','median_accuracy'],
        competence_columns=['context','probe_cells','ce_range','correct_count_range','useful_count'],
        competence_criterion='CE<=0.5 AND integer correct>=6/7 after20 ordinary unrelated-task updates; shared priors are not independent replicates',
        allowed_requests=list(KINDS),exact_cells='Request checkpoint_metrics with update and cue; aggregates above omit raw task/seed cells',
        missing='Absent results unassessed; completed jobs only; independent unit is trained seed',receipt=receipt)
    if len(json.dumps(packet).encode())>5000:raise ValueError('Evidence packet exceeds fixed 5000-byte prompt bound')
    return packet


def _aggregate_rows(rows):
    groups={}
    for row in rows:
        if isinstance(row,dict):groups.setdefault((str(row.get('seed','unknown')),str(row.get('cue','all'))),[]).append(row)
    summaries=[]
    for (seed,cue),group in sorted(groups.items()):
        values={}
        keys=sorted(set().union(*(r.keys() for r in group))-{'seed','task','update','correct_count'})
        for key in keys:
            numbers=[r[key] for r in group if type(r.get(key)) in (int,float) and math.isfinite(r[key])]
            if numbers:values[key]=statistics.median(numbers)
        updates=[r['update'] for r in group if type(r.get('update')) is int]
        summaries.append(dict(seed=seed,cue=cue,cells=len(group),update_range=[min(updates),max(updates)] if updates else None,medians=values))
    return summaries


def compact_responses(root,responses,round_number=None,max_chars=6000):
    """Persist full exact responses, then return an explicitly partial prompt view.

    Focused numeric cells remain exact when the entire batch fits. Otherwise
    per-seed/cue medians replace rows, then references alone if still oversized.
    Full files are exclusive content-addressed JSON and never overwrite evidence.
    """
    if not isinstance(responses,list) or not 1<=len(responses)<=12:raise ValueError('One to twelve responses required')
    if type(max_chars) is not int or not 1000<=max_chars<=6000:raise ValueError('Compact batch budget must be 1000..6000 chars')
    if round_number is not None and (type(round_number) is not int or not 1<=round_number<=300):raise ValueError('Invalid diagnostic round')
    e=Evidence(root);views=[]
    import os
    for response in responses:
        if not isinstance(response,dict) or 'request' not in response or 'data' not in response:raise ValueError('Malformed diagnostic response')
        raw=(json.dumps(response,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        checksum=hashlib.sha256(raw).hexdigest()
        rel='diagnostics/'+('round%02d'%round_number if round_number else 'standalone')+'/'+checksum+'.json'
        path=e.path(rel);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        try:
            with path.open('xb') as stream:
                os.chmod(path,0o600);stream.write(raw);stream.flush();os.fsync(stream.fileno())
        except FileExistsError:
            if path.read_bytes()!=raw:raise ValueError('Diagnostic content-addressed artifact changed')
        sources=response.get('sources',{})
        views.append(dict(request=response['request'],data=response['data'],
            full_result=dict(path=rel,sha256=checksum),raw_rows_omitted=False,
            provenance=dict(source_count=len(sources),sources_sha256=digest(sources),source_sample=dict(list(sources.items())[:1]))))
    def size():return len(json.dumps(views,allow_nan=False))
    if size()<=max_chars:return views
    for view in views:
        data=view['data'];summary={k:v for k,v in data.items() if not isinstance(v,(list,dict))}
        for key,value in data.items():
            if isinstance(value,list):
                summary[key+'_total']=len(value)
                grouped=_aggregate_rows(value)
                if grouped:summary[key+'_per_seed_cue_medians']=grouped
        view['data']=summary;view['raw_rows_omitted']=True
        view['omission']='Raw rows and nested records omitted; medians may aggregate multiple updates. Request one update/cue for exact cells; full artifact retains every value.'
    if size()<=max_chars:return views
    # Retain focused cells for as many responses as fit, without falsely claiming
    # that referenced rows were included in the delivered prompt.
    for view in sorted(views,key=lambda v:len(json.dumps(v['data'])),reverse=True):
        view['data']=dict(status='full_exact_result_saved',numeric_view='omitted_for_batch_bound')
        view.pop('provenance',None)
        view['omission']='All numeric rows omitted from prompt; see full_result.'
        if size()<=max_chars:return views
    raise ValueError('Diagnostic reference batch exceeds prompt budget')


def compact_response(root,response,round_number=None,max_chars=6000):
    return compact_responses(root,[response],round_number,max_chars)[0]
