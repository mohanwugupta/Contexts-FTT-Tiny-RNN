"""Complete saved-data computations. No model construction, training or SQL writes."""
import json
import math
import pickle
from collections import defaultdict, Counter
from pathlib import Path
from research_search.common import sha
from experiments.cloud_open_research_v1.contract import score_predictions, digest
from experiments.srn_human_matched_v1.protocol import SEQUENCE
from . import api

VERSION='saved-analysis-tools-v3'
LIMITS='Saved probability arithmetic is not independently instrumented training, causal switching evidence, independent representations or a human RT fit. Missing coverage remains unknown.'


def mean(values):
    v=list(values)
    return sum(v)/len(v) if v and all(type(x) in (int,float) and math.isfinite(x) for x in v) else None


def artifact(root,jid,name):
    job=api.job(root,jid)  # Existing job, SQLite mode=ro.
    if job['status'] not in ['completed','failed']:raise ValueError('Select a completed or failed saved job')
    folder,manifest=api.source_identity(root,jid)
    folder=folder.resolve();path=folder/name
    if name not in manifest or path.is_symlink() or not path.resolve().is_relative_to(folder) or not path.is_file():
        raise ValueError('Unavailable published artifact: '+name)
    if sha(path)!=manifest[name]:raise ValueError('Artifact hash mismatch: '+name)
    return path,dict(job_id=jid,artifact=name,sha256=manifest[name],manifest_sha256=sha(folder.parent/'ARTIFACTS.json'))


def load(root,jid,name):
    if Path(name).suffix.lower()!='.json':raise ValueError('JSON artifact required')
    p,source=artifact(root,jid,name)
    return json.loads(p.read_text()),source


def compare_values(a,b):
    out=dict(equal=True,numeric_pairs=0,max_abs_difference=None,mismatch_count=0,nonfinite_values=0,first_mismatch=None)
    def mismatch(path,reason):
        out['equal']=False;out['mismatch_count']+=1
        if out['first_mismatch'] is None:out['first_mismatch']=dict(path=path,reason=reason)
    def walk(x,y,path):
        if type(x) in (int,float) and type(y) in (int,float):
            out['numeric_pairs']+=1
            if not math.isfinite(x) or not math.isfinite(y):
                out['nonfinite_values']+=1;mismatch(path,'nonfinite');return
            delta=abs(x-y);out['max_abs_difference']=max(out['max_abs_difference'] or 0,delta)
            if x!=y:mismatch(path,'numeric_difference')
        elif isinstance(x,dict) and isinstance(y,dict):
            for k in sorted(set(x)|set(y)):
                if k not in x or k not in y:mismatch(path+[k],'missing_key')
                else:walk(x[k],y[k],path+[k])
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y):mismatch(path,'length_difference')
            for i,(xx,yy) in enumerate(zip(x,y)):walk(xx,yy,path+[i])
        elif type(x)!=type(y) or x!=y:mismatch(path,'value_or_type_difference')
    walk(a,b,[]);return out


def config_identity(t):
    from experiments.cloud_open_research_v1.trial_identity import identity
    return identity(t)


def keyed(items,keys):
    out=defaultdict(list);missing=[]
    for i,t in enumerate(items):
        values=[config_identity(t) if k=='configuration' else t.get(k) for k in keys]
        if any(v is None for v in values):missing.append(i)
        else:out[json.dumps(values,sort_keys=True)].append(t)
    return out,missing


def tensor_values(value):
    """Extract tensors only; optimizer scalars/metadata are not model parameters."""
    import torch
    tensors={}
    def walk(v,path):
        if torch.is_tensor(v):tensors['/'.join(path)]=dict(shape=list(v.shape),dtype=str(v.dtype),values=v.detach().cpu().tolist())
        elif isinstance(v,dict):
            for k,x in v.items():walk(x,path+[str(k)])
        elif isinstance(v,(list,tuple)):
            for i,x in enumerate(v):walk(x,path+[str(i)])
    walk(value,[]);return tensors


def checkpoint_compare(root,left_job,right_job,left,right):
    names=[left.get('checkpoint'),right.get('checkpoint')]
    if not all(isinstance(x,str) for x in names):return dict(available=False,reason='No per-trial checkpoint reference on both sides')
    try:import torch
    except ImportError:return dict(available=False,reason='Safe tensor reader unavailable')
    sources=[];values=[]
    try:
        for jid,name in zip([left_job,right_job],names):
            path,source=artifact(root,jid,name);sources.append(source)
            if path.suffix not in ['.pt','.pth']:raise ValueError('Unsupported checkpoint format')
            values.append(tensor_values(torch.load(path,map_location='cpu',weights_only=True)))
        if not all(values):return dict(available=False,reason='No safely readable tensors on both sides',sources=sources)
        return dict(available=True,comparison=compare_values(*values),sources=sources,
                    scope='All safely loaded checkpoint tensors, including buffers/optimizer tensors if present; no model instantiated')
    except (ValueError,RuntimeError,TypeError,OSError,EOFError,pickle.UnpicklingError) as e:
        return dict(available=False,reason=type(e).__name__+': safe tensor read unavailable',sources=sources)


def saved_compare(root,left_job,right_job,keys=None,checkpoints=False):
    keys=keys or ['configuration','seed','condition']
    if not isinstance(keys,list) or not keys or any(not isinstance(k,str) or not k for k in keys):raise ValueError('Explicit nonempty identity keys required')
    a,sa=load(root,left_job,'human_sequence_trace.json');b,sb=load(root,right_job,'human_sequence_trace.json')
    left,lmissing=keyed(a.get('trials',[]),keys);right,rmissing=keyed(b.get('trials',[]),keys)
    rows=[];ambiguous=[]
    for key in sorted(set(left)&set(right)):
        if len(left[key])!=1 or len(right[key])!=1:ambiguous.append(key);continue
        x,y=left[key][0],right[key][0];checks={}
        for field,coords,payload in [('sequences',['block','sequence','context'],['probabilities']),('block_probes',['block','when'],['A','B'])]:
            xx,xm=keyed(x.get(field,[]),coords);yy,ym=keyed(y.get(field,[]),coords)
            comparisons=[]
            for k in sorted(set(xx)&set(yy)):
                if len(xx[k])!=1 or len(yy[k])!=1:continue
                comparisons.append(dict(coordinate=json.loads(k),**compare_values({n:xx[k][0].get(n) for n in payload},{n:yy[k][0].get(n) for n in payload})))
            duplicate=[k for k in set(xx)|set(yy) if len(xx.get(k,[]))>1 or len(yy.get(k,[]))>1]
            missing_payload=sum(any(v.get(n) is None for n in payload) for v in x.get(field,[])+y.get(field,[]))
            invalid_probability_rows=0
            for v in x.get(field,[])+y.get(field,[]):
                try:
                    for n in payload:score_predictions(v.get(n,[]),SEQUENCE[1:])
                except (ValueError,KeyError,TypeError,IndexError,OverflowError):invalid_probability_rows+=1
            expected_rows=100 if field=='sequences' else 20
            expected_coords={(b,s) for b in range(1,11) for s in (range(1,11) if field=='sequences' else ['before','after'])}
            present_coords={tuple(json.loads(k)[:2]) for k in xx}
            complete=len(xx)==expected_rows and len(yy)==expected_rows and present_coords==expected_coords and not(xm or ym or duplicate or set(xx)^set(yy) or missing_payload or invalid_probability_rows)
            checks[field]=dict(complete=complete,equal=all(z['equal'] for z in comparisons) if complete else None,
                expected_rows=expected_rows,matched_rows=len(comparisons),left_rows=len(x.get(field,[])),right_rows=len(y.get(field,[])),
                missing_left=sorted(set(yy)-set(xx)),missing_right=sorted(set(xx)-set(yy)),ambiguous_coordinates=sorted(duplicate),
                missing_coordinate_rows=len(xm)+len(ym),missing_payload_rows=missing_payload,invalid_probability_rows=invalid_probability_rows,rows=comparisons)
        init=[x.get('initial_parameter_sha256'),y.get('initial_parameter_sha256')]
        rows.append(dict(key=json.loads(key),left_trial=x.get('trial_id'),right_trial=y.get('trial_id'),
            initialization_equal=init[0]==init[1] if all(init) else None,checks=checks,
            checkpoint=checkpoint_compare(root,left_job,right_job,x,y) if checkpoints else dict(available=None,reason='Not requested')))
    all_dups=sorted(k for k in set(left)|set(right) if len(left.get(k,[]))>1 or len(right.get(k,[]))>1)
    complete=bool(rows) and not(lmissing or rmissing or all_dups or set(left)^set(right)) and all(all(z['complete'] for z in row['checks'].values()) for row in rows)
    return dict(version=VERSION,operation='saved-compare',sources=[sa,sb],keys=keys,rows=rows,
        coverage=dict(complete=complete,matched_trials=len(rows),left_trials=len(a.get('trials',[])),right_trials=len(b.get('trials',[])),
            missing_key_rows_left=lmissing,missing_key_rows_right=rmissing,ambiguous_keys=all_dups,
            unmatched_left=sorted(set(left)-set(right)),unmatched_right=sorted(set(right)-set(left))),
        primary_probabilities_equal=all(all(z['equal'] for z in row['checks'].values()) and row['initialization_equal'] is True for row in rows) if complete else None,
        limits=LIMITS+' Matching keys do not verify that all configuration fields or optimizer histories are equivalent. No serialization hash implies tensor equality.')


def summarize_behavior(trials,metadata):
    rows=[]
    for t in trials:
        meta=metadata.get(t['trial_id'],{});blocks=[];phases=[]
        for block in range(1,11):
            seq=[x for x in t['analyzed_sequences'] if x['block']==block]
            valid=len(seq)==9 and {x['sequence'] for x in seq}==set(range(2,11))
            blocks.append(dict(block=block,rows=len(seq),complete=valid,mean_CE=mean(x['loss'] for x in seq) if valid else None))
        for label,lo,hi in [('early',2,4),('middle',5,7),('late',8,10)]:
            bounds=[x for x in t['boundaries'] if lo<=x['block']<=hi]
            gains=[x for x in t['block_learning'] if lo<=x['block']<=hi and x['active_context'] in ['A','B']]
            active=[x['gains'][x['active_context']] for x in gains]
            inactive=[x['gains']['B' if x['active_context']=='A' else 'A'] for x in gains]
            phases.append(dict(phase=label,blocks=[lo,hi],boundary_rows=len(bounds),expected_boundary_rows=3,
                mean_absolute_boundary=mean(abs(x['signed']) for x in bounds),mean_signed_boundary=mean(x['signed'] for x in bounds),
                boundary_complete=len(bounds)==3,gain_complete=len(gains)==3,gain_rows=len(gains),active_gain=mean(active),inactive_gain=mean(inactive),
                active_minus_inactive=mean(a-b for a,b in zip(active,inactive)),
                starting_A_loss=mean(x['loss_before']['A'] for x in gains),starting_B_loss=mean(x['loss_before']['B'] for x in gains),
                active_deterioration_count=sum(x<0 for x in active),selectivity_reversal_count=sum(a<b for a,b in zip(active,inactive))))
        exposures=Counter();exposure_rows=[]
        for x in sorted(t['analyzed_sequences'],key=lambda x:(x['block'],x['sequence'])):
            exposures[x['context']]+=1
            exposure_rows.append(dict(context=x['context'],primary_scored_exposure=exposures[x['context']],block=x['block'],sequence=x['sequence'],CE=x['loss']))
        rows.append(dict(trial_id=t['trial_id'],seed=t.get('seed'),condition=t.get('condition'),configuration=config_identity(meta),
            initial_parameter_sha256=t.get('initial_parameter_sha256'),schedule_complete=t['schedule_complete'],blocks=blocks,phases=phases,
            exposure_trajectory=exposure_rows,block_learning=t['block_learning'],errors=t.get('errors',[]),probe_errors=t.get('probe_errors',[])))
    for row in rows:
        candidates=[x for x in rows if x['seed']==row['seed'] and x['configuration']==row['configuration'] and x['condition'] in ['A_only','B_only','NoContext']]
        row['matched_controls']=[]
        for condition in ['A_only','B_only','NoContext']:
            c=[x for x in candidates if x['condition']==condition]
            if row['configuration'] is None or row['seed'] is None or len(c)!=1:
                row['matched_controls'].append(dict(condition=condition,status='missing_or_ambiguous',candidate_count=len(c)));continue
            control=c[0];pairs=[]
            for a,b in zip(row['phases'],control['phases']):
                ok=a['boundary_complete'] and b['boundary_complete']
                pairs.append(dict(phase=a['phase'],absolute_boundary_difference=a['mean_absolute_boundary']-b['mean_absolute_boundary'] if ok else None))
            init=row['initial_parameter_sha256'] and control['initial_parameter_sha256']
            initialized_equal=row['initial_parameter_sha256']==control['initial_parameter_sha256'] if init else None
            exposure_compare=[]
            if condition in ['A_only','B_only']:
                context=condition[0]
                aa=[x for x in row['exposure_trajectory'] if x['context']==context];bb=[x for x in control['exposure_trajectory'] if x['context']==context]
                exposure_compare=[dict(primary_scored_exposure=a['primary_scored_exposure'],CE_difference=a['CE']-b['CE']) for a,b in zip(aa,bb)]
            row['matched_controls'].append(dict(condition=condition,status='available',trial_id=control['trial_id'],initialization_equal=initialized_equal,
                comparison_valid=initialized_equal is True and row['schedule_complete'] and control['schedule_complete'],
                phases=pairs,exposure_matched_differences=exposure_compare))
    return dict(trials=rows,coverage=dict(trials=len(rows),complete_schedules=sum(r['schedule_complete'] for r in rows)),
        primary_metric='mean(abs(incoming seq2 CE - previous seq10 CE)); abs before averaging',
        exposure_definition='Cumulative context-specific scored seq2–10 exposures; seq1 omitted from score but still trained. NoContext has its own label.',limits=LIMITS)


def behavior_summary(root,jid,comparison=None):
    trace,source=load(root,jid,'human_sequence_trace.json')
    # Existing host scoring verifies pinned protocol and recomputes every CE.
    data=api.observations(root,jid)
    metadata={t['trial_id']:t for t in trace.get('trials',[]) if isinstance(t,dict) and 'trial_id' in t}
    from .comparisons import specification,boundary_comparison
    comparison=specification(comparison)
    matched=boundary_comparison(data['trials'],metadata,comparison) if comparison else None
    summary=summarize_behavior(data['trials'],metadata)
    if matched is not None:summary['coverage'].update(answer_complete=matched['complete'],complete=matched['complete'],expected_cells=matched['expected_cells'],matched_cells=matched['matched_cells'])
    return dict(comparison=comparison,question_answer=matched,version=VERSION,operation='behavior-summary',sources=[source],protocol_sha256=data.get('protocol_sha256'),protocol_pin_verified=data.get('protocol_pin_verified'),audit_errors=data.get('errors',[]),**summary)


def walk(value,path=(),ancestors=()):
    yield list(path),value,ancestors
    if isinstance(value,dict):
        for k,v in value.items():yield from walk(v,path+(k,),ancestors+(value,))
    elif isinstance(value,list):
        for i,v in enumerate(value):yield from walk(v,path+(i,),ancestors)


def locate_values(value,field):
    matches=[]
    for path,v,_ in walk(value):
        if path and isinstance(path[-1],str) and field.lower() in path[-1].lower():
            match=dict(path=path,type=type(v).__name__,size=len(v) if isinstance(v,(dict,list,str)) else None,
                keys=list(v) if isinstance(v,dict) else None,measurement_or_reference='reference' if any(x in path[-1].lower() for x in ['source','path','pointer','reference']) else 'content')
            if not isinstance(v,(dict,list)):match['sample']=str(v)[:160]
            matches.append(match)
    return matches


def evidence_locate(root,jid,field):
    if api.job(root,jid)['status'] not in ['completed','failed']:raise ValueError('Select a completed or failed saved job')
    if not isinstance(field,str) or not field:raise ValueError('Nonempty field search required')
    _,manifest=api.source_identity(root,jid);matches=[];sources=[]
    for name in sorted(manifest):
        if not name.lower().endswith('.json'):continue
        value,source=load(root,jid,name);sources.append(source)
        matches.extend(dict(artifact=name,**x) for x in locate_values(value,field))
    return dict(version=VERSION,operation='evidence-locate',sources=sources,matches=matches,
        coverage=dict(json_artifacts_scanned=len(sources),matches=len(matches),complete=True),
        limits='Searches published JSON artifact fields only. Never follows strings as paths. Type/key presence is not proof of valid measurement.')


def tensor_l2(value):
    numbers=[]
    for _,v,_ in walk(value):
        if type(v) in [int,float]:numbers.append(v)
    if not numbers or not all(math.isfinite(v) for v in numbers):return None
    return math.sqrt(sum(v*v for v in numbers))


def summarize_assays(data):
    rows=[];objects=0;unavailable=[]
    for path,assay,ancestors in walk(data):
        if not path or path[-1]!='update_assay':continue
        objects+=1;parent=ancestors[-1] if ancestors else {};identity={k:parent.get(k) for k in ['trial_id','block','when','seed','condition','config_index']}
        if not isinstance(assay,dict) or not isinstance(assay.get('branches'),dict):
            unavailable.append(dict(path=path,identity=identity,reason=assay));continue
        branches=assay['branches'];expected=['raw_A','raw_B','equal_norm_A','equal_norm_B']
        for name,b in branches.items():
            if not isinstance(b,dict):unavailable.append(dict(path=path+['branches',name],reason='Branch not an object'));continue
            gains=b.get('signed_ce_gains',b.get('gains',{}));recomputed={};error=None
            before=b.get('before_probabilities',assay.get('starting_probabilities'));after=b.get('after_probabilities')
            if isinstance(before,dict) and isinstance(after,dict):
                try:recomputed={c:score_predictions(before[c],SEQUENCE[1:])['ce']-score_predictions(after[c],SEQUENCE[1:])['ce'] for c in ['A','B']}
                except (KeyError,ValueError,TypeError,IndexError,OverflowError):error='Saved probabilities invalid/incomplete'
            chosen=recomputed or gains;context=b.get('update_context');other='B' if context=='A' else 'A'
            valid=context in ['A','B'] and all(type(chosen.get(c)) in [int,float] and math.isfinite(chosen[c]) for c in ['A','B'])
            rows.append(dict(identity=identity,path=path+['branches',name],branch=name,update_context=context,
                starting_losses=b.get('starting_losses',assay.get('starting_losses')),reported_signed_gains=gains,recomputed_signed_gains=recomputed or None,
                ce_recomputed=bool(recomputed),probability_error=error,active_minus_other_gain=chosen[context]-chosen[other] if valid else None,
                raw_displacement_norms=assay.get('raw_displacement_norms'),requested_displacement_norm=b.get('requested_displacement_norm'),
                actual_displacement_norm=b.get('actual_displacement_norm'),
                recomputed_actual_displacement_norm=tensor_l2(b.get('named_actual_displacement_tensors')),
                gradient_products=assay.get('gradient_products'),
                first_order_predictions=b.get('first_order_predictions'),missing_expected_branches=[x for x in expected if x not in branches]))
    pairs=[];group=defaultdict(dict)
    for row in rows:group[json.dumps(row['path'][:-2])][row['branch']]=row
    for path,branches in group.items():
        a,b=branches.get('equal_norm_A'),branches.get('equal_norm_B')
        norms=[a.get('actual_displacement_norm') if a else None,b.get('actual_displacement_norm') if b else None]
        pairs.append(dict(path=json.loads(path),actual_norm_difference=abs(norms[0]-norms[1]) if all(type(x) in [int,float] and math.isfinite(x) for x in norms) else None,
            raw_A_selectivity=branches.get('raw_A',{}).get('active_minus_other_gain'),raw_B_selectivity=branches.get('raw_B',{}).get('active_minus_other_gain'),
            equal_norm_A_selectivity=a.get('active_minus_other_gain') if a else None,equal_norm_B_selectivity=b.get('active_minus_other_gain') if b else None))
    return dict(rows=rows,pairs=pairs,unavailable=unavailable,coverage=dict(answer_complete=bool(rows) and not unavailable and all(r['ce_recomputed'] and not r['missing_expected_branches'] for r in rows),assay_objects=objects,branch_rows=len(rows),CE_recomputed_rows=sum(r['ce_recomputed'] for r in rows),unavailable_assays=len(unavailable)),limits=LIMITS+' Reported norms are not independently recomputed unless displacement tensors are separately checked. Gradient products are not measured finite-step effects.')


def summarize_cloned(data,comparison=None):
    """Audit saved cloned updates; reported clone/norm claims stay reported."""
    rows=[];unavailable=[];groups=defaultdict(lambda:defaultdict(list))
    for ri,record in enumerate(data.get('records',[])):
        if not isinstance(record,dict) or not isinstance(record.get('branches'),list):
            unavailable.append(dict(path=['records',ri],reason='Missing branch list'));continue
        for bi,branch in enumerate(record['branches']):
            path=['records',ri,'branches',bi]
            if not isinstance(branch,dict):
                unavailable.append(dict(path=path,reason='Branch not an object'));continue
            gains={};errors=[];differences=[];before_CE={};after_CE={};before_probabilities={}
            for context in ['A','B','NoContext']:
                try:
                    before=branch.get('before_probes',record.get('before_probes',{}))[context]
                    after=branch['after_probes'][context]
                    x=score_predictions(before['probabilities'],SEQUENCE[1:])['ce']
                    y=score_predictions(after['probabilities'],SEQUENCE[1:])['ce']
                    gains[context]=x-y;before_CE[context]=x;after_CE[context]=y;before_probabilities[context]=before['probabilities']
                    for reported,actual in [(before.get('loss'),x),(after.get('loss'),y),(branch.get('signed_loss_gains',{}).get(context),x-y)]:
                        if type(reported) in [int,float] and math.isfinite(reported):differences.append(abs(reported-actual))
                except (KeyError,TypeError,ValueError,IndexError,OverflowError):errors.append(context+': saved probabilities invalid/incomplete')
            complete=not errors;context=branch.get('update_context');other={'A':'B','B':'A'}.get(context)
            ab=all(c in gains for c in ['A','B'])
            chosen=gains if ab else branch.get('signed_loss_gains',{})
            valid=other is not None and all(type(chosen.get(c)) in [int,float] and math.isfinite(chosen[c]) for c in [context,other])
            row=dict(AB_recomputed=ab,before_CE=before_CE,after_CE=after_CE,starting_probability_sha256=digest({c:[[float(x) for x in row] for row in before_probabilities[c]] for c in ['A','B']}) if ab else None,path=path,identity={k:record.get(k) for k in ['trial_id','block','when','configuration','seed','condition']},
                update_context=context,requested_updates=branch.get('requested_updates'),status=branch.get('status'),
                reported_signed_gains=branch.get('signed_loss_gains'),recomputed_signed_gains=gains,
                ce_recomputed=complete,probability_errors=errors,max_reported_CE_discrepancy=max(differences,default=None),
                active_minus_other_gain=chosen[context]-chosen[other] if valid else None,
                selectivity_basis='recomputed' if ab else 'reported_unverified',
                reported_parameter_update_l2=branch.get('parameter_update_l2'),
                reported_complete_optimizer_state_cloned=branch.get('complete_optimizer_state_cloned'),
                reported_initial_hash_matches_primary=branch.get('initial_hash_matches_primary'),
                reported_primary_parameter_hash_preserved=record.get('primary_parameter_hash_preserved'))
            rows.append(row);groups[(ri,json.dumps(branch.get('requested_updates'),sort_keys=True))][context].append(row)
    from .comparisons import cloned_pairs,specification
    pairs,coverage=cloned_pairs(rows,data,comparison)
    coverage.update(assay_objects=1,branch_rows=len(rows),CE_recomputed_rows=sum(r['ce_recomputed'] for r in rows),unavailable_assays=len(unavailable))
    return dict(rows=rows,pairs=pairs,unavailable=unavailable,comparison=specification(comparison),
        availability={k:data.get(k) for k in ['status','unavailable_reason','settings']},coverage=coverage,
        limits=LIMITS+' Clone integrity and update norms are program-reported. Legacy selectivity aliases mean fixed_update, not fixed_probe.')


def assay_summary(root,jid,comparison=None):
    from .comparisons import specification
    comparison=specification(comparison)
    _,manifest=api.source_identity(root,jid);sources=[];rows=[];pairs=[];unavailable=[];availability=[];gaps=[];objects=0;measurements=[]
    for name in sorted(manifest):
        if not name.lower().endswith('.json'):continue
        try:data,source=load(root,jid,name)
        except json.JSONDecodeError:
            gaps.append(dict(artifact=name,reason='Malformed published JSON'));continue
        sources.append(source);recognized=False
        if isinstance(data,dict) and isinstance(data.get('records'),list) and ('assay' in name.lower() or 'branch_checkpoint_files' in data):
            if comparison and comparison['filters'] and 'human_sequence_trace.json' in manifest:
                trace,trace_source=load(root,jid,'human_sequence_trace.json')
                meta={t['trial_id']:t for t in trace.get('trials',[]) if isinstance(t,dict) and 'trial_id' in t}
                for record in data['records']:
                    for key in ['seed','condition','configuration']:
                        if key not in record:record[key]=meta.get(record.get('trial_id'),{}).get(key)
            result=summarize_cloned(data,comparison);recognized=True
        else:
            result=summarize_assays(data);recognized=result['coverage']['assay_objects']>0
        if not recognized:
            if 'assay' in name.lower():gaps.append(dict(artifact=name,reason='Unrecognized assay schema'))
            continue
        measurements.append(result['coverage'])
        objects+=result['coverage']['assay_objects']
        for field,target in [('rows',rows),('pairs',pairs),('unavailable',unavailable)]:target.extend(dict(artifact=name,**r) for r in result[field])
        if 'availability' in result:availability.append(dict(artifact=name,**result['availability']))
    matched=sum(c.get('matched_cells',0) for c in measurements)
    answer_complete=bool(measurements) and not gaps and all(c.get('answer_complete',False) for c in measurements) and (comparison is None or matched==comparison['expected_cells'])
    return dict(comparison=comparison,version=VERSION,operation='assay-summary',sources=sources,rows=rows,pairs=pairs,unavailable=unavailable,
        availability=availability,coverage_gaps=gaps,
        coverage=dict(assay_objects=objects,branch_rows=len(rows),CE_recomputed_rows=sum(r['ce_recomputed'] for r in rows),
            unavailable_assays=len(unavailable),json_artifacts_scanned=len(sources),discovery_complete=not gaps,answer_complete=answer_complete,complete=answer_complete,matched_cells=matched,expected_cells=comparison['expected_cells'] if comparison else None,measurement_coverage=measurements),
        limits=LIMITS+' Reported cloning and norm claims are not independently verified. Exact artifact names and JSON paths are retained.')


def execute(root,operation,payload):
    if operation=='saved-compare':result=saved_compare(root,payload['left_job'],payload['right_job'],payload.get('keys'),payload.get('checkpoints',False))
    elif operation=='behavior-query':
        from .behavior_query import execute as behavior_query
        result=behavior_query(root,payload)
    elif operation=='behavior-summary':result=behavior_summary(root,payload['job_id'],payload.get('comparison'))
    elif operation=='assay-summary':result=assay_summary(root,payload['job_id'],payload.get('comparison'))
    elif operation=='evidence-locate':result=evidence_locate(root,payload['job_id'],payload['field'])
    else:raise ValueError('Unknown saved-analysis operation')
    invalid=[]
    def clean(value,path=()):
        if isinstance(value,float) and not math.isfinite(value):invalid.append(list(path));return None
        if isinstance(value,dict):return {k:clean(v,path+(k,)) for k,v in value.items()}
        if isinstance(value,list):return [clean(v,path+(i,)) for i,v in enumerate(value)]
        return value
    result=clean(result);result['nonfinite_output_fields']=invalid
    from experiments.srn_human_matched_v1 import protocol
    from experiments.cloud_open_research_v1 import contract
    from experiments.cloud_open_research_v1 import trial_identity
    from . import behavior_query,comparisons
    result['computation_source_hashes']={Path(x).name:sha(Path(x)) for x in [__file__,api.__file__,protocol.__file__,contract.__file__,trial_identity.__file__,behavior_query.__file__,comparisons.__file__]}
    return result


def behavior_overview(trials):
    """Traverse every trial; report descriptive groups without treating cells as labs."""
    groups=defaultdict(list)
    for row in trials:
        groups[json.dumps([row['configuration'],row['condition']],sort_keys=True)].append(row)
    def stats(values):
        values=list(values);valid=[x for x in values if type(x) in (int,float) and math.isfinite(x)]
        return dict(mean=mean(valid),min=min(valid) if valid else None,max=max(valid) if valid else None,
            available=len(valid),missing=len(values)-len(valid))
    overview=[]
    for key,rows in sorted(groups.items()):
        config,condition=json.loads(key);phases=[]
        for label in ['early','middle','late']:
            values=[p for r in rows for p in r['phases'] if p['phase']==label]
            phases.append(dict(phase=label,observed_trials=len(values),expected_trials=len(rows),
                incomplete_boundary_trials=sum(not p['boundary_complete'] for p in values),
                incomplete_gain_trials=sum(not p['gain_complete'] for p in values),
                active_deterioration_count=sum(p['active_deterioration_count'] for p in values),
                selectivity_reversal_count=sum(p['selectivity_reversal_count'] for p in values),
                **{k:stats(p[k] for p in values) for k in ['mean_absolute_boundary','mean_signed_boundary','active_gain','inactive_gain','active_minus_inactive']}))
        overview.append(dict(configuration=config,condition=condition,trials=len(rows),seeds=sorted({r['seed'] for r in rows},key=str),
            incomplete_schedules=sum(not r['schedule_complete'] for r in rows),phases=phases))
    return overview


def compact(result):
    """Small computed summaries, never an abbreviated computational traversal."""
    operation=result['operation'];summary={}
    if operation=='saved-compare':
        rows=[]
        for r in result['rows']:
            checks={}
            for name,c in r['checks'].items():
                checks[name]=dict(complete=c['complete'],equal=c['equal'],matched_rows=c['matched_rows'],
                    mismatch_count=sum(x['mismatch_count'] for x in c['rows']),
                    max_abs_difference=max((x['max_abs_difference'] for x in c['rows'] if x['max_abs_difference'] is not None),default=None),
                    first_mismatch=next((x for x in c['rows'] if not x['equal']),None))
            rows.append(dict(key=r['key'],initialization_equal=r['initialization_equal'],checks=checks,
                checkpoint_available=r['checkpoint']['available'],checkpoint_comparison=r['checkpoint'].get('comparison')))
        summary['unequal_trial_count']=sum(any(c['equal'] is False for c in r['checks'].values()) for r in result['rows'])
    elif operation=='behavior-query':
        from .behavior_query import compact as compact_query
        return compact_query(result)
    elif operation=='behavior-summary':
        summary['question_answer']=({k:v for k,v in result['question_answer'].items() if k not in ['rows','issues']} if result.get('question_answer') else None)
        if result.get('question_answer'):summary['comparison_issue_count']=len(result['question_answer']['issues'])
        summary['phase_columns']=['phase','observed_trials','expected_trials','incomplete_boundary_trials','incomplete_gain_trials','active_deterioration_count','selectivity_reversal_count','mean_absolute_boundary','mean_signed_boundary','active_gain','inactive_gain','active_minus_inactive']
        summary['stat_columns']=['mean','min','max','available','missing']
        summary['display_precision']='Six significant digits in overview only; full precision in retained export. Phase windows are early blocks2–4, middle5–7, late8–10.'
        groups=behavior_overview(result['trials'])
        def display(value):
            if isinstance(value,dict):return [display(value[c]) for c in summary['stat_columns']]
            return float(format(value,'.6g')) if isinstance(value,float) else value
        for group in groups:
            group['phases']=[[display(phase[k]) for k in summary['phase_columns']] for phase in group['phases']]
        summary['all_groups']=groups
        summary['overview_complete']=True
        summary['overview_scope']='All observed configuration/condition groups; per-phase descriptive means/ranges across available trials, with missing counts. Not independent labs or proof of expected-cell coverage. Full trial/control rows and comparison issues remain in retained export.'
        rows=[{k:r[k] for k in ['trial_id','seed','condition','configuration','schedule_complete','blocks','phases']} for r in result['trials']]
    elif operation=='assay-summary':
        rows=result['pairs'];summary['comparison']=result.get('comparison');summary['unavailable_count']=len(result['unavailable'])
    else:rows=result['matches']
    return dict(version=VERSION,operation=operation,coverage=result.get('coverage'),sources=result.get('sources'),
        primary_probabilities_equal=result.get('primary_probabilities_equal'),summary=summary,summary_rows=len(rows),
        preview=rows[:4],preview_complete=len(rows)<=4,limits=result.get('limits'),
        notice='Full computation and JSON export complete. Preview is a subset of computed summaries, not a subset of computation; select retained result fields for further comparisons.')


def export_result(root,result,out):
    import csv,io
    folder=api.output_directory(out,[root]);exports={'json':api.export(folder/(result['operation']+'.json'),result)}
    for name in ['rows','trials','pairs','unavailable','matches']:
        rows=result.get(name)
        if not isinstance(rows,list) or not rows:continue
        columns=sorted({k for r in rows for k in r})
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,separators=(',',':'),allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
        path=folder/(result['operation']+'-'+name+'.csv');payload=stream.getvalue().encode()
        if path.exists() and path.read_bytes()!=payload:raise ValueError('Existing derived CSV differs; select a new output directory')
        path.write_bytes(payload);exports[name+'_csv']=dict(path=str(path),sha256=sha(path),rows=len(rows))
    return exports
