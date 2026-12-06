"""Explicit saved-data comparisons. No model evaluation or scientific verdicts."""
import copy,math,json
from collections import defaultdict
from experiments.cloud_open_research_v1.contract import digest

VERSION='comparison-v1'
SEMANTICS={'fixed_probe':('update_context','probe_context'), 'fixed_update':('probe_context','update_context'),
           'absolute_boundary_controls':('condition','seed_configuration_block')}

def specification(value=None):
    if value is None:return None
    if not isinstance(value,dict) or value.get('version')!=VERSION:raise ValueError('Explicit comparison-v1 object required')
    required={'version','metric','varies','held_fixed','match_keys','filters','windows','expected_cells'}
    if set(value)!=required:raise ValueError('Comparison fields must be '+str(sorted(required)))
    metric=value['metric']
    if not isinstance(metric,str) or not metric:raise ValueError('Named comparison metric required')
    if metric in SEMANTICS:
        varies,fixed=SEMANTICS[metric]
        if value['varies']!=varies or value['held_fixed']!=fixed:raise ValueError('varies/held_fixed do not describe '+metric)
        keys=['record','requested_updates'] if metric.startswith('fixed_') else ['seed','configuration','block']
        if value['match_keys']!=keys:raise ValueError('Matching keys must explicitly identify '+str(keys))
    elif not all(isinstance(value[k],str) and value[k] for k in ['varies','held_fixed']) or not isinstance(value['match_keys'],list) or not value['match_keys'] or any(not isinstance(k,str) or not k for k in value['match_keys']):
        raise ValueError('Custom comparison requires explicit variables and matching keys; computations remain unsupported until a tool implements them')
    if type(value['expected_cells']) is not int or value['expected_cells']<0:raise ValueError('Nonnegative expected comparison-cell count required')
    if not isinstance(value['filters'],dict) or set(value['filters'])-{'trial_id','block','when','configuration','seed','condition'}:raise ValueError('Unsupported comparison filters')
    if not isinstance(value['windows'],dict):raise ValueError('Named windows required')
    for window in value['windows'].values():
        if not isinstance(window,list) or len(window)!=2 or any(type(x) is not int for x in window) or not 1<=window[0]<=window[1]<=10:raise ValueError('Window must name inclusive block bounds1..10')
    return copy.deepcopy(value)

def identity(value):return digest(value) if value is not None else None

def selected(row,spec):
    return not spec or all(row.get(k) in (v if isinstance(v,list) else [v]) for k,v in spec['filters'].items())

def cloned_pairs(rows,data,comparison=None):
    spec=specification(comparison)
    if spec and not spec['metric'].startswith('fixed_'):raise ValueError('Assay comparison must specify fixed_probe or fixed_update')
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if selected(row['identity'],spec):groups[(row['path'][1],json.dumps(row['requested_updates'],sort_keys=True))][row['update_context']].append(row)
    pairs=[]
    for (ri,horizon),contexts in groups.items():
        a=contexts['A'][0] if len(contexts['A'])==1 else None;b=contexts['B'][0] if len(contexts['B'])==1 else None
        missing=[c for c in ['A','B'] if not contexts[c]];dups=[c for c,v in contexts.items() if len(v)>1]
        valid=bool(a and b and a.get('AB_recomputed') and b.get('AB_recomputed'))
        equal=None
        if valid:equal=a['starting_probability_sha256']==b['starting_probability_sha256']
        gains={c:contexts[c][0]['recomputed_signed_gains'] if len(contexts[c])==1 else None for c in ['A','B']}
        within={c:contexts[c][0]['active_minus_other_gain'] if len(contexts[c])==1 else None for c in ['A','B']}
        across={'A':gains['A']['A']-gains['B']['A'],'B':gains['B']['B']-gains['A']['B']} if valid and equal else {'A':None,'B':None}
        issues=missing+dups+(['missing recomputed probabilities'] if not valid else [])+(['unequal starting predictions'] if equal is False else [])
        pairs.append(dict(path=['records',ri],identity=next(row for values in contexts.values() for row in values)['identity'],requested_updates=json.loads(horizon),
            missing_contexts=missing,duplicate_contexts=dups,starting_probabilities_equal=equal,
            constituent_gains=gains,fixed_probe=across,fixed_probe_basis='probability_recomputed_matched' if valid and equal else 'unavailable',fixed_update=within,fixed_update_basis={c:contexts[c][0]['selectivity_basis'] if len(contexts[c])==1 else 'unavailable' for c in ['A','B']},matched_answer=valid and equal is True,
            issues=issues,A_selectivity=within['A'],B_selectivity=within['B'],
            legacy_alias_definition='A_selectivity/B_selectivity are fixed_update contrasts, NOT fixed_probe advantages'))
    matched=sum(p['matched_answer'] for p in pairs)*2
    expected=spec['expected_cells'] if spec else len(pairs)*2
    complete=bool(pairs) and matched==expected and all(p['matched_answer'] for p in pairs)
    return pairs,dict(expected_cells=expected,expected_cells_basis='explicit_question' if spec else 'observed_records_only',matched_cells=matched,
        expected_pairs=expected/2,observed_pairs=len(pairs),recomputed_AB_rows=sum(bool(r.get('AB_recomputed')) for r in rows),
        reported_only_rows=sum(not r.get('AB_recomputed',False) for r in rows),starting_state_mismatches=sum(p['starting_probabilities_equal'] is False for p in pairs),
        answer_complete=complete,complete=complete,cell_definition='One A or B contrast per matched snapshot-horizon pair')

def boundary_comparison(trials,metadata,comparison):
    spec=specification(comparison)
    if spec['metric']!='absolute_boundary_controls':raise ValueError('Behavior comparison must specify absolute_boundary_controls')
    rows=[];issues=[];signed=[];windows=defaultdict(list)
    def config(t):
        m=metadata.get(t['trial_id'],{})
        return m.get('configuration',m.get('config_index',m.get('configuration_index')))
    for t in trials:
        ident=dict(trial_id=t['trial_id'],seed=t.get('seed'),condition=t.get('condition'),configuration=config(t))
        if not str(t.get('condition','')).startswith('alternating'):continue
        duplicates=[a for a in trials if a.get('condition')==t.get('condition') and a.get('seed')==t.get('seed') and config(a)==config(t)]
        if len(duplicates)!=1:
            issues.append(dict(trial=t['trial_id'],reason='ambiguous alternating identity'));continue
        for boundary in t['boundaries']:
            block=boundary['block'];value=boundary['signed']
            if not selected(dict(ident,block=block),spec):continue
            if spec['windows'] and not any(lo<=block<=hi for lo,hi in spec['windows'].values()):continue
            signed.append(value)
            for label,(lo,hi) in spec['windows'].items():
                if lo<=block<=hi:windows[label].append(abs(value))
            for condition in ['A_only','B_only','NoContext']:
                candidates=[c for c in trials if c.get('seed')==t.get('seed') and config(c)==config(t) and c.get('condition')==condition]
                if t.get('seed') is None or config(t) is None or len(candidates)!=1:
                    issues.append(dict(trial=t['trial_id'],block=block,control=condition,reason='missing/ambiguous control identity'));continue
                c=candidates[0];bs=[b for b in c['boundaries'] if b['block']==block]
                same=t.get('initial_parameter_sha256') is not None and t.get('initial_parameter_sha256')==c.get('initial_parameter_sha256')
                if len(bs)!=1 or not same or not(t['schedule_complete'] and c['schedule_complete']):
                    issues.append(dict(trial=t['trial_id'],block=block,control=condition,reason='incomplete boundary or unequal/missing initialization'));continue
                difference=abs(value)-abs(bs[0]['signed'])
                rows.append(dict(**ident,block=block,control=condition,control_trial_id=c['trial_id'],signed_boundary=value,
                    absolute_boundary=abs(value),control_absolute_boundary=abs(bs[0]['signed']),difference=difference))
    expected=spec['expected_cells'];complete=bool(rows) and len(rows)==expected and not issues
    return dict(comparison=spec,comparison_sha256=identity(spec),rows=rows,issues=issues,expected_cells=expected,matched_cells=len(rows),
        comparisons=len(rows),complete=complete,answer_complete=complete,reversals=sum(r['difference']<0 for r in rows),ties=sum(r['difference']==0 for r in rows),
        reversals_by_control={c:sum(r['control']==c and r['difference']<0 for r in rows) for c in ['A_only','B_only','NoContext']},
        signed_positive=sum(v>0 for v in signed),signed_negative=sum(v<0 for v in signed),
        window_means={label:sum(windows[label])/len(windows[label]) if windows[label] else None for label in spec['windows']},window_counts={label:len(windows[label]) for label in spec['windows']},
        limits='Descriptive matched cells, not independent experiments; attenuation does not identify a causal mechanism.')
