"""Bounded prompt views; original scientific/operational records stay durable."""
import collections,json
from research_search.common import fingerprint
from experiments.cloud_native_trial_v1.control import DEFAULT

METRICS=('C_accuracy','net_A','net_B','A_to_B','B_to_A')
COUNTS=('original_early_phenotype','C_useful','joint_four_outcome')

def history_view(history):
    cards={};warnings=collections.Counter();recent=[]
    for index,entry in enumerate(history):
        proposal=entry.get('proposal',{});result=entry.get('result',{})
        if not proposal or not result.get('arms'):
            if entry.get('status'):warnings[str(entry['status'])]+=1
            if entry.get('issues'):recent.append({'round':entry.get('round'),'issues':{k:str(v.get('reason',v.get('status','')))[:160] for k,v in entry['issues'].items()}})
            continue
        config=proposal.get('config',{})
        changed={g+'.'+k:v for g,items in config.items() for k,v in items.items() if DEFAULT.get(g,{}).get(k)!=v}
        card=dict(round=entry.get('round'),candidate_id=proposal.get('id'),changes=changed,classification=result.get('classification'),arms={})
        for name,arm in result['arms'].items():
            card['arms'][name]=dict(competence=[arm.get('competence_passed'),arm.get('competence_planned')],metrics=[arm.get('means',{}).get(k) for k in METRICS],counts=[arm.get('counts',{}).get(k) for k in COUNTS])
        assessment=entry.get('prediction_assessment',{})
        if assessment:card['predictions']=[{'status':a.get('status'),'supported':a.get('supported')} for a in assessment.get('assessments',[])]
        cards[str(proposal.get('id',index))]=card
    result=dict(metric_columns=list(METRICS),count_columns=list(COUNTS),scientific_comparisons=cards,
                operational_status_counts=dict(warnings),latest_operational_warnings=recent[-2:],
                omitted_detail='Full per-seed/task metrics, predictions and narratives remain in saved round files and registered diagnostic queries. Counts summarize operational failures, not experiments.')
    for card in cards.values():
        if len(json.dumps(result))<=18000:break
        card.pop('arms',None);card.pop('predictions',None);card['omitted_numeric_detail']='Request saved candidate_summary; original records retained'
    return result

def short_text(value,limit=300):
    if isinstance(value,str):return value if len(value)<=limit else value[:limit]+' [abridged; full text saved]'
    if isinstance(value,list):return [short_text(x,limit) for x in value[:8]]
    if isinstance(value,dict):return {k:short_text(v,limit) for k,v in value.items() if k!='history_summary'}
    return value

def pi_view(value):
    return short_text({k:value.get(k) for k in ('status','open_diagnostic_questions','selection','decision')})

def backlog_view(value):
    selected={}
    for item in reversed(value.get('proposals',[])):
        if item.get('status')!='backlog':continue
        proposal=item.get('proposal',{});config=proposal.get('config')
        key=fingerprint(config) if config else item.get('candidate_hash',item.get('key'))
        if key in selected:continue
        selected[key]=dict(candidate_id=item.get('candidate_id',proposal.get('id')),candidate_hash=key,
                           hypothesis=proposal.get('hypothesis','')[:180],status='backlog',source_round=item.get('round'),
                           changes={g+'.'+k:v for g,items in (config or {}).items() for k,v in items.items() if DEFAULT.get(g,{}).get(k)!=v})
        if len(selected)==12:break
    return dict(proposals=selected,omitted_detail='At most12distinct proposals shown; all originals remain in DELIBERATION_BACKLOG.json and recovery archive')
