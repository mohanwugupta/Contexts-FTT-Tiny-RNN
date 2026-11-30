import json,pathlib,collections,hashlib,re,csv
p=pathlib.Path(__file__).resolve().parent/'evidence';
def load(name):
 import gzip
 path=p/name
 with (path.open() if path.exists() else gzip.open(str(path)+'.gz','rt')) as f:return json.load(f)
x=load('LEDGER.json');ev=load('EVENTS.json');ass=load('ASSESSMENTS.json')
for j in x['jobs']:
 if 'tasks' in j['payload']:
  tasks=j['payload'].pop('tasks');j['payload']['tasks_summary']=dict(episodes=len(tasks),updates=sum(len(t.get('updates',[])) for t in tasks),sha256_canonical_json=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest())
(p/'LEDGER.json').write_text(json.dumps(x,indent=2)+'\n')
nodes={n['id']:n for n in x['nodes']};default={'model':{'hidden_dim':8,'activation':'linear','nominal_scale':5.,'recurrent_norm':.9,'centered':False,'cue_timing':'continuous','gate':False},'prior':{'episodes':1920,'kind':'P2','cue_rotation':False},'target':{'steps':330,'readout_initial_multiplier':1.,'update_rule':'native'}}
rows=[]
for r in x['results']:
 a=r['value']['arms']['candidate'];c=nodes[r['id']]['proposal']['config'];changes=[f'{k}.{field}={v}' for k,kv in c.items() for field,v in kv.items() if v!=default[k][field]]
 rows.append(dict(candidate=r['id'],intervention='; '.join(changes),competence_passed=a['competence_passed'],competence_planned=a['competence_planned'],C_accuracy=a['means']['C_accuracy'],C_ce=a['means']['C_ce'],B_to_A=a['means']['B_to_A'],A_to_B=a['means']['A_to_B'],joint_passed=a['counts']['joint_four_outcome'],cells=a['cells'],classification=r['value']['classification']))
with (p/'COMPARISONS.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
metadata={}
for e in ev:
 if e['kind'] in ['role_completed','role_output_rejected']:
  v=e['value'];metadata[v.get('call_id')]=v
costs=collections.defaultdict(lambda:dict(calls=0,known_tokens=0,unknown=0))
for call in x['calls']:
 label=metadata.get(call['id'],{}).get('label','unattributed');match=re.match(r'round-\d+-([a-z_]+)',label);phase=match.group(1) if match else 'unattributed'
 costs[phase]['calls']+=1;costs[phase]['known_tokens']+=call['total'] or 0;costs[phase]['unknown']+=call['status']!='reconciled'
a=[a for v in ass.values() for a in v['assessments']]; rejected=[e for e in ev if e['kind']=='role_output_rejected']
summary=dict(snapshot=load('SNAPSHOT.json'),admitted_candidates=len(x['nodes']),completed_comparisons=len(rows),last_completed_scientific_round=44,current_scientific_round=45,ledger_model_calls_by_status=dict(collections.Counter(c['status'] for c in x['calls'])),known_tokens=sum(c['total'] or 0 for c in x['calls']),actual_total_tokens=None,unknown_token_holds=sum(c['reserved'] for c in x['calls'] if c['status']!='reconciled'),known_CPU_seconds=sum(c['actual'] or 0 for c in x['cpu']),reserved_CPU_seconds=sum(c['reserved'] for c in x['cpu'] if c['status']!='reconciled'),jobs_by_status=dict(collections.Counter(c['status'] for c in x['jobs'])),imported_jobs=sum(j['candidate']=='imported-native-trial' for j in x['jobs']),attempted_optimizer_updates=sum(a['attempts'] for a in load('STEP_COUNTS.json')),completed_full_competence_candidates=sum(a['competence_passed']==6 for a in rows),prediction_rounds=len(ass),assessed_predictions=len(a),supported_predictions=sum(a['supported'] is True for a in a),unsupported_predictions=sum(a['supported'] is False for a in a),all_predictions_supported_rounds=sum(all(a['supported'] for a in v['assessments']) for v in ass.values()),rejected_metered_outputs=len(rejected),rejected_output_tokens=sum(e['value']['usage']['input_tokens']+e['value']['usage']['output_tokens'] for e in rejected),controller_stop_records=sum(e['kind']=='stopped_on_error' for e in ev),prompt_overflow_proposal_records=sum(e['kind']=='proposal_unavailable' and e['value'].get('assessment',{}).get('reason')=='Required evidence packet exceeds prompt allowance; no model call dispatched' for e in ev),phase_costs=dict(costs),last_saved_quota=[e for e in ev if e['kind']=='quota'][-1])
(p/'METRICS.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k not in ['phase_costs','snapshot']},indent=2))
