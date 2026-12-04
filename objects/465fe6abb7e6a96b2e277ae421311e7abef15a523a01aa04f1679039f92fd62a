"""Pure saved-data diagnoses and advisory decision memory; never a grader."""
import argparse,json,sqlite3
from collections import defaultdict
from pathlib import Path
from research_search.common import read,sha,write
from . import records
from .contract import digest
from .evidence_tables import stats,number

VERSION='question-decision-support-v1'
GUIDANCE='''ADVISORY QUESTION -> DIAGNOSIS -> DECISION: State uncertainty/competing accounts; inspect numerical diagnoses; name the smallest targeted intervention, predicted metric changes, decisions if supported/contradicted, and inconclusive outcome. Optional request_json.decision_question fields: uncertainty,alternatives,diagnosis,intervention,predictions,if_supported,if_contradicted,inconclusive. Preserve prospective research_log. For zero-model/zero-training saved-data analysis use action=defer, request_json={"diagnostic_query":{"job_id":"<id>","section":"losses","columns":["trial_id","gain_A","gain_B"],"limit":8}}. Sections:losses,learning_by_phase,learning_by_block,switching,controls,interventions; where/group_by/aggregates/offset work as table queries. If evidence suffices, record a decision; otherwise justify a cheap discriminating test. Advisory only, no stop rule. Counts are not rewards; arithmetic is not interpretation. Targets/budgets/deadlines unchanged.'''



def diagnose(data):
 """Full per-trial output; never truncate trials or pool control definitions."""
 tables=data['tables'];losses=[]
 for r in tables['trials']:
  item={k:r.get(k) for k in ['trial_id','seed','status','config','measurement_status','initial_A','initial_B','final_A','final_B','source']}
  for c in ['A','B']:
   a,b=r.get('initial_'+c),r.get('final_'+c);item['gain_'+c]=a-b if number(a) and number(b) else None
  losses.append(item)
 switching=[];groups=defaultdict(list)
 for r in tables['switches']:
  key=tuple(json.dumps(r.get(k),sort_keys=True) for k in ['trial_id','kind','incoming_context','step'])
  groups[key].append(r)
 for rows in groups.values():
  # Only exact numerical duplicates at the same explicit identity are collapsed.
  unique={digest({k:v for k,v in r.items() if k!='source'}):r for r in rows};first=rows[0]
  switching.append(dict(**{k:first.get(k) for k in ['trial_id','seed','kind','incoming_context','step']},raw_rows=len(rows),unique_rows=len(unique),signed=stats([r.get('signed_effect') for r in unique.values()]),absolute=stats([r.get('absolute_effect') for r in unique.values()]),sources=[r.get('source') for r in rows],interpretation='Signed effects retain direction; comparison kinds stay separate. Duplicates are not independent observations.'))
 return dict(version=VERSION,job_id=data['job_id'],source_identity=data['identity'],sources=data['sources'],warnings=data['warnings'],coverage={k:len(v) for k,v in tables.items()},independent_seed_ids=sorted({r['seed'] for r in tables['trials'] if type(r.get('seed')) is int}),losses=losses,learning_by_phase=tables['phases'],learning_by_block=tables['blocks'],switching=switching,controls=tables['controls'],interventions=tables['interventions'],scientific_verdict='unassessed',notice='Complete descriptive arithmetic over program reports. Seed labels identify seeds but do not establish independent initialization. No acceptance threshold, significance claim, invented missing values, or causal/mechanistic inference.')


def questions(root,query_index):
 root=Path(root);out=[];assessments=defaultdict(list)
 for p in sorted((root/'research_records/interpretations').rglob('*.json')):
  a=records.unseal(p);assessments[a['experiment_id']].append(dict(path=str(p.relative_to(root)),verdict=a.get('verdict'),comparison=a.get('comparison'),implications=a.get('implications'),status='agent interpretation'))
 for p in sorted((root/'open_rounds').glob('*/DECISION.json'),key=lambda p:int(p.parent.name)):
  for index,plan in enumerate(read(p).get('plans',[])):
   try:req=json.loads(plan['request_json']) if 'request_json' in plan else plan.get('request',{})
   except (ValueError,TypeError):req={}
   if not isinstance(req,dict):req={}
   explicit=req.get('decision_question',{});explicit=explicit if isinstance(explicit,dict) else {}
   log=plan.get('research_log',{});log=log if isinstance(log,dict) else {}
   uncertainty=explicit.get('uncertainty') or req.get('question') or req.get('analysis_task') or plan.get('reason','')
   key=digest(dict(decision_sha256=sha(p),plan_index=index));answer=query_index.get(key)
   out.append(dict(experiment_id='exp-r%06d-p%02d'%(int(p.parent.name),index),question_id=key,uncertainty=uncertainty,program=plan.get('program'),parent=plan.get('parent'),action=plan.get('action'),decision=explicit,prospective_predictions=log.get('predictions',[]),criteria=log.get('interpretation_criteria'),source=dict(path=str(p.relative_to(root)),sha256=sha(p)),saved_data_query=req.get('table_query'),computed_answer=answer,scientific_resolution='agent_assessment_available' if assessments.get('exp-r%06d-p%02d'%(int(p.parent.name),index)) else 'unassessed',assessments=assessments.get('exp-r%06d-p%02d'%(int(p.parent.name),index),[]),missing_advisory_fields=[k for k in ['uncertainty','alternatives','diagnosis','intervention','predictions','if_supported','if_contradicted','inconclusive'] if not explicit.get(k)],repeated_question_key=digest(dict(program=plan.get('program'),parent=plan.get('parent'),question=str(uncertainty).strip().lower())),resolution_rule='A retrieved table is not a scientific decision; use existing sealed experiment assessments for interpretations.'))
 return out


def efficiency(root):
 root=Path(root)
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.execute('PRAGMA query_only=ON')
  calls=[dict(status=s,count=n,tokens=t,cached_tokens=c) for s,n,t,c in db.execute('SELECT status,count(*),sum(total),sum(cached) FROM calls GROUP BY status')]
  jobs=[dict(mode=m,status=s,count=n) for m,s,n in db.execute('SELECT mode,status,count(*) FROM open_jobs GROUP BY mode,status')]
  cpu=[dict(status=s,actual_seconds=a,reserved_seconds=b) for s,a,b in db.execute('SELECT status,sum(actual),sum(reserved) FROM cpu GROUP BY status')]
 tokens=sum(c['tokens'] or 0 for c in calls if c['status']=='reconciled');completed=sum(j['count'] for j in jobs if j['status']=='completed' and j['mode']!='evaluate')
 return dict(calls=calls,jobs=jobs,cpu=cpu,agent_tokens_per_completed_non_evaluation_job=tokens/completed if completed else None,API_cost_USD=None,scientifically_resolved_questions=None,notice='Descriptive usage, not a reward. Missing monetary cost is unknown. Optimizer counts are program-reported. Reservations are not actual usage; active reservations are not necessarily failures.')


def update(root,data,queries):
 root=Path(root);base=root/'research_records/decision_support_v1';analyses={}
 for jid,value in data.items():
  p=base/'diagnoses'/(value['identity']+'.json')
  if not p.exists():records.seal(p,diagnose(value))
  else:records.unseal(p)
  analyses[jid]=dict(path=str(p.relative_to(root)),source_identity=value['identity'])
 board=questions(root,queries);usage=efficiency(root)
 question_refs=[]
 for question in board:
  q=base/'questions'/(digest(question)+'.json')
  if not q.exists():records.seal(q,question)
  else:records.unseal(q)
  question_refs.append(dict(question_id=question['question_id'],source=str(q.relative_to(root)),scientific_resolution=question['scientific_resolution']))
 value=dict(version=VERSION,analyses=analyses,questions=question_refs,efficiency=usage,advisory_only=True,model_calls=0,numerical_jobs=0,ledger_mode='ro')
 path=base/'snapshots'/(digest(value)+'.json')
 if not path.exists():records.seal(path,value)
 else:records.unseal(path)
 write(base/'CURRENT.json',dict(source=str(path.relative_to(root)),sha256=sha(path),questions=len(board),analyses=len(analyses)))
 preview='DECISION SUPPORT: complete per-job loss/phase/block/signed-switch/control/intervention diagnoses are available at '+str((base/'CURRENT.json').relative_to(root))+'. '+GUIDANCE
 return dict(source=str(path.relative_to(root)),analyses=analyses,question_count=len(board),message=preview)


def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--destination',required=True);a=p.parse_args();root=Path(a.run).resolve();dest=Path(a.destination).resolve()
 if dest==root or root.is_relative_to(dest) or dest.is_relative_to(root):raise ValueError('Use a new external export directory')
 dest.mkdir(parents=True,exist_ok=False)
 from .table_companion import cached
 index=read(root/'research_records/evidence_tables_v1/COMPANION.json')
 for jid,item in index['jobs'].items():records.seal(dest/(jid+'.json'),diagnose(cached(root,Path(item['table_record']))))
 records.seal(dest/'questions.json',questions(root,index['queries']));records.seal(dest/'efficiency.json',efficiency(root))
if __name__=='__main__':main()


def diagnostic_query(data,spec):
 """Expose complete diagnoses through the existing bounded declarative reader."""
 from .evidence_tables import query,TABLES
 allowed={'job_id','section','columns','where','group_by','aggregates','limit','offset'}
 if not isinstance(spec,dict) or set(spec)-allowed:raise ValueError('Invalid diagnostic query')
 report=diagnose(data);section=spec.get('section','losses')
 if section not in ['losses','learning_by_phase','learning_by_block','switching','controls','interventions']:raise ValueError('Unknown diagnostic section')
 rows=report[section]
 if section=='switching':rows=[dict(r,**{'signed_'+k:v for k,v in r['signed'].items()}) for r in rows]
 synthetic=dict(data,tables={k:rows if k=='trials' else [] for k in TABLES})
 request={k:v for k,v in spec.items() if k not in ['job_id','section']};request['table']='trials'
 result=query(synthetic,request);result['table']='diagnostic:'+section;return result
