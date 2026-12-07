"""Append-only follow-up accounting: acknowledgement is not action completion."""
import time
from pathlib import Path
from research_search.common import read
from . import records
from .contract import digest
VERSION='question-fidelity-v1'

def enabled(root):
 p=Path(root)/'definition.json'
 return p.exists() and read(p).get('question_fidelity_version')==VERSION

def append(root,value):
 value=dict(value);key=digest(value);path=Path(root)/'research_records/followup_actions_v1'/('event-'+key+'.json')
 if not path.exists():records.seal(path,dict(value,at=time.time()))

def all_actions(root):
 events=[records.unseal(p) for p in (Path(root)/'research_records/followup_actions_v1').glob('event-*.json')]
 events.sort(key=lambda e:e['at']);actions={}
 for e in events:
  aid=e['action_id']
  if e['kind']=='created':actions[aid]=dict(e,status='awaiting_plan',attempts=[])
  elif aid in actions:
   if e['kind']=='attempt':
    actions[aid]['attempts'].append(e)
    if actions[aid]['status']!='resolved':actions[aid]['status']=e['status']
   elif e['kind']=='resolved':actions[aid].update(status='resolved',resolution=e)
 return actions

def outstanding(root):return [a for a in all_actions(root).values() if a['status']!='resolved']

def note_dispositions(root,number,accepted,offered,plans):
 known=all_actions(root);byquestion={p['question_id']:p for p in offered}
 for a in accepted:
  pi=a['pi'];question=byquestion[a['question_id']]
  if pi['disposition'] in ['request_analysis','schedule_experiment']:
   aid='action-'+digest(dict(question=a['question_id'],report=a['report_sha256'],round=number,key=pi['decision_key']))[:24]
   indices=pi['followup_plan_indices'];valid=[i for i in indices if 0<=i<len(plans)]
   append(root,dict(kind='created',action_id=aid,question_id=a['question_id'],report_sha256=a['report_sha256'],round=number,
       comparison=(question.get('question_record') or {}).get('comparison'),requested_action=pi['next_action'],reason=pi['reason'],
       plan_indices=valid,invalid_plan_indices=[i for i in indices if i not in valid],decision_key=pi['decision_key']))
  for aid in pi['resolves_action_ids']:
   action=known.get(aid)
   if action is None or action['status']=='resolved':continue
   # A later evidence-linked report and explicit reviewed decision are required;
   # successful scheduling/execution or acknowledgement cannot resolve an action.
   if action['report_sha256']==a['report_sha256'] or pi['disposition'] not in ['accept','revise_claim']:continue
   append(root,dict(kind='resolved',action_id=aid,round=number,question_id=a['question_id'],report_sha256=a['report_sha256'],reason=pi['reason']))

def plan_result(root,number,index,experiment_id,result):
 if not enabled(root):return
 for action in outstanding(root):
  if action['round']!=number or index not in action['plan_indices']:continue
  failed=result.get('status') in ['invalid_plan','execution_exception','metered_output_unavailable','failed','unknown','not_executed'] or result.get('passed') is False or bool(result.get('error'))
  append(root,dict(kind='attempt',action_id=action['action_id'],round=number,plan_index=index,experiment_id=experiment_id,
      status='failed_pending' if failed else 'awaiting_evidence_review',result=result,
      instruction='Outstanding until a later answering report and explicit reviewed PI resolution; no automatic retry'))
