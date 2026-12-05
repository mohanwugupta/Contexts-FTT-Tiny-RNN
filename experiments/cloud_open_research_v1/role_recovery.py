"""Owner-authorized output-limit continuation; unknown usage remains unknown."""
import json,math,time
from pathlib import Path
from research_search.common import read,write,sha
from .contract import digest

def eligible_output_failure(root,label):
 p=Path(root)/'calls'/(label+'-exec')
 try:
  r=read(p/'RECEIPT.json')
  if not (r.get('mode')=='exec' and r.get('failure_stage')=='execution' and r.get('resources_removed') is True and r.get('effective_configuration_verified') is True and r.get('isolation',{}).get('passed') is True and not r.get('timed_out') and not r.get('cancelled')):return False
  if any(type(r.get(k)) not in [int,float] or not math.isfinite(r[k]) or r[k]<0 for k in ['CPU_seconds','relay_CPU_seconds']):return False
  events=[json.loads(s) for s in (p/'stage/output/events.jsonl').read_text().splitlines()]
  return any(e.get('type')=='turn.failed' and 'max_output_tokens' in e.get('error',{}).get('message','') for e in events)
 except (OSError,ValueError,KeyError,TypeError):return False

def validate(root,definition,store):
 policy=definition.get('closed_output_continuation') or {}
 if policy.get('user_authorized') is not True or not policy.get('user_instruction'):raise ValueError('Explicit owner output-continuation policy required')
 if definition.get('owner_weekly_limit')!=75 or definition.get('stop_dispatch_percent')!=73 or definition.get('usage_budget_mode')!='weekly_percentage':raise ValueError('Unchanged pair quota policy required')
 holds=[dict(r) for r in store.db.execute("select * from cpu where status!='reconciled'")]
 if len(holds)!=1 or holds[0]['id']!='inherited_unknown_preflight_CPU' or holds[0]['reserved']!=200 or holds[0]['actual'] is not None:raise ValueError('New or changed unknown CPU blocks continuation')
 if store.db.execute("select 1 from open_jobs where status in ('running','unknown')").fetchone():raise ValueError('Unknown numerical work blocks continuation')
 rows=[dict(r) for r in store.db.execute("select * from calls where status!='reconciled'")]
 for row in rows:
  if row['status']!='unknown' or row['total'] is not None or not eligible_output_failure(root,row['id']):raise ValueError('Unacknowledged unknown call blocks continuation')
  p=Path(root)/'research_records/role_recovery_v1'/('hold-'+row['id']+'.json')
  evidence=Path(root)/'calls'/(row['id']+'-exec')
  record=dict(policy='retained-closed-output-v1',user_authorized=True,failed_call_sha256=digest(row),evidence_sha256={str(q.relative_to(root)):sha(q) for q in [evidence/'RECEIPT.json',evidence/'stage/output/events.jsonl']},actual_tokens=None,reserved_estimate=row['reserved'],reservation_is_not_an_upper_bound=True)
  if p.exists():
   if read(p)!=record:raise ValueError('Acknowledged usage or failure evidence changed')
  else:write(p,record,True)
 return rows

def reopen(root,definition,store):
 rows=validate(root,definition,store)
 with store.transaction():
  store.set('status','running')
  store.event('owner_closed_output_continuation',dict(at=time.time(),retained_unknown_calls=[r['id'] for r in rows],actual_usage_still_unknown=True,no_call_replayed=True))
