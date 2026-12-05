"""Single read-only operational projection for health and progress consumers."""
import argparse,json,os,sqlite3,time
from pathlib import Path
from research_search.common import read

def usage(root):
 root=Path(root).resolve()
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.execute('PRAGMA query_only=ON')
  calls=[dict(status=s,count=n,tokens=t,cached_tokens=c) for s,n,t,c in db.execute('SELECT status,count(*),sum(total),sum(cached) FROM calls GROUP BY status')]
  jobs=[dict(mode=m,status=s,count=n) for m,s,n in db.execute('SELECT mode,status,count(*) FROM open_jobs GROUP BY mode,status')]
  cpu=[dict(status=s,actual_seconds=a,reserved_seconds=b) for s,a,b in db.execute('SELECT status,sum(actual),sum(reserved) FROM cpu GROUP BY status')]
 tokens=sum(c['tokens'] or 0 for c in calls if c['status']=='reconciled');completed=sum(j['count'] for j in jobs if j['status']=='completed' and j['mode']!='evaluate')
 return dict(calls=calls,jobs=jobs,cpu=cpu,agent_tokens_per_completed_non_evaluation_job=tokens/completed if completed else None,API_cost_USD=None,scientifically_resolved_questions=None,notice='Descriptive usage, not a reward. Missing monetary cost is unknown. Optimizer counts are program-reported. Reservations are not actual usage; active reservations are not necessarily failures.')

def _optional(root,relative):
 p=Path(root)/relative
 return read(p) if p.is_file() else None

def process(heartbeat,now,expected,root=None):
 if not heartbeat:return dict(verified=False,reason='missing heartbeat')
 pid=heartbeat.get('pid');at=heartbeat.get('at');alive=False;identity=False
 if type(pid) is int:
  try:
   p=Path('/proc')/str(pid);alive=p.joinpath('stat').read_text().split(') ')[1].split()[0] not in ['Z','X']
   argv=p.joinpath('cmdline').read_bytes().decode(errors='replace')
   identity=expected in argv and (root is None or str(root) in argv)
  except OSError:pass
 age=now-at if type(at) in [int,float] else None
 return dict(pid=pid,at=at,age_seconds=age,alive=alive,identity_verified=identity,verified=alive and identity and age is not None and 0<=age<=120)

def project(root,now=None):
 root=Path(root).resolve();now=time.time() if now is None else now
 state=_optional(root,'state.json') or {};continuation=_optional(root,'INPUT_REPAIR_CONTINUATION.json') or _optional(root,'OWNER_CONTINUATION.json');start=continuation or _optional(root,'START.json') or {}
 active=state.get('status')=='running';finished=_optional(root,'INPUT_REPAIR_FINISHED.json' if _optional(root,'INPUT_REPAIR_CONTINUATION.json') else 'OWNER_CONTINUATION_FINISHED.json' if continuation else 'FINISHED.json')
 controller=process(_optional(root,'HEARTBEAT.json'),now,continuation.get('controller_module','continue_framing') if continuation else 'experiments.',root)
 companion=process(_optional(root,'research_records/evidence_tables_v1/HEARTBEAT.json'),now,'table_companion',root)
 grace=start.get('completion_grace_ends');companion_expected=active and (grace is None or now<grace)
 db=sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
 try:
  db.execute('PRAGMA query_only=ON')
  unknown=[dict(r) for r in db.execute("select id,reserved,total,status from calls where status='unknown'")]
  pending_cpu=[dict(r) for r in db.execute("select * from cpu where status!='reconciled'")]
  allowance=db.execute("select value from meta where key='weekly_allowance'").fetchone();allowance=json.loads(allowance[0]) if allowance else None
  active_jobs=[dict(r) for r in db.execute("select id,mode,status from open_jobs where status in ('running','unknown')")]
 finally:db.close()
 return dict(version='lab-status-v1',at=now,root=str(root),state=state,phase='owner-continuation' if continuation else 'original',controller=controller,companion=companion,controller_expected=active,companion_expected=companion_expected,finished=finished,drained=bool(finished) and not active_jobs and not controller.get('alive',False) and not companion.get('alive',False),active_jobs=active_jobs,unknown_calls=unknown,pending_CPU=pending_cpu,weekly_allowance=allowance,usage=usage(root),backup=_optional(root,'DURABLE_BACKUP.json'),companion_error=_optional(root,'research_records/evidence_tables_v1/COMPANION_ERROR.json'),notice='SQL owns accounting/execution; process and fresh heartbeat verify liveness. Unknown/reserved usage is not actual usage. Completion requires saved completion evidence and draining.')

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();print(json.dumps(project(a.run),indent=2))
if __name__=='__main__':main()
