"""Exact owner-accepted historical timeout hold; no reconciliation or replay."""
from pathlib import Path
from research_search.common import sha,read
from .contract import digest
from . import records
FAILED='restart85-round-0001-open_critic'

def validate_rows(ack,rows,cpu):
 if ack.get('version') in ['owner-two-timeout-holds-v1','owner-three-timeout-holds-v1']:
  allowed={FAILED,'relayfix85-round-0002-open_critic'}
  if ack.get('version')=='owner-three-timeout-holds-v1':allowed.add('workerperm85-round-0002-open_critic')
  actual={r['id']:digest(r) for r in rows}
  if ack.get('user_authorized') is not True or ack.get('ceiling')!=85 or ack.get('dispatch_stop')!=83 or set(actual)!=allowed or ack.get('failed_calls')!=actual or any(r['status']!='unknown' or r['total'] is not None for r in rows) or digest(cpu)!=ack['CPU_holds_sha256']:raise ValueError('New or changed usage hold; no dispatch')
  return allowed
 if ack.get('user_authorized') is not True or ack.get('failed_call_id')!=FAILED or ack.get('ceiling')!=85 or ack.get('dispatch_stop')!=83:raise ValueError('Exact owner timeout exception required')
 if len(rows)!=1 or rows[0]['id']!=FAILED or rows[0]['status']!='unknown' or rows[0]['total'] is not None or digest(rows[0])!=ack['row_sha256'] or digest(cpu)!=ack['CPU_holds_sha256']:raise ValueError('New or changed usage hold; no dispatch')
 return {FAILED}

def validate_evidence(root,ack):
 root=Path(root).resolve()
 if not ack.get('owner_instruction'):raise ValueError('Owner acceptance missing')
 for rel,identity in ack['evidence_sha256'].items():
  p=root/rel
  if not p.resolve().is_relative_to(root) or p.is_symlink() or sha(p)!=identity:raise ValueError('Historical timeout evidence changed')
 ids=ack['failed_calls'] if ack.get('version') in ['owner-two-timeout-holds-v1','owner-three-timeout-holds-v1'] else [FAILED]
 for call_id in ids:
  receipt=read(root/'calls'/(call_id+'-exec')/'RECEIPT.json')
  if not (receipt.get('timed_out') is True and receipt.get('resources_removed') is True and receipt.get('effective_configuration_verified') is True and receipt.get('isolation',{}).get('passed') is True and receipt.get('CPU_seconds') is not None and receipt.get('relay_CPU_seconds') is not None):raise ValueError('Closed isolated metered timeout required')

def validate(root,definition,store):
 pin=definition.get('owner_timeout_exception');path=Path(root)/'research_records/owner_timeout_restart/EXCEPTION.json'
 if not pin or sha(path)!=pin:raise ValueError('Pinned owner exception missing or changed')
 ack=records.unseal(path)
 if definition.get('owner_weekly_limit')!=85 or definition.get('stop_dispatch_percent')!=83 or definition.get('role_call_prefix')!=('audit85' if ack.get('version')=='owner-three-timeout-holds-v1' else 'workerperm85' if ack.get('version')=='owner-two-timeout-holds-v1' else 'relayfix85'):raise ValueError('Approved restart policy changed')
 rows=[dict(r) for r in store.db.execute("select * from calls where status!='reconciled' order by rowid")]
 cpu=[dict(r) for r in store.db.execute("select * from cpu where status!='reconciled' order by id")]
 ids=validate_rows(ack,rows,cpu);validate_evidence(root,ack)
 return ids
