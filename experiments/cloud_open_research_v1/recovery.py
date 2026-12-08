"""Explicitly acknowledge a closed output-limit failure; never invent actual usage."""
import json,time
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.budget import BudgetError
from .contract import digest


def _unknown(store):
 return [dict(r) for r in store.db.execute("SELECT * FROM calls WHERE status!='reconciled'")]


def validate_acknowledged_holds(root,definition,store):
 rows=_unknown(store)
 if not rows:return
 if definition.get('owner_timeout_exception'):
  from .owner_timeout_restart import validate
  validate(root,definition,store);return
 if definition.get('closed_output_continuation'):
  from .role_recovery import validate
  validate(root,definition,store);return
 if definition.get('timeout_hold_acknowledgement_sha256'):
  path=Path(root)/'TIMEOUT_RECOVERY_ACK.json'
  if not path.exists() or sha(path)!=definition['timeout_hold_acknowledgement_sha256']:raise BudgetError('Timeout acknowledgement missing or changed')
  saved=read(path)
  cpu=[dict(r) for r in store.db.execute("SELECT * FROM cpu WHERE status!='reconciled' ORDER BY id")]
  if saved.get('policy')!='retain-closed-timeout-holds-v1' or saved.get('user_authorized') is not True or len(rows)!=1 or digest(rows[0])!=saved['failed_call_row_sha256'] or digest(cpu)!=saved['CPU_holds_sha256']:raise BudgetError('Unacknowledged usage/CPU change after timeout recovery')
  if definition.get('usage_budget_mode')!='weekly_percentage' or definition.get('owner_weekly_limit')!=50 or definition.get('stop_dispatch_percent')!=48:raise BudgetError('Timeout recovery requires unchanged percentage policy')
  for rel,value in saved['evidence_sha256'].items():
   p=Path(root)/rel
   if not p.resolve().is_relative_to(Path(root).resolve()) or sha(p)!=value:raise BudgetError('Timeout evidence changed')
  return
 path=Path(root)/'OUTPUT_RECOVERY_ACK.json'
 if not path.exists() or definition.get('recovery_hold_acknowledgement_sha256')!=sha(path):raise BudgetError('Unknown call usage has no explicit recovery adjudication')
 saved=read(path)
 if saved.get('user_authorized') is not True or saved.get('policy')!='retain-unknown-under-weekly-percentage-v1':raise BudgetError('Invalid recovery adjudication')
 if len(rows)!=1 or digest(rows[0])!=saved['failed_call_row_sha256']:raise BudgetError('Unacknowledged or changed unknown call; no automatic recovery')
 if store.db.execute("SELECT 1 FROM cpu WHERE status!='reconciled'").fetchone():raise BudgetError('Unknown CPU usage cannot be acknowledged by token-hold policy')
 for rel,value in saved['evidence_sha256'].items():
  path=Path(root)/rel
  if not path.resolve().is_relative_to(Path(root).resolve()) or sha(path)!=value:raise BudgetError('Acknowledged failure evidence changed')
 if definition.get('usage_budget_mode')!='weekly_percentage' or definition.get('owner_weekly_limit')!=50 or definition.get('stop_dispatch_percent')!=48:raise BudgetError('Recovery requires the unchanged owner-approved percentage ceiling')


def authorize_output_recovery(root,definition,store,*,call_id,label,user_instruction):
 root=Path(root).resolve()
 if not user_instruction or store.get('status')!='manual_checkpoint':raise ValueError('Explicit owner recovery and a held checkpoint are required')
 deadline=store.get('started')+store.limits['wall_seconds']
 if time.time()>=deadline:raise BudgetError('Original deadline expired; recovery is not a reset')
 rows=_unknown(store)
 if len(rows)!=1 or rows[0]['id']!=call_id or rows[0]['status']!='unknown' or rows[0]['total'] is not None or rows[0]['reserved']<=0:raise ValueError('Exactly the existing unknown failed-call hold must remain')
 if store.db.execute("SELECT 1 FROM cpu WHERE status!='reconciled'").fetchone():raise ValueError('Unreconciled CPU blocks recovery')
 if store.db.execute("SELECT 1 FROM open_jobs WHERE status IN ('running','unknown')").fetchone():raise ValueError('Uncertain numerical work blocks recovery')
 folder=root/'calls'/(label+'-exec');receipt=read(folder/'RECEIPT.json')
 if receipt.get('resources_removed') is not True or receipt.get('isolation',{}).get('passed') is not True or receipt.get('effective_configuration_verified') is not True or receipt.get('timed_out') or receipt.get('cancelled'):raise ValueError('Closed, isolated output failure required')
 events=[json.loads(x) for x in (folder/'stage/output/events.jsonl').read_text().splitlines()]
 if not any(e.get('type')=='turn.failed' and 'max_output_tokens' in e.get('error',{}).get('message','') for e in events):raise ValueError('Only the diagnosed output-limit failure is eligible')
 if definition.get('owner_weekly_limit')!=50 or definition.get('stop_dispatch_percent')!=48 or definition.get('usage_budget_mode')!='weekly_percentage':raise ValueError('Existing percentage policy must be preserved')
 evidence=[folder/'RECEIPT.json',folder/'stage/output/PROCESS.json',folder/'stage/output/ISOLATION.json',folder/'stage/output/events.jsonl',root/'calls'/(label+'-request.json')]
 saved=dict(version='output-recovery-v1',at=time.time(),user_authorized=True,user_instruction=user_instruction,policy='retain-unknown-under-weekly-percentage-v1',failed_call_id=call_id,failed_label=label,failed_call_row_sha256=digest(rows[0]),reserved_estimate_retained=rows[0]['reserved'],actual_tokens=None,estimate_is_not_a_guaranteed_upper_bound=True,evidence_sha256={str(p.relative_to(root)):sha(p) for p in evidence},original_started=store.get('started'),original_deadline=deadline,new_model_call=False,paid_fallback=False)
 write(root/'OUTPUT_RECOVERY_ACK.json',saved,True)
 # Only reopen the control gate after recording the exact preserved hold.
 # Failed call status/usage/reservation and every earlier ledger row are untouched.
 with store.transaction():
  store.set('retained_unknown_usage_holds',[call_id]);store.set('status','running');store.event('owner_output_recovery_adjudication',dict(call_id=call_id,ack_sha256=sha(root/'OUTPUT_RECOVERY_ACK.json'),actual_usage_still_unknown=True,percentage_quota_authoritative=True))
 return sha(root/'OUTPUT_RECOVERY_ACK.json')


def authorize_timeout_recovery(root,definition,store,*,call_id,label,user_instruction):
 """Owner-directed continuation, retaining unknown actual usage and CPU holds."""
 root=Path(root).resolve();deadline=store.get('started')+store.limits['wall_seconds']
 if time.time()>=deadline:raise BudgetError('Original deadline expired')
 if not user_instruction or store.get('status')!='manual_checkpoint':raise ValueError('Explicit recovery at a held checkpoint required')
 rows=_unknown(store)
 if len(rows)!=1 or rows[0]['id']!=call_id or rows[0]['status']!='unknown' or rows[0]['total'] is not None:raise ValueError('Exact single unknown call required')
 if definition.get('usage_budget_mode')!='weekly_percentage' or definition.get('owner_weekly_limit')!=50 or definition.get('stop_dispatch_percent')!=48:raise ValueError('Unchanged percentage policy required')
 if store.db.execute("SELECT 1 FROM open_jobs WHERE status IN ('running','unknown')").fetchone():raise ValueError('Uncertain numerical work blocks recovery')
 folder=root/'calls'/(label+'-exec');receipt=read(folder/'RECEIPT.json');isolation=folder/'stage/output/ISOLATION.json'
 if receipt.get('mode')!='exec' or receipt.get('failure_stage')!='execution' or receipt.get('timed_out') is not True or receipt.get('resources_removed') is not True or receipt.get('role_start_requested') is not True or read(isolation).get('passed') is not True:raise ValueError('Closed isolated execution timeout required')
 cpu=[dict(r) for r in store.db.execute("SELECT * FROM cpu WHERE status!='reconciled' ORDER BY id")]
 evidence=[folder/'RECEIPT.json',folder/'DOCKER_COMMANDS.json',isolation,root/'calls'/(label+'-request.json')]
 saved=dict(version='timeout-recovery-v1',at=time.time(),policy='retain-closed-timeout-holds-v1',user_authorized=True,user_instruction=user_instruction,failed_call_id=call_id,failed_label=label,failed_call_row_sha256=digest(rows[0]),CPU_holds_sha256=digest(cpu),retained_token_reservation=rows[0]['reserved'],actual_tokens=None,reservation_is_not_a_guaranteed_upper_bound=True,CPU_holds=cpu,evidence_sha256={str(p.relative_to(root)):sha(p) for p in evidence},original_started=store.get('started'),original_deadline=deadline,no_automatic_retry=True)
 write(root/'TIMEOUT_RECOVERY_ACK.json',saved,True)
 with store.transaction():
  store.set('status','running');store.event('owner_closed_timeout_continuation',dict(ack_sha256=sha(root/'TIMEOUT_RECOVERY_ACK.json'),unknown_usage_retained=True,percentage_quota_authoritative=True))
 return sha(root/'TIMEOUT_RECOVERY_ACK.json')
