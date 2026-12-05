"""Shared pure failure classification and remaining-time transition rules."""
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Failure:
 kind: str
 closed: bool
 cpu_known: bool
 replay_allowed: bool=False

 def recoverable(self,metered):
  return self.closed and self.cpu_known and (metered or self.kind=='output_limit')

def classify(receipt,events=()):
 closed=receipt.get('resources_removed') is True and receipt.get('effective_configuration_verified') is True and receipt.get('isolation',{}).get('passed') is True
 cpu=all(type(receipt.get(k)) in (int,float) and math.isfinite(receipt[k]) and receipt[k]>=0 for k in ['CPU_seconds','relay_CPU_seconds'])
 if not closed:kind='containment_or_cleanup_unknown'
 elif not cpu:kind='cpu_unknown'
 elif receipt.get('timed_out'):kind='timeout'
 elif receipt.get('cancelled'):kind='cancelled'
 elif any(e.get('type')=='turn.failed' and 'max_output_tokens' in e.get('error',{}).get('message','') for e in events):kind='output_limit'
 elif receipt.get('passed'):kind='completed'
 else:kind='execution_or_reply_failure'
 return Failure(kind,closed,cpu)

def remaining_window(start,blocked_at,now):
 remaining=start['deadline']-blocked_at
 if not 0<remaining<start['deadline']-start['started_at']:raise ValueError('Invalid unused original admission time')
 return dict(remaining_admission_seconds=remaining,deadline=now+remaining,completion_grace_ends=now+remaining+900)
