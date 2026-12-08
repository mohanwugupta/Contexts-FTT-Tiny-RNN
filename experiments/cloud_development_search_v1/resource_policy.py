"""One immutable resource-policy definition; enforcement stays at each boundary."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ResourcePolicy:
 version: str
 ceiling: int
 dispatch_stop: int
 cumulative_ceiling: float
 cumulative_stop: float
 previous_percent: float|None=None
 previous_spent: float|None=None
 reset: int|None=None
 allocation: float|None=None
 instruction: str=''

 @staticmethod
 def _checkpoint(previous):
  if any(type(previous.get(k)) not in (int,float) or not math.isfinite(previous[k]) or previous[k]<0 for k in ['spent','last_percent']) or previous['last_percent']>100:raise ValueError('Inherited quota checkpoint required')
  return previous['last_percent'],previous['spent'],previous.get('reset')

 @classmethod
 def pair(cls,previous,allocation,instruction):
  percent,spent,reset=cls._checkpoint(previous)
  if not instruction or type(allocation) not in (int,float) or not math.isfinite(allocation) or not 0<=allocation<=max(0,73-percent):raise ValueError('Arm allocation exceeds total75percent ceiling')
  maximum=spent+max(0,75-percent)
  return cls('scaffolding-pair-75-v1',75,73,maximum,min(max(0,maximum-2),spent+allocation),percent,spent,reset,allocation,instruction)

 @classmethod
 def catalogue(cls,previous,instruction):
  percent,spent,reset=cls._checkpoint(previous)
  if not isinstance(instruction,str) or not instruction.strip():raise ValueError('Explicit owner eighty-percent authorization required')
  maximum=spent+max(0,80-percent)
  return cls('catalogue-total-80-v1',80,78,maximum,max(0,maximum-2),percent,spent,reset,max(0,78-percent),instruction)

 @classmethod
 def catalogue85(cls,previous,instruction):
  percent,spent,reset=cls._checkpoint(previous)
  if not isinstance(instruction,str) or not instruction.strip():raise ValueError('Explicit owner85percent authorization required')
  maximum=spent+max(0,85-percent)
  return cls('catalogue-total-85-v1',85,83,maximum,max(0,maximum-2),percent,spent,reset,max(0,83-percent),instruction)

 @classmethod
 def catalogue90(cls,previous,instruction):
  percent,spent,reset=cls._checkpoint(previous)
  if not isinstance(instruction,str) or not instruction.strip():raise ValueError('Explicit owner90percent authorization required')
  maximum=spent+max(0,90-percent)
  return cls('catalogue-total-90-v1',90,88,maximum,max(0,maximum-2),percent,spent,reset,max(0,88-percent),instruction)

 @classmethod
 def total(cls,previous):
  percent,spent,reset=cls._checkpoint(previous);maximum=spent+max(0,50-percent)
  return cls('weekly-total-ceiling-v2',50,48,maximum,max(0,maximum-2),percent,spent,reset)

 def fields(self):
  return dict(usage_budget_mode='weekly_percentage',aggregate_token_cap=None,percentage_budget_owner_approved=True,weekly_baseline=58,owner_weekly_limit=self.ceiling,stop_dispatch_percent=self.dispatch_stop,weekly_max_percentage_points=self.cumulative_ceiling,weekly_cumulative_dispatch_stop=self.cumulative_stop)

 def definition(self):
  d=self.fields();d['percentage_policy_version']=self.version
  if self.previous_percent is not None:
   previous=dict(spent=self.previous_spent,last_percent=self.previous_percent,reset=self.reset)
   approval=dict(total_weekly_ceiling=self.ceiling,inherited_allowance=previous)
   if self.instruction:approval.update(user_instruction=self.instruction,scope='Total weekly usage including other activity; catalogue-only, no allowance reset' if self.version in ['catalogue-total-80-v1','catalogue-total-85-v1','catalogue-total-90-v1'] else 'Total weekly usage including other activity; not75percent per arm')
   d.update(weekly_limit_owner_approval=approval,quota_provenance=dict(checkpoint=previous,no_allowance_reset=True))
  if self.allocation is not None:d['arm_additional_percentage_points']=self.allocation
  return d

 @classmethod
 def from_definition(cls,d):
  version=d.get('percentage_policy_version');approval=d.get('weekly_limit_owner_approval') or {};previous=approval.get('inherited_allowance') or {}
  if version in ['scaffolding-pair-75-v1','weekly-total-ceiling-v2','catalogue-total-80-v1','catalogue-total-85-v1','catalogue-total-90-v1']:
   if d.get('quota_provenance',{}).get('checkpoint')!=previous:raise ValueError('Approved total ceiling provenance required')
   p=cls.pair(previous,d.get('arm_additional_percentage_points'),approval.get('user_instruction')) if version=='scaffolding-pair-75-v1' else cls.catalogue(previous,approval.get('user_instruction')) if version=='catalogue-total-80-v1' else cls.catalogue85(previous,approval.get('user_instruction')) if version=='catalogue-total-85-v1' else cls.catalogue90(previous,approval.get('user_instruction')) if version=='catalogue-total-90-v1' else cls.total(previous)
   if approval.get('total_weekly_ceiling')!=p.ceiling:raise ValueError('Owner ceiling approval differs')
  else:p=cls(version or 'legacy-percentage-v1',95,93,37,35)
  if any(k not in d or d[k]!=v for k,v in p.fields().items()):raise ValueError('Explicit owner-approved percentage budget policy required')
  return p
