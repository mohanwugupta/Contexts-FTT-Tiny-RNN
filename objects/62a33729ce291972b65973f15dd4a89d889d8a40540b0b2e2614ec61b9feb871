"""Host-only percentage usage mode; frozen numerical Store/source stays intact."""
import json
from research_search.common import identifier
from research_search.orchestration.store import Store
from research_search.orchestration.budget import usage


class PercentageUsageStore(Store):
    """Keep full usage accounting without an aggregate token or allocation cap.

    The inherited persisted limits retain their original numeric schema for the
    unchanged numerical workers. Only these two host LLM-accounting methods
    differ; CPU, deadline, optimizer and branch checks remain inherited.
    """
    def reserve_call(self,id,activity,maximum,speculative=True):
        if type(maximum) is not int or maximum<=0:
            raise ValueError('Positive reservation estimate required')
        with self.transaction():
            self.check()
            self.db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?)',
                            (identifier(id),activity,maximum,'reserved',None,None,None))
            self.event('agent_reserved',dict(id=id,maximum=maximum,usage_budget_mode='weekly_percentage'))

    def reconcile_call(self,id,reported):
        with self.transaction():
            row=self.db.execute('SELECT * FROM calls WHERE id=?',(id,)).fetchone()
            if row is None or row['status']=='reconciled':
                raise ValueError('Absent/already reconciled call')
            try:total,cached=usage(reported)
            except ValueError:
                self.db.execute("UPDATE calls SET status='unknown',raw=? WHERE id=?",(json.dumps(reported),id))
                if self.get('status') not in ['stopped','budget_exhausted']:
                    self.set('status','manual_checkpoint')
                self.event('usage_unknown',id)
                return
            self.db.execute("UPDATE calls SET status='reconciled',total=?,cached=?,raw=? WHERE id=?",
                            (total,cached,json.dumps(reported),id))
            self.event('usage_reported',dict(id=id,total=total,cached=cached,
                       reservation_overrun=total>row['reserved'],usage_budget_mode='weekly_percentage'))


def open_usage_store(directory,definition):
    limits=definition['limits'] if 'limits' in definition else None
    if definition.get('usage_budget_mode') is None:
        return Store(directory,limits)
    required=dict(usage_budget_mode='weekly_percentage',aggregate_token_cap=None,
                  percentage_budget_owner_approved=True,weekly_baseline=58,
                  owner_weekly_limit=95,stop_dispatch_percent=93,
                  weekly_max_percentage_points=37,weekly_cumulative_dispatch_stop=35)
    if definition.get('percentage_policy_version')=='weekly-total-ceiling-v2':
        approval=definition.get('weekly_limit_owner_approval') or {}
        previous=approval.get('inherited_allowance') or {}
        if any(type(previous.get(k)) not in [int,float] or previous[k]<0 for k in ['spent','last_percent']):raise ValueError('Inherited quota checkpoint required')
        if previous['last_percent']>100 or approval.get('total_weekly_ceiling')!=50 or definition.get('quota_provenance',{}).get('checkpoint')!=previous:raise ValueError('Approved total ceiling provenance required')
        ceiling=previous['spent']+max(0,50-previous['last_percent'])
        required.update(owner_weekly_limit=50,stop_dispatch_percent=48,weekly_max_percentage_points=ceiling,weekly_cumulative_dispatch_stop=max(0,ceiling-2))
    if any(key not in definition or definition[key]!=value for key,value in required.items()):
        raise ValueError('Explicit owner-approved percentage budget policy required')
    return PercentageUsageStore(directory,limits)
