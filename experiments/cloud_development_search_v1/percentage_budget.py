"""Host-only percentage usage mode; frozen numerical Store/source stays intact."""
import json,math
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
    from .resource_policy import ResourcePolicy
    ResourcePolicy.from_definition(definition)
    return PercentageUsageStore(directory,limits)
