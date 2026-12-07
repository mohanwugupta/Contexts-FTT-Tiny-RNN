"""Durable requested operations, answers and cursors; no scientific decisions."""
from .contract import digest

def remember(state,item):
 command=item.get('request',{});kind=command.get('kind')
 if not kind or kind=='help':return
 data=item.get('data') or {};steps=state.setdefault('analysis_steps',{});coverage=None
 for part in data.get('content',[]) if isinstance(data.get('content'),list) else []:
  if not isinstance(part,dict):continue
  route=part.get('json_path',[]);value=part.get('value')
  if route==[] and isinstance(value,dict):coverage=value.get('coverage')
  elif route==['coverage']:coverage=value

 steps[digest(command)]=dict(command=command,evidence_id=item['id'],source=item.get('retained_source'),sha256=item.get('retained_sha256'),
     result_status='error' if item.get('error') else 'available',error=item.get('error'),transport_complete=data.get('complete',data.get('requested_slice_complete')),computation_coverage=coverage,next_command=data.get('next_command'),
     coverage_notice=data.get('coverage'),source_identity=item.get('source_identity'))

def view(state):
 return dict(requested_operation=state.get('analysis_spec'),operations=list(state.get('analysis_steps',{}).values()),
     unresolved_requirements=state.get('missing_evidence',[]),
     notice='Deterministic operation/coverage memory, not a scientific conclusion. Exact cursor commands and hash-linked answers survive later help turns. Reuse results; change selectors/windows explicitly when needed.')


def metered(root,state,command,index,store,execute):
 """Reuse the existing CPU ledger for deterministic host work, including errors."""
 if store is None:return execute(root,state,command,index)
 import time
 from pathlib import Path
 from . import records
 key='analysis-host-'+digest(dict(question=state['id'],turn=state['turn'],command=command,index=index))[:32]
 if store.db.execute('select 1 from cpu where id=?',(key,)).fetchone():raise ValueError('Existing host operation receipt requires inspection; no blind retry')
 totals=store.totals();remaining=store.limits['cpu_seconds']-totals['cpu_seconds']-totals['reserved_cpu_seconds']
 store.reserve_cpu(key,remaining);start=time.process_time();status='error'
 try:
  result=execute(root,state,command,index);status='completed';return result
 finally:
  cost=time.process_time()-start
  # A hard process interruption leaves the reservation held; no CPU is guessed.
  store.reconcile_cpu(key,cost)
  records.seal(Path(root)/'research_records/analysis_owner_v1'/state['id']/'artifacts/host_operations'/(key+'.json'),dict(operation_id=key,status=status,CPU_seconds=cost,request=command,no_model_or_numerical_job=True))
