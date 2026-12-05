"""Descriptive spans; wall remainder is explicitly unattributed, never model CPU."""
def summarize(receipts,total_wall_seconds,authentication_wall_seconds=None):
 operations={}
 for mode,r in receipts.items():
  names=['setup_wall_seconds','execution_wall_seconds','cleanup_wall_seconds','wall_seconds']
  operations[mode]={k:r.get(k) for k in names}
  operations[mode]['CPU_seconds']=r.get('CPU_seconds')
  operations[mode]['relay_CPU_seconds']=r.get('relay_CPU_seconds')
 measured=sum(r.get('wall_seconds') or 0 for r in receipts.values())
 remainder=total_wall_seconds-measured-(authentication_wall_seconds or 0)
 return dict(version='role-transport-timing-v1',wall_seconds=total_wall_seconds,authentication_wall_seconds=authentication_wall_seconds,operations=operations,unattributed_wall_seconds=remainder,notice='Observed spans only; no credential contents, monetary cost, scientific value or speedup inferred. CPU and wall are distinct; unknown durations stay null.')
