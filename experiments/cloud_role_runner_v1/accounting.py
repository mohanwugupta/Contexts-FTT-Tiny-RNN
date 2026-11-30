"""Provider event validation reuses the repaired native assessor unchanged."""
from experiments.research_search_pilot_v2.events import assess as native_assess

def assess(events,returncode,reservation,timed_out=False,*,enforce_reservation=True):
 result=native_assess(dict(returncode=returncode,timed_out=timed_out,cancelled=False),events,reservation if enforce_reservation else float('inf'))
 result['reservation_overrun']=result.get('reported_tokens') is not None and result['reported_tokens']>reservation
 return result
