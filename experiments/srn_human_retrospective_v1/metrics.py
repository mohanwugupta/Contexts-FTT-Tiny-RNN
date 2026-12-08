"""Independent arithmetic over saved probabilities, with explicit seed units."""
import math,statistics
LABELS=[3,0,2,1,3,0,1]


def ce(probabilities):
 if len(probabilities)!=7:raise ValueError('Expected seven next-symbol observations')
 losses=[]
 for row,y in zip(probabilities,LABELS):
  if len(row)!=4 or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 or x>1 for x in row) or abs(sum(row)-1)>1e-5:raise ValueError('Invalid probability row')
  losses.append(-math.log(max(row[y],1e-300)))
 return statistics.fmean(losses)


def boundaries(rows):
 lookup={(r['block'],r['sequence']):r['loss'] for r in rows};out=[]
 if len(lookup)!=len(rows):raise ValueError('Duplicate primary coordinate')
 for b in range(2,11):
  if (b,2) in lookup and (b-1,10) in lookup:
   d=lookup[b,2]-lookup[b-1,10];out.append(dict(block=b,signed=d,absolute=abs(d)))
 return out


def late_gains(rows):
 valid=[r for r in rows if r['block']>=8 and r['active_context'] in ['A','B']]
 if not valid:return dict(active_gain=None,inactive_gain=None,inactive_negative=0)
 active=[r[r['active_context']+'_gain'] for r in valid];inactive=[r[('B' if r['active_context']=='A' else 'A')+'_gain'] for r in valid]
 return dict(active_gain=statistics.fmean(active),inactive_gain=statistics.fmean(inactive),inactive_negative=sum(v<0 for v in inactive))
