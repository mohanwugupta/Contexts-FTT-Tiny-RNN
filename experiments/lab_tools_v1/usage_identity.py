"""Read-only exact call/reply reconciliation; equal counts are insufficient."""
import json,sqlite3
from collections import Counter
from pathlib import Path

def coverage(root,replies):
 root=Path(root).resolve();path=root/'data/campaign.sqlite';calls=[];issues=[];mapped=[];sources=[]
 if path.exists():
  with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
   db.row_factory=sqlite3.Row
   columns={r[1] for r in db.execute('pragma table_info(calls)')}
   if {'id','status','total','cached','raw'}<=columns:calls=[dict(r) for r in db.execute('select id,status,total,cached,raw from calls')]
   else:issues.append('Ledger lacks call identity/usage columns')
 else:issues.append('Ledger unavailable')
 byid={r['id']:r for r in calls}
 if len(byid)!=len(calls):issues.append('Duplicate ledger identities')
 for path,data in replies:
  cid=data.get('call_id');basis='explicit_call_id'
  if not cid:
   # Legacy mapping requires the retained request AND exact linked receipt;
   # a filename or equal token count alone is never sufficient.
   basis='retained_request_and_receipt';request=root/'requests'/(path.stem+'.json');ref=data.get('receipt')
   expected='calls/'+path.stem+'-exec/RECEIPT.json'
   try:
    if ref!=expected or request.is_symlink() or not request.is_file():raise ValueError()
    receipt=root/ref
    if receipt.is_symlink() or not receipt.resolve().is_relative_to(root) or not receipt.is_file():raise ValueError()
    cid=json.loads(request.read_text())['label']
    if cid!=path.stem:raise ValueError()
    sources.extend([request,receipt])
   except (OSError,ValueError,KeyError,TypeError):cid=None
  if not isinstance(cid,str) or not cid:
   issues.append('Unmapped reply: '+path.name);continue
  mapped.append(cid);row=byid.get(cid)
  if row is None:continue
  u=data.get('usage',{})
  try:
   raw=json.loads(row['raw'])
   for key in ['input_tokens','output_tokens']:
    if type(u.get(key)) is not int or u[key]<0 or u[key]!=raw[key]:raise ValueError()
   cached=u['cached_input_tokens']
   if type(cached) is not int or not 0<=cached<=u['input_tokens'] or cached!=raw['cached_input_tokens']:raise ValueError()
   total=raw.get('total_tokens',u['input_tokens']+u['output_tokens'])
   if type(total) is not int or total<u['input_tokens']+u['output_tokens'] or row['total']!=total or row['cached']!=cached:raise ValueError()
  except (ValueError,TypeError,KeyError):issues.append('Usage mismatch/unavailable: '+cid)
 counts=Counter(mapped);dups=sorted(k for k,v in counts.items() if v>1);missing=sorted(set(byid)-set(mapped));extra=sorted(set(mapped)-set(byid))
 complete=bool(calls) and not(issues or dups or missing or extra) and all(r['status']=='reconciled' for r in calls)
 return dict(complete=complete,duplicate_call_ids=dups,missing_call_ids=missing,extra_call_ids=extra,issues=issues,
   mapped_replies=len(mapped),ledger_calls=len(calls),sources=[str(p.relative_to(root)) for p in sources],
   definition='One reconciled call identity per usage-consistent reply; no count-only or filename-only fallback')
