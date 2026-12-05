"""Full-precision query delivery through existing frozen inbox packets.

No model calls, scientific judgments, execution, network or ledger mutations.
"""
import hashlib,json,sqlite3,time
from pathlib import Path
from research_search.common import read,write,sha
from . import records
from .contract import digest

VERSION='structured-evidence-delivery-v1'
SOFT_TARGET_BYTES=48*1024

def pack_result(result,offset=0,target_bytes=SOFT_TARGET_BYTES):
 rows=result['rows'];columns=list(dict.fromkeys(k for row in rows for k in row))
 if type(offset) is not int or not 0<=offset<=len(rows):raise ValueError('Invalid delivery offset')
 def payload(stop):
  done=stop==len(rows)
  return dict(version=VERSION,table=result['table'],columns=columns,rows=[[r.get(c) for c in columns] for r in rows[offset:stop]],slice_row_offset=offset,next_slice_row_offset=stop if not done else None,requested_slice_rows=len(rows),requested_slice_complete=done,dataset_rows=result['total_rows'],dataset_query_offset=result['offset'],dataset_complete=bool(result.get('complete')) and result['offset']==0 and done,dataset_next_offset=result['offset']+len(rows) if result['offset']+len(rows)<result['total_rows'] else None,source_identity=result['source_identity'],result_identity=result.get('identity'),query=result.get('query'),source_table_rows=result.get('source_table_rows'),filter_diagnostics=result.get('filter_diagnostics',[]),dataset_scope='Matching requested filters/aggregation; not necessarily all raw observations',full_precision=True,nested_values_preserved=True,soft_target_exceeded=False)
 low=offset+1 if offset<len(rows) else offset;high=len(rows);best=low
 while low<=high:
  middle=(low+high)//2
  if len(json.dumps(payload(middle),ensure_ascii=False,separators=(',',':')).encode())<=target_bytes:best=middle;low=middle+1
  else:high=middle-1
 value=payload(best)
 value['soft_target_exceeded']=len(json.dumps(value,ensure_ascii=False,separators=(',',':')).encode())>target_bytes
 return value

def _safe(root,path):
 p=root/path
 if p.is_symlink() or not p.resolve().is_relative_to(root):raise ValueError('Unsafe delivery source')
 return p

def _acks(root,base):
 """Require successful reconciled PI reply plus exact frozen and actual input."""
 if not (root/'data/campaign.sqlite').exists():return {}
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:statuses=dict(db.execute('select id,status from calls'))
 found={}
 for reply_path in sorted((root/'replies').glob('*open_pi.json')):
  label=reply_path.stem
  if statuses.get(label)!='reconciled':continue
  request_path=root/'requests'/(label+'.json');packet_path=root/'communication/packets'/(label+'.json')
  if not request_path.exists() or not packet_path.exists():continue
  request=read(request_path);prompt=request.get('prompt','')
  if request.get('label')!=label or request.get('prompt_sha256')!=hashlib.sha256(prompt.encode()).hexdigest():continue
  reply=read(reply_path).get('reply',{});ids=reply.get('addressed_message_ids',[])
  if not isinstance(ids,list):continue
  try:actual=json.JSONDecoder().raw_decode(prompt.split('OWNER MESSAGES ',1)[1].lstrip())[0]
  except (ValueError,IndexError,TypeError):continue
  if not isinstance(actual,list):continue
  actual={m.get('id'):m for m in actual if isinstance(m,dict)}
  for message in read(packet_path).get('messages',[]):
   mid=message.get('id');page_id=message.get('delivery_page_id')
   if not page_id or mid not in ids or actual.get(mid)!=message:continue
   path=base/'pages'/(page_id+'.json')
   if not path.exists():continue
   page=records.unseal(path)
   if page['message']!={k:v for k,v in message.items() if k in ['text','structured_evidence','delivery_page_id']}:continue
   found.setdefault(page_id,dict(label=label,message_id=mid,reply_sha256=sha(reply_path),request_sha256=sha(request_path),packet_sha256=sha(packet_path),meaning='Explicit transport acknowledgement, not scientific interpretation or endorsement.'))
 return found

def deliver(root,queries,target_bytes=SOFT_TARGET_BYTES):
 root=Path(root).resolve();base=root/'research_records/evidence_delivery_v1';base.mkdir(parents=True,exist_ok=True)
 current=base/'CURRENT.json'
 state=records.unseal(_safe(root,read(current)['source'])) if current.exists() else dict(version=VERSION,known=[],streams={},activation_at=time.time())
 streams=state['streams'];acks=_acks(root,base)
 for stream in streams.values():
  pid=stream.get('pending_page')
  if pid and pid in acks:
   page=records.unseal(base/'pages'/(pid+'.json'));p=page['message']['structured_evidence']
   stream['cursor']=p['slice_row_offset']+len(p['rows']);stream['done']=p['requested_slice_complete'];stream['pending_page']=None
   records.seal(base/'acknowledgements'/(pid+'.json'),acks[pid])
 entries=sorted(queries.items(),key=lambda kv:(kv[1]['at'],kv[0]))
 initial=not current.exists()
 for key,item in entries[-4:] if initial else entries:
  signature=digest(dict(key=key,path=item['path'],engine=item.get('engine_version')))
  if signature in state['known']:continue
  answer_path=_safe(root,item['path']);answer=records.unseal(answer_path)
  result=answer.get('result')
  if result is None:
   result=dict(identity=digest(answer),table='query_error',rows=[dict(error=answer.get('error','Unavailable result'))],total_rows=1,offset=0,complete=True,source_identity='query-error')
  logical=result['identity']
  existing=next((s for s in streams.values() if s['result_identity']==logical and not s['done']),None)
  if existing:
   if key not in existing['query_ids']:existing['query_ids'].append(key)
  else:
   streams[signature]=dict(answer_path=item['path'],answer_sha256=sha(answer_path),query_ids=[key],result_identity=logical,cursor=0,done=False,pending_page=None,created_at=item['at'],error_result=answer.get('error'))
 if initial:state['legacy_not_auto_replayed']=max(0,len(entries)-4)
 state['known']=list(dict.fromkeys(state['known']+[digest(dict(key=k,path=v['path'],engine=v.get('engine_version'))) for k,v in entries]))
 pending=sorted(((k,s) for k,s in streams.items() if not s['done']),key=lambda kv:(kv[1]['created_at'],kv[0]))[:4]
 messages={}
 for index,(stream_id,stream) in enumerate(pending):
  if stream['pending_page']:
   page=records.unseal(base/'pages'/(stream['pending_page']+'.json'))
  else:
   source=_safe(root,stream['answer_path'])
   if sha(source)!=stream['answer_sha256']:raise ValueError('Immutable query answer changed')
   answer=records.unseal(source);result=answer.get('result')
   if result is None:result=dict(identity=digest(answer),table='query_error',rows=[dict(error=answer.get('error','Unavailable result'))],total_rows=1,offset=0,complete=True,source_identity='query-error')
   p=pack_result(result,stream['cursor'],max(1,target_bytes//max(1,len(pending))))
   p.update(query_ids=stream['query_ids'],query_answer=stream['answer_path'],query_answer_sha256=stream['answer_sha256'],coverage_notice='All rows in this requested slice are retained in the hash-verified export. This page preserves exact values; prior acknowledged pages are separate. Dataset coverage and slice delivery are distinct. Acknowledgement advances delivery only.')
   page_id=digest(dict(stream=stream_id,payload=p))
   message=dict(text='COMPUTED QUERY DATA: '+result['table']+'. Exact numerical values are in structured_evidence.columns and rows below. '+('This completes delivery of the requested slice.' if p['requested_slice_complete'] else 'More rows in this slice follow automatically after the PI includes this message id in addressed_message_ids; no new query or model reviewer is needed.')+' This acknowledges receipt, not scientific agreement. Full original answer: '+stream['answer_path'],structured_evidence=p,delivery_page_id=page_id)
   page=dict(version=VERSION,stream_id=stream_id,message=message)
   records.seal(base/'pages'/(page_id+'.json'),page);stream['pending_page']=page_id
  messages['answer'+str(index)]=page['message']
 snapshot=base/'snapshots'/(digest(state)+'.json');records.seal(snapshot,state)
 write(current,dict(version=VERSION,source=str(snapshot.relative_to(root)),sha256=sha(snapshot),pending_streams=sum(not s['done'] for s in streams.values()),acknowledged_pages=len(acks)))
 return dict(messages=messages,source=str(snapshot.relative_to(root)),pending_streams=sum(not s['done'] for s in streams.values()),acknowledged_pages=len(acks),model_calls=0,numerical_jobs=0,ledger_mode='ro',scientific_resolution='unassessed')
