"""Content-identified saved-data reviews, explicit coverage, and durable conclusions."""
import ast,json,re,time
from pathlib import Path
from research_search.common import read,write,sha
from .contract import digest
from . import engine


def install(store):
 with store.transaction():
  store.db.execute('CREATE TABLE IF NOT EXISTS open_reviews(id TEXT PRIMARY KEY,at REAL,value TEXT NOT NULL)')


def _selection(request):
 return {k:request[k] for k in ['json_path','offset','limit','source_symbol','include_source','source_offset','source_limit'] if k in request}


def artifact_view(folder,name,request,max_chars=32000):
 if not isinstance(name,str):raise ValueError('Artifact name must be text')
 path=folder/name
 if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():raise ValueError('Unavailable artifact')
 raw=path.read_bytes();identity=sha(path)
 if path.suffix.lower() not in ['.json','.txt','.log','.csv','.md','.py']:
  return dict(sha256=identity,artifact=name,bytes=len(raw),complete=False,binary=True,next_action='Request a sandbox diagnostic that exports relevant numeric measurements as JSON'),identity
 text=raw.decode('utf-8',errors='replace')
 if path.suffix.lower()=='.json':
  obj=json.loads(text);route=request.get('json_path',[])
  if not isinstance(route,list) or any(type(k) not in [str,int] for k in route):raise ValueError('json_path must be an explicit list of keys/indices')
  try:
   for key in route:obj=obj[key]
  except (KeyError,IndexError,TypeError) as error:raise ValueError('Unavailable JSON section') from error
  offset=request.get('offset',0);limit=request.get('limit')
  if type(offset) is not int or offset<0 or limit is not None and (type(limit) is not int or not 1<=limit<=1000):raise ValueError('Invalid evidence page')
  total=len(obj) if isinstance(obj,list) else None
  if isinstance(obj,list) and (offset or limit is not None):obj=obj[offset:offset+(limit or 8)]
  packed=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
  complete=len(packed)<=max_chars
  if not complete:
   if isinstance(obj,dict):
    summary={}
    for key,value in obj.items():
     size=len(json.dumps(value,ensure_ascii=False))
     summary[key]=value if size<=1400 else dict(type=type(value).__name__,items=len(value) if isinstance(value,(dict,list)) else None,characters=size,fetch_json_path=route+[key])
    obj=summary
    if len(json.dumps(obj,ensure_ascii=False))>max_chars:obj=dict(available_key_count=len(summary),keys_preview=list(summary)[:50],content_omitted=True,next_action='Request a specific json_path from the original object')
   elif isinstance(obj,list):
    obj=obj[:min(8,len(obj))]
    while len(json.dumps(obj,ensure_ascii=False))>max_chars and len(obj)>1:obj=obj[:-1]
    if len(json.dumps(obj,ensure_ascii=False))>max_chars:obj=[dict(omitted_large_item=True,fetch_json_path=route+[offset])]
   else:obj=dict(type=type(obj).__name__,characters=len(packed),content_omitted=True)
  page=dict(json_path=route,offset=offset,total_items=total,returned_items=len(obj) if isinstance(obj,list) else None)
  return dict(sha256=identity,artifact=name,bytes=len(raw),complete=complete and not (total is not None and (offset or len(obj)<total)),content=obj,page=page,next_action=None if complete else 'Request json_path and optional offset/limit for complete sections; this is an explicit structured index, not a full report'),identity
 offset=request.get('offset',0);limit=request.get('limit',max_chars)
 if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=max_chars:raise ValueError('Invalid text evidence page')
 return dict(sha256=identity,artifact=name,bytes=len(raw),complete=offset==0 and len(text)<=limit,content=text[offset:offset+limit],offset=offset,total_characters=len(text)),identity


def _program_view(program,request,source_only=False):
 value={k:program[k] for k in ['id','hypothesis','alternative']};value['source_sha256']=engine.sha_source(program['source'])
 if source_only or request.get('include_source') or request.get('source_symbol'):
  source=program['source'];symbol=request.get('source_symbol')
  if symbol:
   if not isinstance(symbol,str):raise ValueError('source_symbol must be text')
   nodes=[n for n in ast.walk(ast.parse(source)) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==symbol]
   if len(nodes)!=1:raise ValueError('Source symbol must identify exactly one function/class')
   source=ast.get_source_segment(source,nodes[0])
  offset=request.get('source_offset',0);limit=request.get('source_limit',32000)
  if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=32000:raise ValueError('Invalid source evidence page')
  value.update(source=source[offset:offset+limit],source_complete=offset==0 and len(source)<=limit,source_symbol=symbol,source_offset=offset,source_total_characters=len(source))
 else:value['source_access']='Use include_source or source_symbol for an explicit source audit'
 return value


def _cache_key(program,identity,request):
 explicit=bool(request.get('reanalysis_reason'))
 focus=dict(question=request.get('question',''),reason=request.get('reanalysis_reason','')) if explicit else 'saved-evidence-summary'
 return digest(dict(source_sha256=engine.sha_source(program['source']),evidence_sha256=identity,selection=_selection(request),focus=focus))


def _put(root,store,key,value):
 write(Path(root)/'analysis_reviews'/(key+'.json'),value,True)
 with store.transaction():store.db.execute('INSERT OR IGNORE INTO open_reviews VALUES(?,?,?)',(key,value['at'],json.dumps(value)))


def analyze(root,store,plan,number,index,ask,history):
 row=store.db.execute('SELECT value FROM open_programs WHERE id=?',(plan['program'],)).fetchone()
 if row is None:raise ValueError('Unknown program for saved-evidence review')
 program=json.loads(row[0]);request=plan['request'];source_only=False
 if plan.get('parent') and request.get('artifact'):
  if request.get('history_round') is not None:raise ValueError('Select an artifact or a history round, not both')
  folder=engine.artifacts(root,plan['parent']);view,identity=artifact_view(folder,request['artifact'],request)
 elif request.get('history_round') is not None:
  selected=request['history_round']
  if type(selected) is not int or not 1<=selected<number:raise ValueError('Saved prior history round required')
  folder=Path(root)/'open_rounds'/str(selected);view,identity=artifact_view(folder,'RESULT.json',request)
 else:
  source_only=True;identity=engine.sha_source(program['source']);view=dict(kind='source_review',sha256=identity,complete=True)
 program_context=_program_view(program,request,source_only)
 if source_only:view['complete']=program_context.get('source_complete',True)
 key=_cache_key(program,identity,request);old=store.db.execute('SELECT value FROM open_reviews WHERE id=?',(key,)).fetchone()
 if old:
  value=json.loads(old[0]);asked=request.get('question','');different=bool(asked and asked!=value.get('question'))
  return dict(action='analyze',review=value['review'],review_reused=True,evidence_id=key,evidence_sha256=identity,review_origin_round=value['round'],evidence_complete=value['evidence_complete'],requested_focus_not_reassessed=different,next_action='Use a specific question and reanalysis_reason for genuinely new analysis' if different else None)
 from .manager import compact_history
 context=dict(plan=plan,program=program_context,saved_artifact_untrusted=view,history=compact_history(history,max_chars=6000))
 review=ask('open_review_'+str(index),context,number)
 value=dict(at=time.time(),round=number,role='open_review_'+str(index),program=program['id'],program_source_sha256=engine.sha_source(program['source']),question=request.get('question',''),evidence_sha256=identity,evidence_complete=view['complete'],selection=_selection(request),review=review)
 _put(root,store,key,value)
 return dict(action='analyze',review=review,review_reused=False,evidence_id=key,evidence_sha256=identity,evidence_complete=view['complete'])


def memory(store,max_chars=8000):
 values=[]
 for row in store.db.execute('SELECT id,value FROM open_reviews ORDER BY at DESC LIMIT 8'):
  value=json.loads(row['value']);review=value['review'];item={k:value[k] for k in ['round','program','evidence_complete','evidence_sha256']};item['evidence_id']=row['id'];item['review']={k:str(review.get(k,''))[:limit] for k,limit in [('assessment',1100),('next_test',800),('uncertainties',500)]};values.append(item)
  if len(json.dumps(values))>max_chars:values.pop();break
 return values


def prime_historical_reviews(root,store):
 """Index only historical reviews that actually received the entire artifact."""
 count=0
 paths=sorted((Path(root)/'calls').glob('round-*-open_review_*-request.json'),key=lambda p:p.stat().st_mtime,reverse=True)
 for path in paths:
  label=path.name[:-len('-request.json')];reply=Path(root)/'replies'/(label+'.json')
  if not reply.exists():continue
  try:
   match=re.match(r'round-(\d+)-(open_review_\d+)$',label)
   if not match:continue
   phase=Path(root)/'open_rounds'/str(int(match[1]))/(match[2]+'.json')
   if not phase.exists() or read(phase).get('reply')!=read(reply):continue
   context=read(path)['context'];plan=context['plan'];request=plan['request'];program=context['program'];original=context.get('saved_artifact_untrusted')
   if not isinstance(original,str) or not plan.get('parent') or not request.get('artifact'):continue
   folder=engine.artifacts(root,plan['parent']);view,identity=artifact_view(folder,request['artifact'],request)
   artifact=folder/request['artifact']
   if artifact.read_text()!=original or not view['complete']:continue
   key=_cache_key(program,identity,request)
   if store.db.execute('SELECT 1 FROM open_reviews WHERE id=?',(key,)).fetchone():continue
   match=re.match(r'round-(\d+)-',label)
   value=dict(at=path.stat().st_mtime,round=int(match[1]),role=label,program=program['id'],program_source_sha256=engine.sha_source(program['source']),question=request.get('question',''),evidence_sha256=identity,evidence_complete=True,selection=_selection(request),review=read(reply),historical_exact_content=True)
   _put(root,store,key,value);count+=1
  except (ValueError,KeyError,OSError,TypeError):continue
 return count
