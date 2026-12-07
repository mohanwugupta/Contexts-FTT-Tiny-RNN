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
 return {k:request[k] for k in ['files','json_path','offset','limit','source_symbol','include_source','source_offset','source_limit','source_symbols','include_helpers','catalog_offset','saved_behavior_query','comparison','followup_owner_id'] if k in request}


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
    if len(json.dumps(obj,ensure_ascii=False))>max_chars:
     item=obj[0];where=route+[offset]
     fields={}
     if isinstance(item,dict):
      for key,value in item.items():
       size=len(json.dumps(value,ensure_ascii=False))
       fields[key]=value if size<=1400 else dict(type=type(value).__name__,characters=size,fetch_json_path=where+[key])
     index=dict(omitted_large_item=True,fetch_json_path=where,fields=fields)
     if len(json.dumps(index,ensure_ascii=False))>max_chars:index=dict(omitted_large_item=True,fetch_json_path=where,keys_preview=list(fields)[:50],next_action='Select the item then an explicit field')
     obj=[index]
   else:obj=dict(type=type(obj).__name__,characters=len(packed),content_omitted=True)
  page=dict(json_path=route,offset=offset,total_items=total,returned_items=len(obj) if isinstance(obj,list) else None)
  return dict(sha256=identity,artifact=name,bytes=len(raw),complete=complete and not (total is not None and (offset or len(obj)<total)),content=obj,page=page,next_action=None if complete else 'Request json_path and optional offset/limit for complete sections; this is an explicit structured index, not a full report'),identity
 offset=request.get('offset',0);limit=request.get('limit',max_chars)
 if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=max_chars:raise ValueError('Invalid text evidence page')
 return dict(sha256=identity,artifact=name,bytes=len(raw),complete=offset==0 and len(text)<=limit,content=text[offset:offset+limit],offset=offset,total_characters=len(text)),identity


def artifact_bundle(folder,request):
 """Explicit bounded retrieval; a file request must never become source review."""
 names=request.get('files')
 if not isinstance(names,list) or not 1<=len(names)<=8 or any(not isinstance(n,str) for n in names) or len(set(names))!=len(names):raise ValueError('files requires 1..8 unique artifact names')
 manifest=read(folder.parent/'ARTIFACTS.json');views={};identities={}
 for name in names:
  path=folder/name
  if name not in manifest or path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():raise ValueError('Unavailable artifact: '+name)
  if sha(path)!=manifest[name]:raise ValueError('Artifact hash mismatch: '+name)
  views[name],identities[name]=artifact_view(folder,name,request,max_chars=24000//len(names))
 identity=digest(dict(parent_job=folder.parent.name,artifacts=identities))
 return dict(kind='artifact_bundle',sha256=identity,artifacts=views,complete=all(v['complete'] for v in views.values()),next_action='Use artifact plus json_path/offset/limit to retrieve indexed sections; listed files are not automatically complete'),identity


def _program_view(program,request,source_only=False):
 value={k:program[k] for k in ['id','hypothesis','alternative']};value['source_sha256']=engine.sha_source(program['source'])
 if request.get('source_symbols') is not None:
  source=program['source'];symbols=request['source_symbols']
  if not isinstance(symbols,list) or not symbols or len(symbols)>8 or any(not isinstance(s,str) for s in symbols):raise ValueError('source_symbols requires1..8 names')
  tree=ast.parse(source);nodes={}
  for n in tree.body:
   if isinstance(n,(ast.FunctionDef,ast.ClassDef)):
    nodes[n.name]=n
   elif isinstance(n,ast.Assign) and isinstance(n.value,ast.Name) and n.value.id in nodes:
    for target in n.targets:
     if isinstance(target,ast.Name):nodes[target.id]=nodes[n.value.id]
  queue=list(dict.fromkeys(symbols));sections={};omitted=[];used=0
  for name in queue:
   if name not in nodes:raise ValueError('Unavailable source symbol: '+name)
   node=nodes[name];text=ast.get_source_segment(source,node)
   if used+len(text)>32000:omitted.append(name);continue
   sections[name]=dict(source=text,complete=True,first_line=node.lineno,last_line=node.end_lineno);used+=len(text)
   if request.get('include_helpers'):
    for call in ast.walk(node):
     if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in nodes and call.func.id not in queue:queue.append(call.func.id)
  value.update(source_sections=sections,source_bundle_complete=not omitted,source_complete=not omitted,omitted_symbols=omitted,source_index=[dict(name=n,characters=len(ast.get_source_segment(source,node)),first_line=node.lineno,last_line=node.end_lineno) for n,node in list(nodes.items())[:100]],coverage='Complete returned lexical bindings only. Latest top-level definitions and direct name aliases are followed; conditional assignments, dynamic rebinding and other globals remain unverified.')
 elif source_only or request.get('include_source') or request.get('source_symbol'):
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
 if any(k in plan.get('request',{}) for k in ['table_query','diagnostic_query','literature_query']):
  from .evidence_service import analyze_query
  return analyze_query(root,plan)
 row=store.db.execute('SELECT value FROM open_programs WHERE id=?',(plan['program'],)).fetchone()
 if row is None:raise ValueError('Unknown program for saved-evidence review')
 program=json.loads(row[0]);request=dict(plan['request']);source_only=False
 if not request.get('question') and request.get('analysis_task'):request['question']=request['analysis_task']
 if request.get('saved_behavior_query') is not None:
  from .evidence_registry import enabled as deterministic_enabled
  from experiments.lab_tools_v1.behavior_query import specification
  if not deterministic_enabled(root):raise ValueError('Typed saved behavior requires a future deterministic-analysis preparation')
  selected=specification(request['saved_behavior_query'])
  if selected['job_id']!=plan.get('parent'):raise ValueError('Saved behavior request must match parent job')
  identity=digest(selected);view=dict(kind='explicit_saved_behavior_request',sha256=identity,complete=False,notice='Complete selected computation supplied separately in owned evidence/analysis_state; source review is not requested.')
 elif request.get('files') is not None:
  if not plan.get('parent') or request.get('artifact') or request.get('history_round') is not None:raise ValueError('Multi-file retrieval requires one parent job and no other artifact selector')
  folder=engine.artifacts(root,plan['parent'])
  if request.get('artifact_directory') is not None and request['artifact_directory']!=str(folder.relative_to(root)):raise ValueError('Artifact directory differs from parent job')
  view,identity=artifact_bundle(folder,request)
 elif request.get('artifact_directory') is not None:
  raise ValueError('Artifact directory requires explicit files; source-only fallback is prohibited')
 elif plan.get('parent') and request.get('artifact'):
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
 if old and json.loads(old[0]).get('review',{}).get('analysis_status')!='working':
  value=json.loads(old[0]);asked=request.get('question','');different=bool(asked and asked!=value.get('question'))
  return dict(action='analyze',review=value['review'],review_reused=True,evidence_id=key,evidence_sha256=identity,review_origin_round=value['round'],evidence_complete=value['evidence_complete'],requested_focus_not_reassessed=different,next_action='Use a specific question and reanalysis_reason for genuinely new analysis' if different else None)
 from .manager import compact_history
 context=dict(plan=plan,program=program_context,saved_artifact_untrusted=view,history=compact_history(history,max_chars=6000))
 context['review_purpose']=dict(question=request.get('question'),decision_it_informs=plan.get('reason'),reanalysis_reason=request.get('reanalysis_reason'),instruction='Answer this decision-relevant uncertainty from the supplied evidence; state what action follows. Reuse resolved conclusions. Missing rationale is a soft planning concern, not an evidence rejection or scientific gate.')
 if plan.get('parent'):
  job=store.db.execute('SELECT id,program,mode,parent,status,request FROM open_jobs WHERE id=?',(plan['parent'],)).fetchone()
  folder=engine.artifacts(root,plan['parent']);manifest=read(folder.parent/'ARTIFACTS.json')
  offset=request.get('catalog_offset',0)
  if type(offset) is not int or offset<0:raise ValueError('Invalid catalog offset')
  context['saved_execution']=dict(job={k:job[k] for k in ['id','program','mode','parent','status']} if job else None,request_untrusted_preview=job['request'][:6000] if job else None,request_complete=bool(job and len(job['request'])<=6000),artifact_count=len(manifest),catalog_offset=offset,artifact_catalog=[dict(name=n,sha256=h,bytes=(folder/n).stat().st_size) for n,h in sorted(manifest.items())[offset:offset+50]],next_action='Use catalog_offset for additional filenames; artifacts are not loaded merely by listing them')
 definition=read(Path(root)/'definition.json') if (Path(root)/'definition.json').exists() else {}
 if definition.get('analysis_owner_version')=='analysis-owner-v1':
  from .analysis_owner import assign,run_question
  owned=assign(root,plan,context,evidence_identity=identity)
  owned=run_question(root,owned['id'],number,ask,store=store)
  review=dict(assessment=owned['working_notes'],next_test='See owned report for next action; PI retains experimental decisions',uncertainties='; '.join(owned['missing_evidence']),analysis_owner_id=owned['id'],analysis_status=owned['status'],verdict=owned['verdict'],report_sources=owned['reports'])
 else:review=ask('open_review_'+str(index),context,number)
 value=dict(at=time.time(),round=number,role='open_review_'+str(index),program=program['id'],program_source_sha256=engine.sha_source(program['source']),question=request.get('question',''),evidence_sha256=identity,evidence_complete=view['complete'],selection=_selection(request),review=review)
 if review.get('analysis_status')!='working':_put(root,store,key,value)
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
