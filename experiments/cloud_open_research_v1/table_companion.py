"""Live inbox adapter for saved-data tables; no model, training or ledger writes."""
import argparse,json,os,sqlite3,time,shutil,contextlib,csv,io,tempfile,hashlib
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.queue import worker_lock
from .contract import digest
from . import records
from .evidence_tables import build,query,save,VERSION,TABLES

_CACHE={}
QUERY_VERSION='saved-query-v4'


def cached(root,path):
 p=root/path;fingerprint=(p.stat().st_mtime_ns,p.stat().st_size)
 old=_CACHE.get(str(p))
 if old and old[0]==fingerprint:value=old[1]
 else:
  value=records.unseal(p);_CACHE[str(p)]=(fingerprint,value)
 for name,expected in value['sources'].items():
  folder=root/'open_attempts'/value['job_id']/'artifacts';source=folder/name
  if source.is_symlink() or not source.resolve().is_relative_to(folder.resolve()) or sha(source)!=expected:raise ValueError('Source artifact hash changed after extraction')
 return value


QUERY_HELP='Read-only query tool: emit action="defer", request_json={"table_query":{"job_id":"<saved job id>","table":"trials","columns":["trial_id","seed","final_A","final_B"],"limit":8}}. This means a JSON OBJECT STRING in the normal plan. The analysis companion returns computed data in a later inbox packet without a reviewer/model or training call. Tables:trials,blocks,phases,switches,controls,interventions. Use where=[{"field":"seed","op":"eq","value":0}],group_by and aggregates=[{"field":"final_A","op":"mean","as_name":"mean_A"}],offset/limit. Existing analyze reviews still work but are unnecessary for arithmetic. Full CSV/JSON and provenance remain saved.'


def export_query(root,result):
 base=Path(root)/'research_records/evidence_tables_v1/query_exports'/result['identity'];base.mkdir(parents=True,exist_ok=True)
 path=base/'RESULT.json'
 if not path.exists():records.seal(path,result)
 else:records.unseal(path)
 csv_path=base/'ROWS.csv'
 if not csv_path.exists():
  fields=list(dict.fromkeys(k for r in result['rows'] for k in r));buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=fields);writer.writeheader()
  for r in result['rows']:writer.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in r.items()})
  payload=buffer.getvalue().encode();fd,temporary=tempfile.mkstemp(prefix='.pending-',dir=base)
  try:
   with os.fdopen(fd,'wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
   try:os.link(temporary,csv_path)
   except FileExistsError:
    if sha(csv_path)!=hashlib.sha256(payload).hexdigest():raise ValueError('Immutable query CSV changed')
  finally:Path(temporary).unlink(missing_ok=True)
 return dict(json=str(path.relative_to(root)),csv=str(csv_path.relative_to(root)),rows=len(result['rows']),json_sha256=sha(path),csv_sha256=sha(csv_path))


def packed(result,budget=1200):
 rows=result['rows'];all_columns=list(rows[0]) if rows else []
 columns=[k for k in all_columns if not any(isinstance(r.get(k),(dict,list)) for r in rows)]
 omitted=[k for k in all_columns if k not in columns]
 def display(v):return float(format(v,'.7g')) if type(v) is float else v
 values=[[display(r.get(k)) for k in columns] for r in rows]
 def render(count):
  packet=dict(table=result['table'],columns=columns,rows=values[:count],total_rows=result['total_rows'],full_result_rows=len(rows),query_complete=result['complete'],offset=result['offset'],complete=result['complete'] and count==len(rows) and not omitted,source_identity=result['source_identity'],omitted_complex_columns=omitted,returned_rows=count,next_offset=result['offset']+count if result['offset']+count<result['total_rows'] else None,display_rounded=True)
  return json.dumps(packet,separators=(',',':'))
 # Search preview length logarithmically; serializing every descending prefix
 # becomes quadratic once full scientific tables are no longer truncated.
 low,high=0,len(values);best=None
 while low<=high:
  middle=(low+high)//2;text=render(middle)
  if len(text)<=budget:best=text;low=middle+1
  else:high=middle-1
 if best is not None:return best
 numeric=result.get('analysis_summary',{}).get('numeric',{})
 fields=[k for k in ['A_gain','B_gain','signed','absolute','active_gain','inactive_gain','loss','selectivity'] if k in numeric]
 profile={k:{x:display(numeric[k][x]) for x in ['n','mean','min','max']} for k in fields[:1]}
 packet=dict(table=result['table'],total_rows=result['total_rows'],full_result_rows=len(rows),returned_rows=0,next_offset=result['offset'],analysis_summary=profile,notice='Full computation/export succeeded. Select columns or aggregate for compact display.')
 return json.dumps(packet,separators=(',',':'))


def publish(root,texts,*,already_locked=False):
 """Version active companion messages; preserve retired content and role packets."""
 from experiments.cloud_development_search_v1.messaging import _lock,_atomic
 journal=Path(root)/'research_records/evidence_tables_v1/messages_retired';journal.mkdir(parents=True,exist_ok=True)
 desired={'evtbl-'+name+'-'+digest(value)[:12]:(dict(value) if isinstance(value,dict) else dict(text=value)) for name,value in texts.items()}
 if any(not isinstance(v.get('text'),str) or len(v['text'])>3000 for v in desired.values()):raise ValueError('Companion text heading exceeds bound; scientific payloads are separate')
 with (contextlib.nullcontext(Path(root)/'communication') if already_locked else _lock(root)) as folder:
  messages=folder/'messages';messages.mkdir(exist_ok=True)
  for path in messages.glob('evtbl-*.json'):
   if path.stem not in desired:
    archived=journal/(path.stem+'.json')
    if archived.exists():
     if sha(path)!=sha(archived):raise ValueError('Retired message identity changed')
     path.unlink()
    else:os.replace(path,archived)
  for identity,body in desired.items():
   path=messages/(identity+'.json')
   if not path.exists():_atomic(path,dict(id=identity,at=time.time(),target='all',request_report=False,kind='guidance',persistent=True,**{k:v for k,v in body.items() if k in ['text','structured_evidence','delivery_page_id']}))
 return list(desired)


def _backlog(root):
 rows=[]
 for p in sorted((Path(root)/'analysis_reviews').glob('*.json')):
  if p.is_symlink():raise ValueError('Unsafe review record')
  a=read(p);review=a.get('review',{});rows.append(dict(review_id=p.stem,source=str(p.relative_to(root)),sha256=sha(p),round=a.get('round'),program=a.get('program'),question=a.get('question',''),evidence_complete=a.get('evidence_complete'),assessment=str(review.get('assessment',''))[:500],next_test=str(review.get('next_test',''))[:500],scientific_closure='not inferred from review or inclusion; coordinator assessment remains authoritative'))
 return rows


def cycle(root,structured=False):
 from experiments.cloud_development_search_v1.messaging import _lock
 # Synchronize all companion file publication, including atomic temporaries,
 # with the already-deployed scientific backup lock.
 with _lock(Path(root).resolve()):return _cycle(root,structured)


def _cycle(root,structured=False):
 root=Path(root).resolve();base=root/'research_records/evidence_tables_v1';base.mkdir(parents=True,exist_ok=True);started=time.process_time();old=read(base/'COMPANION.json') if (base/'COMPANION.json').exists() else dict(jobs={},queries={},errors={});jobs=dict(old.get('jobs',{}));queries=dict(old.get('queries',{}));errors=dict(old.get('errors',{}));data={}
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;rows=[dict(r) for r in db.execute("select id,program,mode,status from open_jobs where status in ('completed','failed') and mode!='evaluate' order by rowid")]
 for row in rows:
  jid=row['id'];manifest=root/'open_attempts'/jid/'ARTIFACTS.json';identity=sha(manifest) if manifest.exists() else 'unavailable'
  prior=jobs.get(jid)
  if prior and prior['manifest_sha256']==identity and prior.get('extractor_version')==VERSION:
   data[jid]=cached(root,prior['table_record']);continue
  try:
   if not manifest.exists():
    if row['status']!='failed':raise ValueError('Completed job lacks artifact manifest')
    # Retain the execution failure explicitly; no fabricated measurements.
    value=dict(version=VERSION,identity=digest(dict(job_id=jid,status='failed',manifest=None)),job_id=jid,program=row['program'],tables={k:[] for k in TABLES},sources={},warnings=['Failed job: no published JSON measurements'],coverage=dict(trials=0),provenance='Execution failure is retained, not a scientific falsification.')
    value['tables']['trials']=[dict(job_id=jid,trial_id='unavailable',program=row['program'],status='failed',final_A=None,final_B=None,measurement_status='no_published_artifacts',source={})]
   else:value=build(root,jid,program=row['program'],status=row['status'])
   path=save(root,value);data[jid]=value;errors.pop(jid,None);jobs[jid]=dict(manifest_sha256=identity,table_record=str(path.relative_to(root)),identity=value['identity'],extractor_version=VERSION,trials=len(value['tables']['trials']),status=row['status'])
  except (ValueError,OSError,KeyError,TypeError,RecursionError) as e:
   errors[jid]=dict(error_type=type(e).__name__,error=str(e),manifest_sha256=identity);records.seal(base/'extraction_errors'/(digest(dict(job_id=jid,error=errors[jid]))+'.json'),dict(job_id=jid,error=errors[jid]));continue
 for p in sorted((root/'open_rounds').glob('*/DECISION.json'),key=lambda p:int(p.parent.name)):
  decision=read(p)
  for index,plan in enumerate(decision.get('plans',[])):
   try:request=json.loads(plan.get('request_json','{}')) if 'request_json' in plan else plan.get('request',{})
   except (ValueError,TypeError):continue
   if not isinstance(request,dict) or plan.get('action')!='defer' or not any(k in request for k in ['table_query','diagnostic_query','literature_query']):continue
   key=digest(dict(decision_sha256=sha(p),plan_index=index));diagnostic='diagnostic_query' in request;literature='literature_query' in request;spec=request['literature_query'] if literature else request['diagnostic_query'] if diagnostic else request['table_query']
   if key in queries and queries[key].get('engine_version')==QUERY_VERSION:continue
   supersedes=queries.get(key)
   jid=spec.get('job_id',plan.get('parent')) if isinstance(spec,dict) else None
   answer_path=base/'query_results'/(key+'-'+QUERY_VERSION+'.json')
   if answer_path.exists():
    # A process interruption may happen after sealing an answer but before
    # publishing the rolling index. Reuse it without changing its timestamp.
    saved=records.unseal(answer_path)
    if saved.get('query_id')!=key or saved.get('engine_version')!=QUERY_VERSION:raise ValueError('Query receipt identity changed')
    queries[key]=dict(path=str(answer_path.relative_to(root)),job_id=jid,at=saved['at'],engine_version=QUERY_VERSION)
    continue

   try:
    if not literature and jid not in data:raise ValueError('Query must select a completed saved job with available tables')
    if literature:
     from experiments.srn_scaffolding_ab_v1.literature import search
     result=search(root,spec)
    elif diagnostic:
     from .decision_support import diagnostic_query
     result=diagnostic_query(data[jid],spec)
    else:result=query(data[jid],spec)
    answer=dict(query_id=key,decision=str(p.relative_to(root)),decision_sha256=sha(p),plan_index=index,experiment_id='exp-r%06d-p%02d'%(int(p.parent.name),index),job_id=jid,result=result,model_calls=0,numerical_jobs=0,ledger_mode='ro',at=time.time())
   except (ValueError,TypeError,KeyError,RecursionError,OverflowError) as error:answer=dict(query_id=key,decision=str(p.relative_to(root)),job_id=jid,error=str(error),model_calls=0,numerical_jobs=0,at=time.time())
   answer['engine_version']=QUERY_VERSION
   if supersedes:answer['supersedes']=dict(path=supersedes['path'],sha256=sha(root/supersedes['path']))
   if 'result' in answer:answer['exports']=export_query(root,answer['result'])
   answer_path=base/'query_results'/(key+'-'+QUERY_VERSION+'.json')
   records.seal(answer_path,answer);queries[key]=dict(path=str(answer_path.relative_to(root)),job_id=jid,at=answer['at'],engine_version=QUERY_VERSION)

 backlog=_backlog(root);backid=digest(backlog);records.seal(base/'question_memory'/(backid+'.json'),dict(reviews=backlog,interpretations_separate_from_observations=True))
 # Keep the entire adapter payload below the existing6000character inbox
 # budget, leaving space for owner guidance. Serve every plan in a4plan batch.
 texts={'dashboard':'SAVED DATA ACCESS v2: no row/dimension count caps. Omit limit or use null/all for full results. JSON/CSV exports and full-result statistics are retained; inbox previews can be paged. Group by explicit setting_index/config_* metadata, seed and condition. Available jobs '+json.dumps([dict(job_id=k,trials=len(v['tables']['trials'])) for k,v in data.items()],separators=(',',':'))+'. For arithmetic use defer request_json.table_query with job_id/table/columns/where/group_by/aggregates/offset/limit. Results retain source identities; missing is unknown.'}
 if len(texts['dashboard'])>900:texts['dashboard']='SAVED DATA ACCESS v2: no row/dimension count caps; limit=null or all returns all rows. Full JSON/CSV exports/statistics retained; previews page by offset. Human tables retain explicit setting_index, config_*, seed, condition for grouping. Complete job index and CSV/JSON tables in research_records/evidence_tables_v1/COMPANION.json. Use defer request_json.table_query with job_id/table/columns/where/group_by/aggregates/offset/limit. Missing is unknown.'
 try:
  from .decision_support import update
  support=update(root,data,queries);texts['decision-support']=support['message']
 except Exception as error:
  # Optional analyses cannot take down the existing query service/controller.
  write(base/'DECISION_SUPPORT_ERROR.json',dict(at=time.time(),error_type=type(error).__name__,error=str(error)[:1000]))
  support={'source':None,'error_type':type(error).__name__}
 delivery=None
 if structured:
  try:
   from .structured_delivery import deliver
   delivery=deliver(root,queries)
   texts['dashboard']='SAVED EVIDENCE DELIVERY v1: requested numerical results are included in structured_evidence, not abbreviated text previews. Columns and rows retain exact values, nested data, trial/seed identities when requested, signs and coverage. Large slices continue after explicit PI transport acknowledgement, without a new query or model reviewer. Dataset coverage is distinct from slice delivery. Full hash-verified JSON/CSV exports remain available; existing table/diagnostic/literature queries and scientific criteria are unchanged.'
   texts.update(delivery['messages'])
  except Exception as error:
   write(base/'EVIDENCE_DELIVERY_ERROR.json',dict(at=time.time(),error_type=type(error).__name__,error=str(error)[:1000],original_results_preserved=True))
   delivery=dict(error_type=type(error).__name__)
 if not structured or delivery is None or 'error_type' in delivery:
  for index,(key,entry) in enumerate(sorted(queries.items(),key=lambda item:item[1]['at'])[-4:]):
   answer=records.unseal(root/entry['path']);text='COMPUTED QUERY '+key[:12]+': '
   text+=packed(answer['result'],max(220,(5000-sum(map(len,texts.values()))-(4-index)*260)//(4-index))) if 'result' in answer else 'Explicit error: '+answer['error'][:250]
   text+=' Full result '+entry['path']+'. Page via columns/offset.'
   texts['answer'+str(index)]=text
  if sum(map(len,texts.values()))>5000:
   # Large presentation is ordinary, not a scientific/service failure.
   texts={k:(v if k.startswith('answer') else v[:500]+' Full guidance/index retained in research_records/decision_support_v1/CURRENT.json.') for k,v in texts.items()}
 messages=publish(root,texts,already_locked=True)
 state=dict(version=VERSION,at=time.time(),pid=os.getpid(),jobs=jobs,queries=queries,errors=errors,queries_completed=len(queries),model_calls=0,training_runs=0,numerical_jobs=0,ledger_access='sqlite mode=ro only',iteration_CPU_seconds=time.process_time()-started,question_memory=str((base/'question_memory'/(backid+'.json')).relative_to(root)),question_count=len(backlog),decision_support=support,active_message_ids=messages,query_engine_version=QUERY_VERSION,original_artifacts_changed=False,evidence_delivery={k:v for k,v in (delivery or {}).items() if k!='messages'})
 write(base/'COMPANION.json',state);return state


def run(root,stop_file=None,structured=False):
 root=Path(root).resolve();start=read(root/'START.json');deadline=start['completion_grace_ends']
 if (root/'OWNER_CONTINUATION_LAUNCH.json').exists():deadline=read(root/'OWNER_CONTINUATION.json')['completion_grace_ends']
 base=root/'research_records/evidence_tables_v1'
 from experiments.cloud_development_search_v1.messaging import _lock
 with worker_lock(base/'dispatcher'):
  while time.time()<deadline and not (stop_file and Path(stop_file).exists()):
   try:state=cycle(root,structured)
   except Exception as error:
    with _lock(root):write(base/'COMPANION_ERROR.json',dict(at=time.time(),error_type=type(error).__name__,error=str(error)[:1000],model_calls=0,ledger_access='ro'))
    raise
   with _lock(root):write(base/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),deadline=deadline,model_calls=0))
   if (root/'FINISHED.json').exists() and read(root/'state.json').get('status')=='completed':break
   time.sleep(20)
  with _lock(root):write(base/('OWNER_CONTINUATION_FINISHED.json' if (root/'OWNER_CONTINUATION_LAUNCH.json').exists() else 'HANDOFF_STOPPED.json' if stop_file and Path(stop_file).exists() else 'FINISHED.json'),dict(at=time.time(),model_calls=0,training_runs=0,deadline_unchanged=True))


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--once',action='store_true');p.add_argument('--stop-file');p.add_argument('--structured',action='store_true');a=p.parse_args();cycle(a.run,a.structured) if a.once else run(a.run,a.stop_file,a.structured)
