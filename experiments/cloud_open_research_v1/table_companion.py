"""Live inbox adapter for saved-data tables; no model, training or ledger writes."""
import argparse,json,os,sqlite3,time,shutil
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.queue import worker_lock
from .contract import digest
from . import records
from .evidence_tables import build,query,save,VERSION

_CACHE={}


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


def packed(result,budget=1200):
 rows=result['rows'];columns=list(rows[0]) if rows else [];values=[[r.get(k) for k in columns] for r in rows]
 packet=dict(table=result['table'],columns=columns,rows=values,total_rows=result['total_rows'],offset=result['offset'],complete=result['complete'],source_identity=result['source_identity'])
 while values and len(json.dumps(packet,separators=(',',':')))>budget:values.pop();packet['complete']=False
 packet['returned_rows']=len(values);packet['next_offset']=packet['offset']+len(values) if packet['offset']+len(values)<packet['total_rows'] else None
 return json.dumps(packet,separators=(',',':'))


def publish(root,texts):
 """Version active companion messages; preserve retired content and role packets."""
 from experiments.cloud_development_search_v1.messaging import _lock,_atomic
 journal=Path(root)/'research_records/evidence_tables_v1/messages_retired';journal.mkdir(parents=True,exist_ok=True)
 desired={'evtbl-'+name+'-'+digest(text)[:12]:text for name,text in texts.items()}
 if any(len(v)>3000 for v in desired.values()):raise ValueError('Companion inbox packet exceeds bound')
 with _lock(root) as folder:
  messages=folder/'messages';messages.mkdir(exist_ok=True)
  for path in messages.glob('evtbl-*.json'):
   if path.stem not in desired:
    archived=journal/(path.stem+'.json')
    if archived.exists():
     if sha(path)!=sha(archived):raise ValueError('Retired message identity changed')
     path.unlink()
    else:os.replace(path,archived)
  for identity,text in desired.items():
   path=messages/(identity+'.json')
   if not path.exists():_atomic(path,dict(id=identity,at=time.time(),text=text,target='all',request_report=False,kind='guidance',persistent=True))
 return list(desired)


def _backlog(root):
 rows=[]
 for p in sorted((Path(root)/'analysis_reviews').glob('*.json')):
  if p.is_symlink():raise ValueError('Unsafe review record')
  a=read(p);review=a.get('review',{});rows.append(dict(review_id=p.stem,source=str(p.relative_to(root)),sha256=sha(p),round=a.get('round'),program=a.get('program'),question=a.get('question',''),evidence_complete=a.get('evidence_complete'),assessment=str(review.get('assessment',''))[:500],next_test=str(review.get('next_test',''))[:500],scientific_closure='not inferred from review or inclusion; coordinator assessment remains authoritative'))
 return rows


def cycle(root):
 root=Path(root).resolve();base=root/'research_records/evidence_tables_v1';base.mkdir(parents=True,exist_ok=True);started=time.process_time();old=read(base/'COMPANION.json') if (base/'COMPANION.json').exists() else dict(jobs={},queries={},errors={});jobs=dict(old.get('jobs',{}));queries=dict(old.get('queries',{}));errors=dict(old.get('errors',{}));data={}
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;rows=[dict(r) for r in db.execute("select id,program,mode,status from open_jobs where status in ('completed','failed') and mode!='evaluate' order by rowid")]
 for row in rows:
  jid=row['id'];manifest=root/'open_attempts'/jid/'ARTIFACTS.json';identity=sha(manifest) if manifest.exists() else 'unavailable'
  prior=jobs.get(jid)
  if prior and prior['manifest_sha256']==identity:
   data[jid]=cached(root,prior['table_record']);continue
  try:
   if not manifest.exists():
    if row['status']!='failed':raise ValueError('Completed job lacks artifact manifest')
    # Retain the execution failure explicitly; no fabricated measurements.
    value=dict(version=VERSION,identity=digest(dict(job_id=jid,status='failed',manifest=None)),job_id=jid,program=row['program'],tables={k:[] for k in ['trials','blocks','phases','switches','controls','interventions']},sources={},warnings=['Failed job: no published JSON measurements'],coverage=dict(trials=0),provenance='Execution failure is retained, not a scientific falsification.')
    value['tables']['trials']=[dict(job_id=jid,trial_id='unavailable',program=row['program'],status='failed',final_A=None,final_B=None,measurement_status='no_published_artifacts',source={})]
   else:value=build(root,jid,program=row['program'],status=row['status'])
   path=save(root,value);data[jid]=value;errors.pop(jid,None);jobs[jid]=dict(manifest_sha256=identity,table_record=str(path.relative_to(root)),identity=value['identity'],trials=len(value['tables']['trials']),status=row['status'])
  except (ValueError,OSError,KeyError,TypeError,RecursionError) as e:
   errors[jid]=dict(error_type=type(e).__name__,error=str(e),manifest_sha256=identity);records.seal(base/'extraction_errors'/(digest(dict(job_id=jid,error=errors[jid]))+'.json'),dict(job_id=jid,error=errors[jid]));continue
 for p in sorted((root/'open_rounds').glob('*/DECISION.json'),key=lambda p:int(p.parent.name)):
  decision=read(p)
  for index,plan in enumerate(decision.get('plans',[])):
   try:request=json.loads(plan.get('request_json','{}')) if 'request_json' in plan else plan.get('request',{})
   except (ValueError,TypeError):continue
   if plan.get('action')!='defer' or 'table_query' not in request:continue
   key=digest(dict(decision_sha256=sha(p),plan_index=index));spec=request['table_query']
   if key in queries:continue
   if len(json.dumps(spec))>8192:raise ValueError('Query request byte bound')
   jid=spec.get('job_id',plan.get('parent')) if isinstance(spec,dict) else None
   try:
    if jid not in data:raise ValueError('Query must select a completed saved job with available tables')
    result=query(data[jid],spec);answer=dict(query_id=key,decision=str(p.relative_to(root)),decision_sha256=sha(p),plan_index=index,experiment_id='exp-r%06d-p%02d'%(int(p.parent.name),index),job_id=jid,result=result,model_calls=0,numerical_jobs=0,ledger_mode='ro',at=time.time())
   except (ValueError,TypeError,KeyError) as error:answer=dict(query_id=key,decision=str(p.relative_to(root)),job_id=jid,error=str(error),model_calls=0,numerical_jobs=0,at=time.time())
   records.seal(base/'query_results'/(key+'.json'),answer);queries[key]=dict(path=str((base/'query_results'/(key+'.json')).relative_to(root)),job_id=jid,at=answer['at'])
 backlog=_backlog(root);backid=digest(backlog);records.seal(base/'question_memory'/(backid+'.json'),dict(reviews=backlog,interpretations_separate_from_observations=True))
 available=[dict(job_id=jid,trials=len(value['tables']['trials'])) for jid,value in data.items()]
 dashboard='COMPUTED SAVED-DATA TABLES (host arithmetic over program reports; no models rerun). Available jobs '+json.dumps(available[-6:],separators=(',',':'))+'; older jobs omitted from this preview='+str(max(0,len(available)-6))+'. '+QUERY_HELP
 # Show a compact factorial comparison, not another large-file catalog. This
 # selection is by largest completed sweep and recency, never outcome quality.
 if data:
  jid=max(data,key=lambda k:(len(data[k]['tables']['trials']),list(data).index(k)));value=data[jid];fields={k for row in value['tables']['trials'] for k in row}
  if all(k in fields for k in ['context_mode','context_scale','learning_rate','schedule','active_gain_mean','inactive_gain_mean']):
   q=dict(table='trials',where=[dict(field='schedule',op='eq',value='alternating')],group_by=['context_mode','context_scale','learning_rate','schedule'],aggregates=[dict(field='active_gain_mean',op='mean',as_name='active'),dict(field='inactive_gain_mean',op='mean',as_name='inactive')],columns=['context_mode','context_scale','learning_rate','schedule','n_rows','n_seeds','active','inactive'],limit=12)
   result=query(value,q);label=' Numerical factorial overview for '+jid+': ';budget=min(1300,2700-len(dashboard)-len(label))
   if budget>=350:dashboard+=label+packed(result,budget)
 dashboard+=' Past review interpretations/questions remain in question_memory; missing evidence is not zero. Use computed tables before paying for another unchanged broad review.'
 if len(dashboard)>3000:raise ValueError('Dashboard metadata exceeds inbox budget; numerical rows were not silently cut')
 texts={'dashboard':dashboard}
 for index,(key,entry) in enumerate(sorted(queries.items(),key=lambda item:item[1]['at'])[-2:]):
  answer=records.unseal(root/entry['path']);text='COMPUTED QUERY '+key[:12]+' job='+str(entry['job_id'])+'; no reviewer/model/training call. '
  text+=packed(answer['result'],1050) if 'result' in answer else 'Explicit query error: '+answer['error']
  text+=' Full result/provenance: '+entry['path']+'. '+QUERY_HELP[:800]
  texts['answer'+str(index)]=text[:2800]
 messages=publish(root,texts)
 state=dict(version=VERSION,at=time.time(),pid=os.getpid(),jobs=jobs,queries=queries,errors=errors,queries_completed=len(queries),model_calls=0,training_runs=0,numerical_jobs=0,ledger_access='sqlite mode=ro only',iteration_CPU_seconds=time.process_time()-started,question_memory=str((base/'question_memory'/(backid+'.json')).relative_to(root)),question_count=len(backlog),active_message_ids=messages,original_artifacts_changed=False)
 write(base/'COMPANION.json',state);return state


def run(root):
 root=Path(root).resolve();start=read(root/'START.json');deadline=start['completion_grace_ends'];base=root/'research_records/evidence_tables_v1'
 with worker_lock(base/'dispatcher'):
  while time.time()<deadline:
   try:state=cycle(root)
   except Exception as error:
    write(base/'COMPANION_ERROR.json',dict(at=time.time(),error_type=type(error).__name__,error=str(error)[:1000],model_calls=0,ledger_access='ro'));raise
   write(base/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),deadline=deadline,model_calls=0))
   if (root/'FINISHED.json').exists() and read(root/'state.json').get('status')=='completed':break
   time.sleep(20)
  write(base/'FINISHED.json',dict(at=time.time(),model_calls=0,training_runs=0,deadline_unchanged=True))


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--once',action='store_true');a=p.parse_args();cycle(a.run) if a.once else run(a.run)
