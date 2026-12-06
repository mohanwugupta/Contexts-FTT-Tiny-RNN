"""Canonical saved-evidence API; no models, numerical execution or ledger writes."""
import json,os,sqlite3,io,csv,tempfile,hashlib
from pathlib import Path
from research_search.common import sha
from . import records
from .contract import digest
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


def execute_query(root,data,request,parent=None):
 """Dispatch every supported saved-data request through one schema owner."""
 kinds=[k for k in ['table_query','diagnostic_query','literature_query','help_query'] if k in request]
 if len(kinds)!=1:raise ValueError('Select exactly one saved-evidence query kind')
 kind=kinds[0];spec=request[kind]
 if not isinstance(spec,dict):raise ValueError('Query specification must be an object')
 if kind=='help_query':
  from .tool_registry import help_query
  return help_query(root,spec)
 if kind=='literature_query':
  from experiments.srn_scaffolding_ab_v1.literature import search
  return search(root,spec)
 jid=spec.get('job_id',parent)
 if jid not in data:raise ValueError('Query must select a completed saved job with available tables')
 if kind=='diagnostic_query':
  from .decision_support import diagnostic_query
  return diagnostic_query(data[jid],spec)
 return query(data[jid],spec)


def analyze_query(root,plan):
 """Same arithmetic route for synchronous analyze and deferred inbox queries."""
 jid=plan['parent'];data={}
 if not any(k in plan['request'] for k in ['literature_query','help_query']):
  if not isinstance(jid,str):raise ValueError('Saved job required')
  from research_search.common import identifier
  identifier(jid)
  status='unknown'
  dbpath=Path(root)/'data/campaign.sqlite'
  if dbpath.is_file():
   with sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True) as db:
    row=db.execute('select status from open_jobs where id=?',(jid,)).fetchone()
   if row is None or row[0] not in ['completed','failed']:raise ValueError('Query must select a completed or failed saved job')
   status=row[0]
  value=build(root,jid,program=plan.get('program'),status=status);save(root,value);data[jid]=value
 result=execute_query(root,data,plan['request'],jid)
 exports=export_query(Path(root),result)
 return dict(action='analyze',model_calls=0,numerical_jobs=0,review={},table_result=result,exports=exports,evidence_sha256=result['source_identity'],evidence_complete=result['complete'])

def preview(result):
 from .structured_delivery import pack_result
 page=pack_result(result)
 return dict(table=result['table'],columns=page['columns'],rows=page['rows'],total_rows=result['total_rows'],offset=result['offset'],complete=result['complete'] and page['requested_slice_complete'],source_identity=result['source_identity'],notice='Full precision preview; full retained result/export is authoritative')


def refresh(root,jobs,errors):
 root=Path(root).resolve();base=root/'research_records/evidence_tables_v1';data={}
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
 return data,jobs,errors
