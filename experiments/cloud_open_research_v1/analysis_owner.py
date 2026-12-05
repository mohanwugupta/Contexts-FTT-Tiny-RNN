"""Persistent ownership by the existing review role; saved-data tools only."""
import json,time,sqlite3
from pathlib import Path
from research_search.common import read,write,sha,identifier
from . import records
from .contract import digest

VERSION='analysis-owner-v1'
INSTRUCTIONS='''You are the existing evidence-review agent acting as ANALYSIS OWNER for this question. Own it across retrievals until you give an evidence-linked supported, unsupported or unresolved conclusion. Direct saved-data commands execute between your turns without forwarding pages through PI. Use complete retained tables, matched configuration/seed/condition/initialization identities, all relevant controls and adverse observations. Prioritize absolute primary transition magnitudes (absolute before averaging), retaining signed transition diagnostics and signed learning/transfer gains separately. Do not infer separate representations or causal switching from endpoint loss, geometry, coverage or delivery. Compare early/late trajectories with remaining headroom and expose missing pairings.
Commands: kind=query, payload_json is an object containing table_query, diagnostic_query or literature_query under the existing saved-evidence schema; kind=page uses {"query_id":"<evidence id>","offset":<next_slice_row_offset>}; kind=artifact uses {"job_id":"...","artifact":"report.json","json_path":[],"offset":0,"limit":100}; kind=plot uses {"query_id":"...","x":"block","y":"absolute","group_by":["condition"],"title":"..."}. Only existing completed/failed saved jobs in this run are readable. No training, generated Python, hidden evaluations, credentials, network search or budget changes. Tables/figures are arithmetic, not scientific validation. Full exports and exact identities are retained. A partial page is not complete evidence; retrieve subsequent pages or request a decision-relevant aggregation.
Return status=working with commands for additional evidence, or status=concluded and verdict supported/unsupported/unresolved. Cite evidence_ids in each claim; identify missing evidence and limitations. Unresolved is a valid conclusion, never fabricate absent results. With no available read that resolves the question, conclude unresolved and explain exactly which comparison is missing. The critic independently challenges your report; PI owns subsequent experimental choices. This does not create a new scientific acceptance threshold.'''

COMMAND=dict(type='object',additionalProperties=False,required=['kind','payload_json'],properties=dict(kind=dict(type='string',enum=['query','page','artifact','plot']),payload_json=dict(type='string')))
SCHEMA=dict(type='object',additionalProperties=False,required=['status','verdict','assessment','next_test','uncertainties','claims','missing_evidence','commands'],properties=dict(status=dict(type='string',enum=['working','concluded']),verdict=dict(type='string',enum=['supported','unsupported','unresolved']),assessment=dict(type='string'),next_test=dict(type='string'),uncertainties=dict(type='string'),claims=dict(type='array',items=dict(type='object',additionalProperties=False,required=['claim','evidence_ids'],properties=dict(claim=dict(type='string'),evidence_ids=dict(type='array',items=dict(type='string'))))),missing_evidence=dict(type='array',items=dict(type='string')),commands=dict(type='array',items=COMMAND)))

def base(root):return Path(root)/'research_records/analysis_owner_v1'
def read_question(root,qid):
 identifier(qid);ref=read(base(root)/qid/'CURRENT.json');p=Path(root)/ref['source']
 if p.is_symlink() or not p.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Unsafe owned-analysis reference')
 if sha(p)!=ref['sha256']:raise ValueError('Owned-analysis state changed')
 return records.unseal(p)

def save(root,value):
 folder=base(root)/value['id'];identity=digest(value);p=folder/'states'/(identity+'.json');records.seal(p,value)
 write(folder/'CURRENT.json',dict(source=str(p.relative_to(root)),sha256=sha(p)))
 return value

def assign(root,plan,initial_context,evidence_identity=None):
 root=Path(root).resolve();request=plan.get('request',{});question=request.get('question') or request.get('analysis_task') or plan.get('reason','')
 evidence_identity=evidence_identity or digest(initial_context)
 qid=request.get('analysis_owner_id') or 'analysis-'+digest(dict(program=plan['program'],question=question))[:24];identifier(qid)
 if (base(root)/qid/'CURRENT.json').exists():
  old=read_question(root,qid)
  if old['question']!=question or old['program']!=plan['program']:raise ValueError('Question identity differs; use a new owner id')
  if old['status']=='concluded' and (request.get('reanalysis_reason') or old.get('evidence_identity')!=evidence_identity):
   qid='analysis-'+digest(dict(previous=qid,reason=request.get('reanalysis_reason'),evidence_identity=evidence_identity))[:24]
  else:return old
 return save(root,dict(version=VERSION,id=qid,owner_role='existing_evidence_review',question=question,program=plan['program'],parent=plan.get('parent'),decision_it_informs=plan.get('reason'),initial_context=initial_context,evidence_identity=evidence_identity,status='working',turn=0,evidence=[],reports=[],working_notes='',verdict='unresolved',missing_evidence=[],authority='Analyst judgment; critic review and PI decisions remain separate'))

def _saved_job(root,jid):
 identifier(jid)
 with sqlite3.connect((Path(root)/'data/campaign.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
  row=db.execute('select status,program from open_jobs where id=?',(jid,)).fetchone()
 if row is None or row[0] not in ['completed','failed']:raise ValueError('Select an existing completed/failed saved job')
 return row

def _result(root,state,qid):
 entry=next((x for x in state['evidence'] if x['id']==qid and x.get('result_source')),None)
 if entry is None:raise ValueError('Owned query identity unavailable')
 p=Path(root)/entry['result_source']
 if p.is_symlink() or not p.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Unsafe owned-result reference')
 if sha(p)!=entry['result_sha256']:raise ValueError('Owned query result changed')
 return records.unseal(p)

def _page(result,offset=0):
 from .structured_delivery import pack_result
 columns=(result.get('query') or {}).get('columns')
 if isinstance(columns,str):columns=[columns]
 available={k for r in result['rows'] for k in r}
 columns=[k for k in (columns or []) if k in available]+sorted(available-set(columns or []))
 ordered=dict(result,rows=[{k:r.get(k) for k in columns} for r in result['rows']])
 return pack_result(ordered,offset)

def execute_command(root,state,command,index):
 from .evidence_service import cached,execute_query,export_query
 from .structured_delivery import pack_result
 root=Path(root).resolve();payload=json.loads(command['payload_json']);kind=command['kind']
 if not isinstance(payload,dict):raise ValueError('Command payload must be an object')
 identity='q'+str(len(state['evidence'])+index)
 if kind=='page':
  result=_result(root,state,payload['query_id']);page=_page(result,payload['offset'])
  return dict(id=identity,query_id=payload['query_id'],data=page,source_identity=result['source_identity'])
 if kind=='artifact':
  from .evidence import artifact_view
  from .engine import artifacts
  _saved_job(root,payload['job_id']);view,source=artifact_view(artifacts(root,payload['job_id']),payload['artifact'],payload)
  return dict(id=identity,data=view,source_identity=source)
 if kind=='plot':
  result=_result(root,state,payload['query_id']);p=base(root)/state['id']/'figures'/(digest(payload)+'.png');p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():
   import matplotlib
   matplotlib.use('Agg');matplotlib.rcParams['text.usetex']=False
   from matplotlib import pyplot as plt
   groups={}
   for row in result['rows']:
    x,y=row.get(payload['x']),row.get(payload['y'])
    if type(x) not in [int,float] or type(y) not in [int,float]:continue
    key=tuple(str(row.get(k)) for k in payload.get('group_by',[]));groups.setdefault(key,[]).append((x,y))
   fig,ax=plt.subplots()
   try:
    for k,points in groups.items():
     points.sort();ax.plot([x for x,y in points],[y for x,y in points],label=' / '.join(k))
    ax.set(xlabel=payload['x'],ylabel=payload['y'],title=payload.get('title','Saved-data comparison'))
    if groups and payload.get('group_by'):ax.legend()
    fig.tight_layout();fig.savefig(p)
   finally:plt.close(fig)
  return dict(id=identity,figure=str(p.relative_to(root)),figure_sha256=sha(p),source_identity=result['source_identity'],interpretation='Descriptive plot of selected saved rows, not acceptance or causal evidence')
 if kind!='query':raise ValueError('Unsupported analysis command')
 data={};spec=payload.get('table_query') or payload.get('diagnostic_query')
 if spec is not None:
  jid=spec.get('job_id',state['parent']);status,program=_saved_job(root,jid)
  pointer=root/'research_records/evidence_tables_v1/COMPANION.json';index_value=read(pointer).get('jobs',{}) if pointer.exists() else {}
  if jid in index_value:data[jid]=cached(root,index_value[jid]['table_record'])
  else:
   from .evidence_tables import build
   data[jid]=build(root,jid,program=program,status=status)
 result=execute_query(root,data,payload,state['parent']);exports=export_query(root,result)
 return dict(id=identity,data=_page(result),source_identity=result['source_identity'],result_source=exports['json'],result_sha256=exports['json_sha256'],exports=exports)

def run_question(root,qid,number,ask):
 import jsonschema
 root=Path(root).resolve();state=read_question(root,qid)
 while state['status']=='working':
  turn=state['turn']+1;role='open_review_owner_'+qid[-12:]+'_t'+str(turn)
  context=dict(analysis_owner=dict(instructions=INSTRUCTIONS,id=qid,question=state['question'],decision_it_informs=state['decision_it_informs'],program=state['program'],parent=state['parent'],initial_context=state['initial_context'],initial_evidence_id='initial-'+state['evidence_identity'][:12],prior_notes=state['working_notes'],evidence=state['evidence'][-state.get('latest_evidence_count',len(state['evidence'])):] if state.get('latest_evidence_count',len(state['evidence'])) else [],evidence_index=[{k:v for k,v in e.items() if k!='data'} for e in state['evidence']],prior_reports=state['reports'],missing_evidence=state['missing_evidence']))
  reply=ask(role,context,number);jsonschema.validate(reply,SCHEMA)
  # Reference integrity is checked, not scientific correctness or preferred outcome.
  valid_ids={x['id'] for x in state['evidence']}|({'initial-'+state['evidence_identity'][:12]} if state['initial_context'] else set())
  invalid=sorted({eid for claim in reply['claims'] for eid in claim['evidence_ids'] if eid not in valid_ids})
  report=dict(round=number,turn=turn,role=role,reply=reply,unverified_evidence_ids=invalid)
  path=base(root)/qid/'turns'/(str(turn)+'.json');records.seal(path,report)
  state=dict(state,turn=turn,working_notes=reply['assessment'],verdict=reply['verdict'],missing_evidence=reply['missing_evidence'],reports=state['reports']+[dict(source=str(path.relative_to(root)),sha256=sha(path))])
  structural_issue=(reply['verdict'] in ['supported','unsupported'] and (not reply['claims'] or any(not c['evidence_ids'] for c in reply['claims']))) or (reply['verdict']=='unresolved' and not reply['missing_evidence'])
  if reply['status']=='concluded' and not invalid and not structural_issue:
   state['status']='concluded';save(root,state);return state
  if structural_issue:state['working_notes']+=' Report feedback: link substantive claims to supplied evidence; for unresolved verdict name the exact missing evidence.'
  if invalid:
   state['working_notes']+=' Citation feedback: unknown evidence identities '+str(invalid)+'. Revise references or state unresolved.'
  prior=len(state['evidence'])
  for i,command in enumerate(reply['commands']):
   try:item=execute_command(root,state,command,i)
   except (ValueError,KeyError,TypeError,OSError,RecursionError,OverflowError) as e:item=dict(id='q'+str(len(state['evidence'])+i),error=str(e),missing_measurement=True)
   state['evidence']=state['evidence']+[item]
  state['latest_evidence_count']=len(state['evidence'])-prior
  save(root,state)
  # Retain ownership across rounds/resources without generating empty extra turns.
  if not reply['commands'] or (len(state['evidence'])>prior and all('error' in e for e in state['evidence'][prior:])):return state
 return state

def pending(root):
 return [read_question(root,p.parent.name) for p in sorted(base(root).glob('*/CURRENT.json')) if read_question(root,p.parent.name)['status']=='working']

def view(root):
 rows=[]
 for p in sorted(base(root).glob('*/CURRENT.json')):
  v=read_question(root,p.parent.name);item={k:v[k] for k in ['id','question','owner_role','status','turn','verdict','working_notes','missing_evidence','reports']}
  item['evidence_index']=[{k:e[k] for k in ['id','source_identity','result_source','result_sha256','figure','figure_sha256','error'] if k in e} for e in v['evidence']]
  if v['reports']:
   ref=v['reports'][-1];path=Path(root)/ref['source']
   if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Unsafe owned-report reference')
   if sha(path)!=ref['sha256']:raise ValueError('Owned report changed')
   item['latest_report']=records.unseal(path)['reply']
  rows.append(item)
 return dict(version=VERSION,questions=rows,instruction='An interpretive analyze plan assigns the existing reviewer ownership until an evidence-linked conclusion. Open questions continue automatically; do not create duplicate analyze requests for their pages. Pure table/diagnostic queries remain model-free. To revisit an identified question, use request.analysis_owner_id with its question and a reanalysis_reason. Reports are analyst judgments for independent critic review; only PI schedules experiments.')
