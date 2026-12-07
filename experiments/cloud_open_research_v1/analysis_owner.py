"""Persistent ownership by the existing review role; saved-data tools only."""
import json,time,sqlite3
from pathlib import Path
from research_search.common import read,write,sha,identifier
from . import records
from .contract import digest

VERSION='analysis-owner-v1'
RETRIEVAL_VERSION='analysis-retrieval-repair-v1'
from .tool_registry import command_schema,brief,help_for
from .prompt_organization import ANALYST
INSTRUCTIONS=ANALYST+'\nAVAILABLE TOOLS\n'+brief()
COMMAND=command_schema()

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
 from experiments.lab_tools_v1.comparisons import specification,identity as comparison_identity
 from .followup_actions import enabled as fidelity_enabled
 root=Path(root).resolve();predecessors=[];request=plan.get('request',{});comparison=specification(request.get('comparison'));question=request.get('question') or request.get('analysis_task') or plan.get('reason','')
 from .evidence_registry import enabled as deterministic_enabled
 linked=None
 analysis_spec=request.get('saved_behavior_query')
 if deterministic_enabled(root) and analysis_spec is not None:
  from experiments.lab_tools_v1.behavior_query import specification as query_specification
  analysis_spec=query_specification(analysis_spec)
  if analysis_spec['job_id']!=plan.get('parent'):raise ValueError('Saved behavior request must match parent job')
 if deterministic_enabled(root) and request.get('followup_owner_id'):
  linked=read_question(root,request['followup_owner_id'])
  if linked['program']!=plan['program'] or linked.get('parent')!=plan.get('parent'):raise ValueError('Followup evidence must retain exact program/job scope')
  if 'related_job_ids' in request and set(request['related_job_ids'])!=set(linked.get('related_job_ids',[])):raise ValueError('Followup evidence must retain comparator scope')
  predecessors=[linked['id']]
  for e in linked['evidence']:
   if e.get('retained_source'):
    p=(root/e['retained_source']).resolve()
    if not p.is_relative_to(root) or sha(p)!=e['retained_sha256']:raise ValueError('Followup evidence changed')
 related=request.get('related_job_ids',linked.get('related_job_ids',[]) if linked else [])
 if not isinstance(related,list) or any(not isinstance(j,str) for j in related):raise ValueError('related_job_ids must be explicit saved job IDs')
 for j in related:identifier(j)
 evidence_identity=evidence_identity or digest(initial_context)
 qid=request.get('analysis_owner_id') or 'analysis-'+digest(dict(program=plan['program'],question=question))[:24];identifier(qid)
 if (base(root)/qid/'CURRENT.json').exists():
  old=read_question(root,qid)
  if analysis_spec is not None and analysis_spec!=old.get('analysis_spec') and not request.get('reanalysis_reason'):raise ValueError('Changed saved operation requires explicit reanalysis_reason')
  if old['question']!=question or old['program']!=plan['program']:raise ValueError('Question identity differs; use a new owner id')
  if old['status']=='concluded' and (request.get('reanalysis_reason') or old.get('evidence_identity')!=evidence_identity):
   predecessors=[qid]+(old.get('question_record') or {}).get('predecessor_owner_ids',[])
   qid='analysis-'+digest(dict(previous=qid,reason=request.get('reanalysis_reason'),evidence_identity=evidence_identity))[:24]
  else:
   if old.get('handoff') and request.get('reanalysis_reason'):
    old=dict(old,handoff=None,working_notes=old['working_notes']+' PI reassignment: '+request['reanalysis_reason'])
    if analysis_spec is not None:old['analysis_spec']=analysis_spec
    if fidelity_enabled(root):
     prior_ref=read(base(root)/qid/'CURRENT.json')
     archive=base(root)/qid/'artifacts/assignments'/(digest(old['evidence_identity'])+'.json')
     records.seal(archive,dict(initial_context=old['initial_context'],evidence_identity=old['evidence_identity'],question_record=old.get('question_record'),related_job_ids=old.get('related_job_ids',[])))
     old_id='initial-'+old['evidence_identity'][:12]
     if old['initial_context'] and not any(e['id']==old_id for e in old['evidence']):old['evidence']=old['evidence']+[dict(id=old_id,source_identity=old['evidence_identity'],retained_source=str(archive.relative_to(root)),retained_sha256=sha(archive),data={'notice':'Previous assignment retained; retrieve exact archived context by source/hash'})]
     old['assignment_history']=old.get('assignment_history',[])+[prior_ref]
     old=dict(old,related_job_ids=related if 'related_job_ids' in request else old.get('related_job_ids',[]),initial_context=initial_context,evidence_identity=evidence_identity,parent=plan.get('parent'),synthesis_identity=None)
     qrecord=dict(old.get('question_record',{}))
     if 'comparison' in request:qrecord.update(comparison=comparison,comparison_sha256=comparison_identity(comparison) or 'unspecified')
     old['question_record']=dict(qrecord,reanalysis_reason=request['reanalysis_reason'])
    save(root,old)
   return old
 question_record=dict(predecessor_owner_ids=predecessors,comparison=comparison,comparison_sha256=comparison_identity(comparison) or 'unspecified',competing_explanations=request.get('competing_explanations',[]),discriminating_evidence=request.get('discriminating_evidence','Not specified; exploratory question'),decision_it_informs=plan.get('reason'),reanalysis_reason=request.get('reanalysis_reason'))
 return save(root,dict(analysis_spec=analysis_spec,analysis_steps=dict(linked.get('analysis_steps',{})) if linked else {},question_record=question_record,version=VERSION,id=qid,owner_role='existing_evidence_review',question=question,program=plan['program'],parent=plan.get('parent'),related_job_ids=related,decision_it_informs=plan.get('reason'),initial_context=initial_context,evidence_identity=evidence_identity,status='working',turn=0,evidence=list(linked['evidence']) if linked else [],reports=[],working_notes='',verdict='unresolved',missing_evidence=[],authority='Analyst judgment; critic review and PI decisions remain separate'))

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

def next_evidence_id(state):
 used={e['id'] for e in state['evidence']};numbers=[int(x[1:]) for x in used if x.startswith('q') and x[1:].isdigit()]
 return 'q'+str(max(numbers,default=-1)+1)

def content_identity(item):
 data=item.get('data') or {}
 if 'content' in data:
  body=dict(content=data['content'],json_path=(data.get('page') or {}).get('json_path'),offset=(data.get('page') or {}).get('offset',data.get('offset')))
 elif 'rows' in data:body={k:data.get(k) for k in ['columns','rows','table','slice_row_offset']}
 else:body=data
 return digest(dict(source=item.get('source_identity'),values=body,error=item.get('error'),figure=item.get('figure_sha256')))

def execute_command(root,state,command,index):
 from .evidence_service import cached,execute_query,export_query
 from .structured_delivery import pack_result
 root=Path(root).resolve();payload=json.loads(command['payload_json']);kind=command['kind']
 if not isinstance(payload,dict):raise ValueError('Command payload must be an object')
 identity=next_evidence_id(state)
 from .evidence_registry import enabled as deterministic_enabled
 if deterministic_enabled(root):
  import jsonschema
  from .tool_registry import REGISTRY
  try:jsonschema.validate(payload,REGISTRY[kind]['payload_schema'])
  except (jsonschema.ValidationError,KeyError) as error:raise ValueError('Tool arguments invalid: '+str(error)) from error
  previous=next((e for e in state.get('evidence',[]) if e.get('request')==command and not e.get('error')),None)
  if previous:
   if previous.get('retained_source'):
    p=(root/previous['retained_source']).resolve()
    if not p.is_relative_to(root) or sha(p)!=previous['retained_sha256']:raise ValueError('Cached evidence changed')
   return dict(previous,id=identity,repeat_of=previous['id'])
 if kind=='help':
  from .prompt_transport import page as fragment_page
  full=help_for(payload.get('topic'),root);path=base(root)/state['id']/'artifacts'/'help'/(digest(full)+'.json');records.seal(path,full)
  return dict(id=identity,data=fragment_page(full,str(path.relative_to(root)),sha(path)),source_identity=digest(full),retained_source=str(path.relative_to(root)),retained_sha256=sha(path))
 if kind in ['saved-compare','behavior-summary','assay-summary','evidence-locate','behavior-query']:
  from experiments.lab_tools_v1.saved_analysis import execute,compact
  from .prompt_transport import page as fragment_page
  from .followup_actions import enabled as fidelity_enabled
  if fidelity_enabled(root) and kind in ['assay-summary','behavior-summary']:
   expected=(state.get('question_record') or {}).get('comparison')
   if expected is not None:
    if 'comparison' in payload and payload['comparison']!=expected:raise ValueError('Tool comparison differs from owned question; request explicit reassignment to change it')
    payload['comparison']=expected
  full=execute(root,kind,payload)
  source_identity=digest(full);path=base(root)/state['id']/'artifacts'/'computed'/(source_identity+'.json')
  records.seal(path,full)
  preview=compact(full);preview['full_result_source']=str(path.relative_to(root));preview['full_result_sha256']=sha(path)
  preview_path=path.parent/'previews'/path.name
  records.seal(preview_path,preview)
  data=fragment_page(preview,str(preview_path.relative_to(root)),sha(preview_path),[])
  return dict(id=identity,data=data,source_identity=source_identity,retained_source=str(path.relative_to(root)),retained_sha256=sha(path))
 if kind=='retained':
  from .prompt_transport import load_page
  data=load_page(root,payload)
  return dict(id=identity,data=data,source_identity=payload['sha256'],retained_source=payload['source'],retained_sha256=payload['sha256'])
 if kind=='page':
  result=_result(root,state,payload['query_id']);page=_page(result,payload['offset'])
  return dict(id=identity,query_id=payload['query_id'],data=page,source_identity=result['source_identity'])
 if kind=='source':
  from .evidence import _program_view
  program=payload.get('program',state['program']);identifier(program)
  with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
   row=db.execute('select value from open_programs where id=?',(program,)).fetchone()
  if row is None:raise ValueError('Saved program unavailable')
  view=_program_view(json.loads(row[0]),dict(payload,include_source=True))
  return dict(id=identity,data=view,source_identity=view['source_sha256'])
 if kind=='artifact':
  from .owned_artifacts import retrieve
  _saved_job(root,payload['job_id'])
  return dict(id=identity,**retrieve(root,state,payload))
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

def run_question(root,qid,number,ask,store=None):
 import jsonschema
 from . import decision_loop
 from .followup_actions import enabled as fidelity_enabled
 root=Path(root).resolve();state=read_question(root,qid);loop=decision_loop.enabled(root);fidelity=fidelity_enabled(root)
 from .evidence_registry import enabled as deterministic_enabled,entries as delivered_entries
 from .analysis_state import remember,view as operation_view,metered
 deterministic=deterministic_enabled(root)
 if deterministic and state.get('analysis_spec'):
  payload=dict(state['analysis_spec'])
  if payload.get('job_id')!=state.get('parent'):raise ValueError('Saved behavior request must match the owned parent job')
  command=dict(kind='behavior-query',payload_json=json.dumps(payload,sort_keys=True))
  if digest(command) not in state.get('analysis_steps',{}):
   item=metered(root,state,command,-1,store,execute_command);item.update(request=command,request_identity=digest(command));item['content_identity']=content_identity(item)
   state['evidence'].append(item);remember(state,item);state['latest_evidence_count']=len(state['evidence']);save(root,state)
 while state['status']=='working' and not state.get('handoff'):
  turn=state['turn']+1;role='open_review_owner_'+qid[-12:]+'_t'+str(turn)
  context=dict(analysis_owner=dict(comparison_sha256=(state.get('question_record') or {}).get('comparison_sha256','unspecified'),question_record=state.get('question_record'),decision_loop_instructions=decision_loop.INSTRUCTIONS if loop else None,instructions=INSTRUCTIONS,id=qid,question=state['question'],related_job_ids=state.get('related_job_ids',[]),decision_it_informs=state['decision_it_informs'],program=state['program'],parent=state['parent'],initial_context=state['initial_context'],initial_evidence_id='initial-'+state['evidence_identity'][:12],prior_notes=state['working_notes'],accumulated_findings=state.get('findings',[]),retrieval_protocol=RETRIEVAL_VERSION,evidence=state['evidence'][-state.get('latest_evidence_count',len(state['evidence'])):] if state.get('latest_evidence_count',len(state['evidence'])) else [],evidence_index=[{k:v for k,v in e.items() if k!='data'} for e in state['evidence']],prior_reports=state['reports'],missing_evidence=state['missing_evidence']))
  if deterministic:
   from .tool_registry import REGISTRY
   context['analysis_owner']['tool_arguments']={k:v['payload_schema'] for k,v in REGISTRY.items()}
   context['analysis_owner']['analysis_state']=operation_view(state)
  reply=ask(role,context,number)
  if deterministic:
   existing={e['id']:e for e in state['evidence']}
   for entry in delivered_entries(root,qid):
    if entry['id'] in existing and existing[entry['id']].get('source_identity')!=entry['source_identity']:raise ValueError('Evidence alias identity changed')
    existing[entry['id']]=entry
   state['evidence']=list(existing.values())
  jsonschema.validate(reply,decision_loop.analyst_schema(fidelity) if loop else SCHEMA)
  previous_synthesis=state.get('synthesis_identity')
  synthesis=digest({k:reply.get(k) for k in ['assessment','verdict','uncertainties','claims','missing_evidence','observations','interpretation','coverage','competing_explanations','adverse_findings','next_test']})
  # Reference integrity is checked, not scientific correctness or preferred outcome.
  valid_ids={x['id'] for x in state['evidence']}|({'initial-'+state['evidence_identity'][:12]} if state['initial_context'] else set())
  invalid=sorted({eid for claim in reply['claims'] for eid in claim['evidence_ids'] if eid not in valid_ids})
  wrong_comparison=fidelity and reply.get('answered_comparison_sha256')!=(state.get('question_record') or {}).get('comparison_sha256','unspecified')
  report=dict(analysis_state_snapshot=operation_view(state) if deterministic else None,answered_requested_comparison=not wrong_comparison,round=number,turn=turn,role=role,reply=reply,unverified_evidence_ids=invalid)
  path=base(root)/qid/'turns'/(str(turn)+'.json');records.seal(path,report)
  state=dict(state,turn=turn,working_notes=reply['assessment'],verdict=reply['verdict'],missing_evidence=reply['missing_evidence'],reports=state['reports']+[dict(source=str(path.relative_to(root)),sha256=sha(path))])
  structural_issue=(reply['verdict'] in ['supported','unsupported'] and (not reply['claims'] or any(not c['evidence_ids'] for c in reply['claims']))) or (reply['verdict']=='unresolved' and not reply['missing_evidence'])
  findings={x['claim']:x for x in state.get('findings',[])}
  for claim in reply['claims']:findings[claim['claim']]=claim
  state['findings']=list(findings.values())
  if reply['status']=='concluded' and not invalid and not structural_issue and not wrong_comparison:
   state['status']='concluded';save(root,state);return state
  if wrong_comparison:state['working_notes']+=' Comparison feedback: answer the exact requested comparison or return unresolved; do not substitute fixed_update for fixed_probe.'
  if structural_issue:state['working_notes']+=' Report feedback: link substantive claims to supplied evidence; for unresolved verdict name the exact missing evidence.'
  if invalid:
   state['working_notes']+=' Citation feedback: unknown evidence identities '+str(invalid)+'. Revise references or state unresolved.'
  state['synthesis_identity']=synthesis
  if loop and previous_synthesis==synthesis and not reply['commands']:
   state['handoff']=dict(reason='unchanged_synthesis',round=number,turn=turn,question_still_owned=True,instruction='PI: inspect partial report; reassign only with new evidence or explicit defect/reanalysis_reason. No turn cap or negative scientific verdict inferred.')
  prior=len(state['evidence'])
  known={e.get('content_identity') for e in state['evidence'] if e.get('content_identity')}
  for i,command in enumerate(reply['commands']):
   try:item=metered(root,state,command,i,store,execute_command) if deterministic else execute_command(root,state,command,i)
   except (ValueError,KeyError,TypeError,OSError,RecursionError,OverflowError) as e:item=dict(id=next_evidence_id(state),error=str(e),missing_measurement=True)
   item['request']=command
   item['request_identity']=digest(command)
   item['content_identity']=item.get('content_identity') or content_identity(item)
   previous=next((e['id'] for e in state['evidence'] if e.get('content_identity')==item['content_identity']),None)
   if previous:item['repeat_of']=previous
   state['evidence']=state['evidence']+[item]
   if deterministic:remember(state,item)
  state['latest_evidence_count']=len(state['evidence'])-prior
  scientific=[e for e in state['evidence'][prior:] if not deterministic or e.get('request',{}).get('kind')!='help']
  if scientific and all(e['content_identity'] in known or 'error' in e for e in scientific):
   state['handoff']=dict(reason='no_new_evidence',round=number,turn=turn,question_still_owned=True,instruction='PI: inspect partial findings and missing evidence. Existing reviewer retains ownership, paused pending explicit reanalysis_reason with a new retrieval or narrower question. Repeated reads are not progress.')
  save(root,state)
  # Retain ownership across rounds/resources without generating empty extra turns.
  if not reply['commands'] or (len(state['evidence'])>prior and all('error' in e for e in state['evidence'][prior:])):return state
 return state

def pending(root):
 return [read_question(root,p.parent.name) for p in sorted(base(root).glob('*/CURRENT.json')) if read_question(root,p.parent.name)['status']=='working' and not read_question(root,p.parent.name).get('handoff')]

def view(root):
 rows=[]
 for p in sorted(base(root).glob('*/CURRENT.json')):
  v=read_question(root,p.parent.name);item={k:v[k] for k in ['id','question','owner_role','status','turn','verdict','working_notes','missing_evidence','reports']}
  from .analysis_state import view as operation_view
  item['analysis_state']=operation_view(v)
  item['handoff']=v.get('handoff');item['accumulated_findings']=v.get('findings',[])
  item['evidence_index']=[{k:e[k] for k in ['id','source_identity','result_source','result_sha256','figure','figure_sha256','error','request','request_identity','content_identity','repeat_of','retained_source','retained_sha256'] if k in e} for e in v['evidence']]
  if v['reports']:
   ref=v['reports'][-1];path=Path(root)/ref['source']
   if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Unsafe owned-report reference')
   if sha(path)!=ref['sha256']:raise ValueError('Owned report changed')
   item['latest_report']=records.unseal(path)['reply']
  rows.append(item)
 return dict(version=VERSION,questions=rows,instruction='An interpretive analyze plan assigns the existing reviewer ownership until an evidence-linked conclusion. Open questions continue automatically; do not create duplicate analyze requests for their pages. Pure table/diagnostic queries remain model-free. To revisit an identified question, use request.analysis_owner_id with its question and a reanalysis_reason. Reports are analyst judgments for independent critic review; only PI schedules experiments.')
