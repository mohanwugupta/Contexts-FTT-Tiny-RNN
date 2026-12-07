"""Future-only autonomous open-program loop; no live calls during development."""
import concurrent.futures,copy,json,time,threading,sqlite3,os,uuid
from pathlib import Path
from research_search.common import read,write,sha
from research_search.orchestration.queue import worker_lock
from research_search.orchestration.budget import BudgetError
from .contract import VERSION,validate_program,validate_plan,digest
from . import engine,records,empirical_flow,productivity,research_cycle
from .planning import PROPOSERS


def default_cases(development,include_mixed=True):
 cases=[];training=[]
 cues={'A':[1,0,0],'B':[0,1,0],'C':[0,0,1],'NoContext':[0,0,0]}
 if include_mixed:cues['Mixed']=[.5,.5,0]
 for task in development['tasks']:
  path=task['path']
  for context,cue in cues.items():
   for i in range(len(path)-1):
    case=dict(input=dict(prefix=path[:i+1],position=i,context=context,cue=cue),label=path[i+1])
    cases.append(case)
    if context in ['A','B']:training.append(case)
 return cases,training


def prepare(out,runtime,image,dependencies,*,workers=4,budget_from=None,wall_hours=48,weekly_limit=None,round_cap=300):
 from experiments.cloud_development_search_v1 import controller as c
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 if workers!=4:raise ValueError('Open protocol uses at most four independent jobs')
 if type(round_cap) is not int or round_cap not in [300,1000]:raise ValueError('Owner-approved round cap required')
 if type(wall_hours) is not int or wall_hours not in [48,72]:raise ValueError('Supported fresh window is48 or72 hours')
 if weekly_limit is not None and (type(weekly_limit) is not int or weekly_limit!=50):raise ValueError('Explicitly approved new quota ceiling is50 percent')
 if budget_from is None:raise ValueError('Provide --budget-from to preserve the existing approved percentage allowance; no implicit reset')
 import sqlite3
 budget_root=Path(budget_from).resolve();inherited=read(budget_root/'definition.json')
 policy_keys=['usage_budget_mode','aggregate_token_cap','percentage_budget_owner_approved','weekly_baseline','owner_weekly_limit','stop_dispatch_percent','weekly_max_percentage_points','weekly_cumulative_dispatch_stop']
 policy={k:inherited[k] for k in policy_keys}
 with sqlite3.connect((budget_root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as old:
  record=old.execute("SELECT value FROM meta WHERE key='weekly_allowance'").fetchone()
  if record is None:raise ValueError('Saved approved quota checkpoint required')
  allowance=json.loads(record[0])
  unknown=[dict(id=row[0],reservation=row[1],status=row[2]) for row in old.execute("SELECT id,reserved,status FROM calls WHERE status!='reconciled'")]
  prior_results=[]
  for candidate,value in old.execute('SELECT id,value FROM results'):
   result=json.loads(value);arm=result.get('arms',{}).get('candidate',{})
   node=old.execute('SELECT proposal FROM nodes WHERE id=?',(candidate,)).fetchone()
   prior_results.append(dict(candidate=candidate,config=json.loads(node[0]).get('config') if node else None,classification=result.get('classification'),competence_passed=arm.get('competence_passed'),competence_planned=arm.get('competence_planned'),means=arm.get('means',{}),counts=arm.get('counts',{})))

 c.prepare(out,runtime,image,dependencies,workflow='deliberation',proposal_pool_size=4,numerical_workers=4,import_historical=False,wall_seconds=wall_hours*3600)
 root=Path(out).absolute();definition=read(root/'definition.json')
 for field in ['old_planning_holds','old_provider_usage','seeds','workflow_protocol','deliberation_start_round','proposal_pool_size','numerical_dispatch_version','numerical_accounting']:definition.pop(field,None)
 definition.update(policy)
 if weekly_limit is not None:
  ceiling=allowance['spent']+max(0,weekly_limit-allowance['last_percent'])
  definition.update(percentage_policy_version='weekly-total-ceiling-v2',owner_weekly_limit=weekly_limit,stop_dispatch_percent=weekly_limit-2,weekly_max_percentage_points=ceiling,weekly_cumulative_dispatch_stop=max(0,ceiling-2),weekly_limit_owner_approval=dict(total_weekly_ceiling=weekly_limit,inherited_allowance=allowance,scope='total weekly used percent including existing usage'))
 definition.update(max_rounds=round_cap,extended_round_cap_owner_approved=round_cap==1000,evaluation_version='five-context-development-v2',evaluation_file='EVALUATION.json',evaluation_output_directory='open_evaluations_v2')
 definition['research_records_version']=records.VERSION
 definition['research_cycle_version']=research_cycle.VERSION
 definition['open_seed_policy']='Explicit per-request seeds/trial ids; no fixed two-seed count'
 definition['open_dispatch_version']=VERSION
 definition.update(experiment_protocol=VERSION,open_optimizer_accounting='unverified; kernel CPU/wall limits replace exact step accounting for arbitrary code',open_confirmation_authorized=False)
 inherited_evidence=read(budget_root/'PRIOR_EVIDENCE.json') if (budget_root/'PRIOR_EVIDENCE.json').exists() else None
 open_results=[dict(round=p.parent.name,result=read(p)) for p in sorted((budget_root/'open_rounds').glob('*/RESULT.json'))]
 write(root/'PRIOR_EVIDENCE.json',dict(source=str(budget_root),historical_development_results=prior_results,inherited_evidence=inherited_evidence,prior_open_results=open_results,interpretation='Historical behavioral results; not confirmation of the new target or proof of representation splitting. Negative effects and inconclusive labels retained.'))
 definition['prior_evidence_sha256']=sha(root/'PRIOR_EVIDENCE.json')
 cases,training=default_cases(definition['development']);write(root/'EVALUATION.json',cases,True);write(root/'TRAINING.json',training,True)
 definition['quota_provenance']=dict(source=str(budget_root),checkpoint=allowance,unknown_call_holds=unknown,inherited_provenance=inherited.get('quota_provenance'),no_allowance_reset=True)
 for path in (budget_root/'communication/messages').glob('*.json'):
  message=read(path)
  if message.get('persistent') or message.get('kind')=='guidance' or message.get('request_report') is False:
   write(root/'communication/messages'/path.name,dict(message,inherited_from=str(path),kind='guidance',persistent=True),True)
 definition['evaluation_sha256']=sha(root/'EVALUATION.json');definition['training_sha256']=sha(root/'TRAINING.json')
 package=Path(__file__).parent
 definition['open_source_hashes']={str(path.relative_to(package)):sha(path) for path in package.glob('*.py')}
 write(root/'definition.json',definition)
 store=open_usage_store(root/'data',definition)
 try:engine.install(store);store.set('numerical_dispatch',None);store.set('manual_checkpoints',False);store.set('definition',definition);store.set('weekly_allowance',allowance)
 finally:store.close()
 return dict(prepared=True,out=str(root),experiment_protocol=VERSION,numerical_workers=4,launched=False)


def summarize_program(row):
 value=json.loads(row['value'])
 return dict(id=value['id'],hypothesis=value['hypothesis'],alternative=value['alternative'],source_sha256=engine.sha_source(value['source']),program_manifest_sha256=row['hash'],source_characters=len(value['source']))


def compact_history(history,max_chars=22000):
 recent=[]
 for entry in history[-8:]:
  results=[]
  for result in entry.get('results',[]):
   if result.get('action')=='analyze':
    review=result.get('review',{})
    item=dict(action='analyze',review={k:str(review.get(k,''))[:n] for k,n in [('assessment',1300),('next_test',900),('uncertainties',500)]})
    if result.get('table_result') is not None:
     from .evidence_service import preview
     item['table_result']=preview(result['table_result'])
     item['model_calls']=result.get('model_calls',0)
    item.update({k:result[k] for k in ['evidence_id','evidence_sha256','evidence_complete','review_reused','review_origin_round','requested_focus_not_reassessed'] if k in result})
   elif result.get('action')=='develop':item={k:result.get(k) for k in ['action','program','source_sha256','audit','deferred_work','backlog_saved']}
   else:
    item={k:result[k] for k in ['job_id','program','mode','passed','CPU_seconds','status','evaluation','artifact_manifest_sha256','error','human_protocol_audit'] if k in result}
    if result.get('untrusted_claims') is not None:item['untrusted_claims_preview']=json.dumps(result['untrusted_claims'],sort_keys=True,ensure_ascii=False)[:400]
    if result.get('untrusted_log_tails'):item['untrusted_error_preview']=json.dumps(result['untrusted_log_tails'],sort_keys=True,ensure_ascii=False)[-400:]
    if not item:item=dict(action=result.get('action'),preview=str(result)[:500])
   results.append(item)
  recent.append(dict(round=entry.get('round'),status=entry.get('status'),results=results,errors=entry.get('errors',[])[:4],proposal_feedback=entry.get('proposal_feedback',[])[:4]))
 if len(json.dumps(recent))>max_chars:
  for entry in recent:
   for item in entry['results']:
    for key in ['untrusted_claims_preview','untrusted_error_preview']:
     if key in item:item[key]=item[key][:160]
 while len(recent)>1 and len(json.dumps(recent))>max_chars:recent.pop(0)
 return dict(recent_rounds=recent,older_rounds_retained=max(0,len(history)-len(recent)),total_rounds=len(history),retrieval='Use saved result/artifact identities for focused retrieval; completed reviews are retained and cached')


def prior_view(value):
 # Keep the historical archive intact; avoid resending every old numeric cell.
 summary={k:value[k] for k in ['prior_source','full_evidence_archive','full_evidence_sha256','completed_open_pilot','target_version','interpretation'] if k in value}
 rows=value.get('historical_results',value.get('historical_development_results',[]))
 if not rows and isinstance(value.get('inherited_evidence'),dict):
  inherited=prior_view(value['inherited_evidence']);inherited.update(summary);return inherited
 summary['historical_result_count']=len(rows)
 summary['historical_result_index']=[{k:r.get(k) for k in ['candidate','classification','config_changes']} for r in rows]
 if len(json.dumps(summary))>8000:summary['historical_result_index']=[{k:r.get(k) for k in ['candidate','classification']} for r in rows]
 return summary


def run(out,auth,*,call=None,execute=None):
 from experiments.cloud_development_search_v1 import controller as c
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 root=Path(out).resolve();definition=read(root/'definition.json')
 if definition.get('experiment_protocol')!=VERSION:raise ValueError('Open prepared definition required')
 if (root/'MIGRATION.json').exists():raise ValueError('Open protocol never migrates an existing live campaign')
 for name,value in definition['open_source_hashes'].items():
  if sha(Path(__file__).parent/name)!=value:raise ValueError('Prepared open source changed')
 for name,value in definition['controller_hashes'].items():
  if sha(c.ROOT/name)!=value:raise ValueError('Prepared controller changed')
 if sha(definition['runtime'])!=definition['runtime_sha256']:raise ValueError('Role runtime changed')
 if sha(root/definition.get('evaluation_file','EVALUATION.json'))!=definition['evaluation_sha256'] or sha(root/'TRAINING.json')!=definition['training_sha256'] or sha(root/'PRIOR_EVIDENCE.json')!=definition['prior_evidence_sha256']:raise ValueError('Pinned study inputs changed')
 runtime=read(definition['runtime']);store=open_usage_store(root/'data',definition);deadline=store.get('started')+store.limits['wall_seconds']
 history=store.get('open_history') or []
 stopped=threading.Event()
 def progress():
  while not stopped.is_set():
   try:
    with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
     db.row_factory=sqlite3.Row
     active=[dict(r) for r in db.execute("SELECT id,program,mode,parent,status FROM open_jobs WHERE status='running'")]
     counts=dict(db.execute('SELECT status,count(*) FROM open_jobs GROUP BY status'))
    write(root/'OPEN_PROGRESS.json',dict(at=time.time(),active_jobs=active,job_counts=counts,optimizer_updates=None))
    write(root/'HEARTBEAT.json',dict(at=time.time(),pid=os.getpid(),deadline=deadline,protocol=VERSION))
   except Exception as error:write(root/'OPEN_PROGRESS_ERROR.json',dict(error=str(error)[:500]))
   stopped.wait(5)
 heartbeat=None
 def ask(role,context,number):
  from .context_records import freeze
  context=freeze(root,number,role,context)
  path=root/'open_rounds'/str(number)/(role+'.json');identity=digest(context)
  if path.exists():
   saved=read(path)
   if saved['context_sha256']!=identity:raise ValueError('Immutable open role context changed')
   records.record_role(root,saved.get('reply',{}),number,role,path)
   if saved.get('recoverable_error'):raise c.RecoverableRoleError(saved['recoverable_error'])
   return saved['reply']
  if call is None:engine.storage_guard(root,extra_bytes=3*(Path(runtime['source'])/'codex').stat().st_size)
  try:reply=call(role,context,number) if call else c.call_role(root,definition,store,runtime,Path(auth),number,role,context,deadline)
  except c.RecoverableRoleError as error:
   write(path,dict(context_sha256=identity,recoverable_error=str(error)),True)
   records.record_role(root,{},number,role,path)
   raise
  else:
   # Persist the phase before optional storage work, so a later maintenance
   # failure cannot erase an already-accounted role or require another call.
   write(path,dict(context_sha256=identity,reply=reply),True)
   records.record_role(root,reply,number,role,path)
  finally:
   if (call is None or definition.get('custom_role_snapshot_maintenance')) and store.get('status')=='running':
    from .storage import maintain
    maintain(root,definition,store)
  return reply
 def work(plan):
  local=open_usage_store(root/'data',definition)
  try:
   result=engine.run_job(root,definition,local,plan,deadline)
   if result['passed'] and time.time()>=deadline:
    result['evaluation']=dict(status='not_admitted_after_deadline',checkpoint_retained=True)
   elif result['passed']:
    try:result['evaluation']=engine.evaluate(root,definition,local,result,deadline)
    except ValueError as error:result['evaluation']=dict(status='invalid_predictions',error=str(error)[:1000])
   records.observe_job(root,local,result['job_id'])
   return result
  finally:local.close()
 try:
  with worker_lock(root/'dispatcher'):
   from . import evidence
   evidence.install(store)
   if definition.get('durable_backup'):
    from .durable_backup import checkpoint
    checkpoint(root,store,'startup',definition['durable_backup'])
   heartbeat=threading.Thread(target=progress,daemon=True);heartbeat.start()
   if store.db.execute("SELECT 1 FROM open_jobs WHERE status IN ('running','unknown')").fetchone():raise RuntimeError('Interrupted/unknown open jobs require explicit reconciliation; no replay')
   from .recovery import validate_acknowledged_holds
   validate_acknowledged_holds(root,definition,store)
   start=store.get('open_next_round') or 1
   for number in range(start,definition.get('max_rounds',300)+1):
    store.check();engine.storage_guard(root)
    if time.time()>=deadline or (root/'STOP_REQUESTED').exists():
     c.state(root,status='completed',round=number,phase='admission_closed');break
    if definition.get('analysis_owner_version')=='analysis-owner-v1':
     from .analysis_owner import pending,run_question
     for owned in pending(root):run_question(root,owned['id'],number,ask,store=store)
    context=dict(empirical_flow=empirical_flow.summarize(history) if definition.get('infrastructure_version')!='consolidated-lab-v1' else None,prior_evidence=prior_view(read(root/'PRIOR_EVIDENCE.json')),review_memory=evidence.memory(store) if definition.get('infrastructure_version')!='consolidated-lab-v1' else None,history=compact_history(history),programs=[summarize_program(r) for r in store.db.execute('SELECT * FROM open_programs ORDER BY rowid DESC LIMIT 12')],A_B_training=read(root/'TRAINING.json'),evaluation_contract=definition.get('evaluation_contract','Four-symbol probabilities on matched A/B/C/NoContext and, when enabled by the pinned evaluation version, Mixed=[0.5,0.5,0] prefixes. Mixed uses the actual cue through the model; it is not an average of predictions. NoContext=[0,0,0]. Host labels are not provided. Common evaluation is development-only.'),evaluation_version=definition.get('evaluation_version','four-context-development-v1'),remaining_wall_seconds=max(0,deadline-time.time()),research_logging=dict(pending_assessments=records.pending(root),instruction='Use the same existing critic/PI turn to compare sealed predictions with observations; missing evidence is inconclusive. No new scientific acceptance gate.'))
    input_path=root/'open_rounds'/str(number)/'INPUT.json'
    if definition.get('evidence_throughput_version'):
     # Replace overlapping long previews with bounded linked summaries rather
     # than appending another full copy of the same evidence to every turn.
     context['history']=compact_history(history,max_chars=8000)
     if definition.get('infrastructure_version')!='consolidated-lab-v1':
      context['review_memory']=evidence.memory(store,max_chars=4000)
      context['evidence_brief']=productivity.brief(history)
     context['research_efficiency']=productivity.metrics(store,history,root)
    if definition.get('research_cycle_version')==research_cycle.VERSION:
     board=research_cycle.build(root,store,history)
     if definition.get('infrastructure_version')!='consolidated-lab-v1':context['evidence_board']=research_cycle.context(board)
     context['research_cycle']=dict(version=research_cycle.VERSION,stages=research_cycle.STAGES,policy='advisory; no automatic retry, promotion or changed admission',full_board='research_cycle/rounds',confirmation_authorized=False)
    if definition.get('infrastructure_version')=='consolidated-lab-v1':
     from .memory import packet
     context['research_memory']=packet(root,store,history,board if definition.get('research_cycle_version')==research_cycle.VERSION else None)
     for duplicate in ['review_memory','evidence_brief','evidence_board','empirical_flow']:
      context.pop(duplicate,None)
    from experiments.srn_scaffolding_ab_v1.protocol import context as scaffolding_context
    scaffold=scaffolding_context(definition,history)
    if scaffold is not None:context['research_scaffolding']=scaffold
    from . import decision_loop
    if definition.get('decision_loop_version')==decision_loop.VERSION:context['decision_loop']=decision_loop.packet(root)
    if input_path.exists():context=read(input_path)
    else:write(input_path,context,True)
    feedback=[]
    for role in (PROPOSERS if not context['programs'] else []):
     try:
      role_context=dict(context)
      previous=root/'open_rounds'/str(number-1)/(role+'.json')
      if previous.exists():
       prior=read(previous).get('reply')
       if prior:role_context['previous_attempt_preview']=dict(id=prior.get('id'),source_preview=prior.get('source','')[:12000],truncated=len(prior.get('source',''))>12000)
      proposal=ask(role,role_context,number);engine.register(store,proposal)
      write(root/'open_programs'/(proposal['id']+'.json'),proposal,True)
     except c.RecoverableRoleError as error:feedback.append(dict(role=role,status='metered_output_unavailable',reason=str(error)))
     except (ValueError,SyntaxError) as error:feedback.append(dict(role=role,status='invalid_program',reason=str(error)[:1000]))
    context['programs']=[summarize_program(r) for r in store.db.execute('SELECT * FROM open_programs ORDER BY rowid DESC LIMIT 12')];context['feedback']=feedback
    try:
     critique=ask('open_critic',context,number);context['critique']=critique
     decision=ask('open_pi',context,number)
    except c.RecoverableRoleError as error:
     history.append(dict(round=number,status='metered_review_unavailable',reason=str(error),programs_retained=True))
     with store.transaction():store.set('open_history',history);store.set('open_next_round',number+1)
     c.state(root,status='running',round=number,phase='open_review_unavailable');continue
    if definition.get('decision_loop_version')==decision_loop.VERSION:
     loop_record=decision_loop.record(root,number,critique,decision,context.get('decision_loop'))
     context['decision_loop_feedback']=loop_record['issues']
    write(root/'open_rounds'/str(number)/'DECISION.json',decision,True)
    experiment_ids=[records.propose(root,store,raw,number,i) for i,raw in enumerate(decision['plans'])]
    from .followup_actions import plan_result
    if decision['stop']:
     for index,eid in enumerate(experiment_ids):
      result=dict(status='not_executed',reason='PI stopped; proposal retained');records.finish_proposal(root,eid,result);plan_result(root,number,index,eid,result)
     c.state(root,status='completed',round=number,phase='open_stopped');break
    plans=[];results=[]
    for plan_index,raw in enumerate(decision['plans']):
     raw=copy.deepcopy(raw);eid=experiment_ids[plan_index];result_start=len(results)
     try:
      if 'request_json' in raw:raw['request']=json.loads(raw.pop('request_json'))
      plan=validate_plan(raw)
      if plan['action'] in ['pilot','full','extend']:plans.append((plan,eid))
      elif plan['action']=='develop':
       source_id=plan['request'].get('source_program',plan['program'])
       if not isinstance(source_id,str):raise ValueError('Revision source program must be an identifier')
       row=store.db.execute('SELECT value FROM open_programs WHERE id=?',(source_id,)).fetchone()
       if 'source_program' in plan['request'] and row is None:raise ValueError('Requested revision source program unavailable')
       patch_reply=None
       if definition.get('revision_protocol')=='anchored-patch-v1' and row is not None:
        from .revisions import apply_revision,patch_context,develop
        base=json.loads(row[0]);backlog=root/'open_rounds'/str(number)/('REVISION_BACKLOG_'+str(plan_index)+'.json')
        write(backlog,dict(original_plan=plan,scope='One coherent runnable requested change; unrelated requirements retained for later planning'),True)
        patch_input=patch_context(plan,base,compact_history(history,max_chars=8000 if definition.get('evidence_throughput_version') else 22000),read(root/'TRAINING.json'))
        if definition.get('evidence_throughput_version'):
         revised,patch_reply=develop(root,number,plan_index,base,patch_input,lambda role,ctx,n:ask(role,ctx,n))
        else:
         patch_reply=ask('open_patch_'+str(plan_index),patch_input,number)
         revised=apply_revision(base,patch_reply)
       else:revised=ask('open_revision_'+str(plan_index),dict(plan=plan,prior_program=json.loads(row[0]) if row else None,history=compact_history(history),A_B_training=read(root/'TRAINING.json')),number)
       engine.register(store,revised);write(root/'open_programs'/(revised['id']+'.json'),revised,True)
       results.append(dict(action='develop',program=revised['id'],source_sha256=digest(revised),audit=patch_reply.get('audit') if patch_reply else None,deferred_work=patch_reply.get('deferred_work') if patch_reply else [],backlog_saved=patch_reply is not None))
      elif plan['action']=='analyze':
       results.append(evidence.analyze(root,store,plan,number,plan_index,ask,history))
      else:results.append(dict(action=plan['action'],reason=plan['reason']))
     except c.RecoverableRoleError as error:results.append(dict(status='metered_output_unavailable',action=plan.get('action'),error=str(error)))
     except (ValueError,SyntaxError) as error:results.append(dict(status='invalid_plan',error=str(error)))
     if len(results)>result_start:
      results[-1]['experiment_id']=eid;records.finish_proposal(root,eid,results[-1]);plan_result(root,number,plan_index,eid,results[-1])
    # Batches are drained before another role or plan batch; independent job ledgers.
    c.state(root,status='running',round=number,phase='open_training',planned_open_jobs=[dict(program=p['program'],mode=p['action']) for p,eid in plans])
    def logged_work(plan,eid):
     try:
      value=(execute or work)(plan);value=dict(value,experiment_id=eid)
      records.finish_proposal(root,eid,value);plan_result(root,number,experiment_ids.index(eid),eid,value);return value
     except BaseException as error:
      failure=dict(status='execution_exception',error=str(error)[:1000]);records.finish_proposal(root,eid,failure);plan_result(root,number,experiment_ids.index(eid),eid,failure);raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
     futures=[pool.submit(logged_work,plan,eid) for plan,eid in plans]
     errors=[];budget_errors=[]
     for future in futures:
      try:results.append(future.result())
      except Exception as error:
       errors.append(str(error)[:1000])
       if isinstance(error,BudgetError):budget_errors.append(error)
    if store.db.execute("SELECT 1 FROM open_jobs WHERE status IN ('running','unknown')").fetchone():raise RuntimeError('Unknown or interrupted open execution held; no further role calls')
    result=dict(round=number,plans=decision['plans'],results=results,errors=errors,proposal_feedback=feedback,scientific_status='development_only')
    write(root/'open_rounds'/str(number)/'RESULT.json',result,True)
    records.seal_round(root,store,number)
    history.append(result)
    with store.transaction():store.set('open_history',history);store.set('open_next_round',number+1)
    if definition.get('evidence_throughput_version'):productivity.save(root,store,history,number)
    if definition.get('research_cycle_version')==research_cycle.VERSION:research_cycle.save(root,research_cycle.build(root,store,history),number)
    c.state(root,status='running',round=number,phase='open_review',completed_open_jobs=store.db.execute("SELECT count(*) FROM open_jobs WHERE status='completed'").fetchone()[0])
    if definition.get('durable_backup'):
     from .durable_backup import checkpoint
     checkpoint(root,store,number,definition['durable_backup'])
    if budget_errors:raise budget_errors[0]
   else:c.state(root,status='completed',phase='round_limit')
   return dict(out=str(root),history=history,status=read(root/'state.json').get('status'))
 except BudgetError as error:
  c.state(root,status='completed',phase='budget_boundary',error=str(error));return dict(out=str(root),history=history,status='completed')
 except BaseException as error:
  c.state(root,status='blocked',phase='open_failure',error=str(error)[:1000])
  if definition.get('durable_backup'):
   try:
    from .durable_backup import checkpoint
    checkpoint(root,store,'interrupted',definition['durable_backup'])
   except Exception as backup_error:write(root/'EMERGENCY_BACKUP_FAILURE.json',dict(error=str(backup_error)[:500],original_error=str(error)[:500]))
  raise
 finally:
  stopped.set()
  if heartbeat is not None:heartbeat.join(10)
  store.close()
