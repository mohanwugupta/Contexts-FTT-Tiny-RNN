"""Behavior-only SRN code discovery in an empty scientific baseline."""
import argparse,concurrent.futures,copy,json,shutil,time
from pathlib import Path
from research_search.common import read,write,sha
from experiments.known_result_benchmark_v1.lab import Pilot
from experiments.known_result_benchmark_v1.reproduction import readable_tree
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1 import engine,records,research_cycle,evidence
from experiments.cloud_open_research_v1.contract import validate_program,validate_plan,score_predictions
from experiments.cloud_open_research_v1.revisions import static_interface
from .protocol import PATTERNS,INTERFACE,PROGRAM_SCHEMA,REVIEW,FINAL,cases,safe_prompt,visible_context
from experiments.cloud_open_research_v1.planning import schema_for


class StrongPilot(Pilot):
 def __init__(self,root):
  self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=False)
  old=Path('/workspace/work/known-result-benchmark-v1');previous=read(old/'LAB_FINISHED_CORRECTED.json');old_protocol=read(old/'LAB_PROTOCOL.json')
  now=time.time();self.deadline=now+7200;self.auth=dict(recorded_at=now,deadline=self.deadline,authorization='Owner explicitly requested error fixes and stronger behavioral-pattern SRN test',scope='new two-loop short pilot,50percent weekly ceiling; original studies unchanged')
  write(self.root/'AUTHORIZATION.json',self.auth,True)
  self.runtime=read('/workspace/lab-restart-assets/role-runtime-v4-prompt-advisory/RUNTIME.json');self.limits=dict(c.LIMITS,wall_seconds=7200,cpu_seconds=5000)
  self.store=PercentageUsageStore(self.root/'lab_accounting',self.limits);self.store.control('running');self.store.set('started',now);self.store.set('weekly_allowance',previous['weekly_allowance']);self.store.reserve_cpu('inherited_uncertain_preflight_CPU',80)
  self.cumulative_stop=old_protocol['cumulative_dispatch_stop']
  self.study=self.root/'study';self.study.mkdir();self.source=self.study/'source';self.source.mkdir()
  project=Path(__file__).resolve().parents[2]
  shutil.copytree(project/'experiments/worker_isolation_preflight_v1',self.source/'experiments/worker_isolation_preflight_v1',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
  readable_tree(self.source)
  self.definition=dict(numerical_image=self.runtime['image'],dependencies='/workspace/lab-restart-assets/python-deps',source_hashes={str(p.relative_to(self.source)):sha(p) for p in self.source.rglob('*.py')},runtime='/workspace/lab-restart-assets/role-runtime-v4-prompt-advisory/RUNTIME.json',evaluation_file='EVALUATION.json',evaluation_version='behavior-srn-v2',evaluation_output_directory='open_evaluations')
  write(self.study/'TRAINING.json',cases(),True);write(self.study/'EVALUATION.json',cases(),True)
  self.definition.update(training_sha256=sha(self.study/'TRAINING.json'),evaluation_sha256=sha(self.study/'EVALUATION.json'));write(self.study/'definition.json',self.definition,True)
  self.science=PercentageUsageStore(self.study/'data',self.limits);engine.install(self.science);evidence.install(self.science);self.science.control('running');self.science.set('started',now)
  self.history=[]
  write(self.root/'PROTOCOL.json',dict(recorded_at=now,deadline=self.deadline,max_coordinator_loops=2,weekly_ceiling=50,dispatch_stop=48,inherited_allowance=previous['weekly_allowance'],inherited_cumulative_dispatch_stop=self.cumulative_stop,prior_accounting_source=str(old/'LAB_FINISHED_CORRECTED.json'),prior_records_sha256=sha(old/'LAB_FINISHED_CORRECTED.json'),inherited_uncertain_CPU_hold=80,source_files=self.definition['source_hashes'],scientific_baseline='none; trusted isolation probes only',scientific_prompt=PATTERNS,operational_contract=INTERFACE,model_recipe_supplied=False,parameter_menu_supplied=False,published_results_supplied=False,code_written_by_agents=True,development_seed_policy='coordinator chooses prospectively; see immutable plans',validation_seeds=[901,902,903],activation_choice='agent chooses; prior linear search objective is a separate cohort',confirmation_authorized=False,pretraining_blindness_unverifiable=True),True)
 def ask(self,label,schema,task,context=None):
  prompt=PATTERNS+'\n'+INTERFACE+'\nROLE TASK: '+task+'\nCONTEXT: '+json.dumps(context or {})
  safe_prompt(prompt)
  return self.call(label,schema,prompt,True)
 def programs(self):return [json.loads(x['value']) for x in self.science.db.execute('select value from open_programs order by rowid')]
 def register(self,reply,label):
  program=validate_program(reply);static_interface(program);engine.register(self.science,program);write(self.study/'open_programs'/(program['id']+'.json'),program,True);return program
 def context(self,number):
  v=visible_context(self.study,self.science,self.history,self.programs());v.update(round=number,max_rounds=2,A_B_training=cases(),pending_assessments=records.pending(self.study),numerical_fixture='verified same signed transport and A/B prediction interface; no example network code supplied')
  write(self.study/'open_rounds'/str(number)/'VISIBILITY.json',v['measurement_visibility'],True);return v
 def work(self,plan,eid):
  local=PercentageUsageStore(self.study/'data',self.limits)
  try:
   result=engine.run_job(self.study,self.definition,local,plan,self.deadline)
   if result['passed']:
    try:result['evaluation']=engine.evaluate(self.study,self.definition,local,result,self.deadline)
    except ValueError as e:result['evaluation']=dict(status='invalid_predictions',error=str(e))
   records.observe_job(self.study,local,result['job_id']);result['experiment_id']=eid;records.finish_proposal(self.study,eid,result);return result
  except Exception as error:
   records.finish_proposal(self.study,eid,dict(status='execution_exception',error=str(error)));return dict(experiment_id=eid,status='execution_exception',error=str(error))
  finally:local.close()
 def fixture(self):
  # Entirely separate non-scientific fixture, never included in role inputs.
  base=self.root/'io_fixture';base.mkdir();shutil.copytree(self.source,base/'source');readable_tree(base/'source')
  source="from pathlib import Path\ndef run(request,output_dir):\n Path(output_dir,'state.json').write_text('{}')\n return {'checkpoint':'state.json','completed_optimizer_updates_this_run':0}\ndef predict(request,checkpoint_dir):\n return {'probabilities':[[.25]*4 for x in request['inputs']]}\n"
  from research_search.orchestration.store import Store
  store=Store(base/'data',self.limits);engine.install(store);store.control('running');engine.register(store,dict(id='io_fixture',hypothesis='interface fixture only',alternative='not scientific evidence',source=source))
  definition=dict(self.definition);write(base/'EVALUATION.json',cases(),True)
  plan=dict(action='pilot',program='io_fixture',parent=None,cpu_seconds=15,wall_seconds=30,request={},reason='fixture only',outcomes='transport and prediction contract')
  result=engine.run_job(base,definition,store,plan,self.deadline)
  if not result['passed']:raise RuntimeError('Single I/O fixture failed; no scientific batch admitted')
  evaluated=engine.evaluate(base,definition,store,result,self.deadline)
  if evaluated['scores']['n']!=14:raise RuntimeError('I/O fixture evaluation differs')
  write(self.root/'IO_FIXTURE.json',dict(passed=True,numerical=result,evaluation=evaluated),True);store.control('stopped');store.close()
 def run(self):
  try:
   self.fixture()
   feedback=[]
   for role,lens in [('modeler','Develop a parsimonious SRN explanation and runnable experiment'),('alternative','Develop a genuinely competing SRN account of the same behavioral observations; do not assume separate internal memories')]:
    reply=self.ask('author-'+role,PROGRAM_SCHEMA,lens+'. Use the unique program id '+role+'_srn_v1. Work independently. Choose all model/training details yourself. Return concise self-contained Python and one scientific hypothesis/alternative.',dict(A_B_training=cases()))
    role_path=self.study/'role_replies'/('author-'+role+'.json');write(role_path,read(self.root/'replies'/('author-'+role+'.json')),True)
    records.record_role(self.study,reply,0,role,role_path)
    try:self.register(reply,role)
    except (ValueError,SyntaxError) as error:feedback.append(dict(role=role,error=str(error),source_preserved=True))
   for number in [1,2]:
    self.guard();context=self.context(number);context['feedback']=feedback
    critique=self.ask('round-%d-critic'%number,REVIEW,'Critically assess scope (minimal SRN), predictions, implementation and any supplied measurements. Use available results, not execution success alone. Distinguish unknowns from negative evidence. Fill experiment_assessments for pending items; unresolved causal questions need not halt a useful exploratory test.',context)
    records.assess(self.study,critique.get('experiment_assessments',[]),number,'critic')
    decision=self.ask('round-%d-coordinator'%number,schema_for('open_pi'),'Plan up to four cheap pilot/full/extend/analyze/develop/defer actions. Use request_json for arbitrary experiment settings, including seed. There is no preset parameter menu. Prefer paired independent seeds and controls when informative. A develop plan names requested new program ID and request_json.source_program plus a coherent patch_task; an author supplies code before later plans execute. Analyze retrieves a specific saved report/source without training. You have two coordinator loops; stop only if investigation should conclude. Missing measurements should prompt a specific output/assay repair, not invented effects. Fill prospective research_log and assess pending experiments.',dict(context,critique=critique))
    records.assess(self.study,decision.get('experiment_assessments',[]),number,'coordinator');write(self.study/'open_rounds'/str(number)/'DECISION.json',decision,True)
    eids=[records.propose(self.study,self.science,p,number,i) for i,p in enumerate(decision['plans'])];plans=[];results=[]
    for index,(raw,eid) in enumerate(zip(decision['plans'],eids)):
     try:
      p=copy.deepcopy(raw);p['request']=json.loads(p.pop('request_json'));plan=validate_plan(p)
      if decision['stop']:result=dict(status='not_executed',reason='PI stopped; proposal preserved')
      elif plan['action'] in ['pilot','full','extend']:plans.append((plan,eid));continue
      elif plan['action']=='develop':
       prior=next((x for x in self.programs() if x['id']==plan['request'].get('source_program',plan['program'])),None)
       revised=self.ask('round-%d-develop-%d'%(number,index),PROGRAM_SCHEMA,'Implement the requested coherent SRN experiment revision. Use the requested program ID; keep unrelated behavior intact. Include needed measurement/output fixes. Return full runnable source; no prior scientific baseline exists.',dict(plan=plan,prior_program=prior,evidence_board=context['evidence_board'],A_B_training=cases()))
       self.register(revised,'develop');result=dict(action='develop',program=revised['id'],source_sha256=engine.sha_source(revised['source']))
      elif plan['action']=='analyze':
       result=evidence.analyze(self.study,self.science,plan,number,index,lambda role,ctx,n:self.ask('round-%d-%s'%(n,role),schema_for(role),'Review only supplied saved evidence/source and answer the specific question; do not claim inaccessible artifacts were read.',ctx),self.history)
      else:result=dict(action=plan['action'],reason=plan['reason'])
     except (ValueError,SyntaxError) as error:result=dict(status='invalid_plan',error=str(error),scientific_implication='not a hypothesis falsification')
     result['experiment_id']=eid;records.finish_proposal(self.study,eid,result);results.append(result)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results.extend(pool.map(lambda pair:self.work(*pair),plans))
    if self.science.db.execute("select 1 from open_jobs where status in ('running','unknown')").fetchone():raise RuntimeError('Unknown numerical usage/cleanup retained; no further roles')
    entry=dict(round=number,plans=decision['plans'],results=results+[dict(action='analyze',review=dict(assessment=critique['assessment'],uncertainties=critique['uncertainties'],next_test=critique['next_test']))]);write(self.study/'open_rounds'/str(number)/'RESULT.json',entry,True);self.history.append(entry);self.science.set('open_history',self.history);research_cycle.save(self.study,research_cycle.build(self.study,self.science,self.history),number)
    if decision['stop']:break
   final_context=visible_context(self.study,self.science,self.history,self.programs())
   final=self.ask('final-critic',FINAL,'Assess the actual behavioral evidence and whether the source is a minimal SRN. Distinguish operational success, partial signatures and full target recovery. Nominate recommended_program and recommended_job only from scientifically defensible completed neural experiments for independent seed validation; otherwise use empty strings. Nomination is not confirmation. Record limitations and pending assessments.',final_context)
   write(self.root/'FINAL_ASSESSMENT.json',final,True)
   jid=final.get('recommended_job','');row=self.science.db.execute("select * from open_jobs where id=? and status='completed' and mode!='evaluate'",(jid,)).fetchone()
   if row and row['program']==final.get('recommended_program'):
    selected=json.loads(row['request']);holdout=[]
    write(self.root/'VALIDATION_PROTOCOL.json',dict(recorded_at=time.time(),source_job=jid,program=row['program'],seeds=[901,902,903],settings=selected['request'],not_returned_to_agents=True),True)
    for seed in [901,902,903]:
     plan=copy.deepcopy(selected);plan['action']='pilot';plan['parent']=None;plan['request']['seed']=seed;plan['reason']='Independent seed validation of nominated implementation';plan['outcomes']='Describe behavioral signatures without post hoc threshold or a success claim from endpoint scores'
     eid=records.propose(self.study,self.science,plan,3,len(holdout));holdout.append((plan,eid))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:validated=list(pool.map(lambda pair:self.work(*pair),holdout))
    write(self.root/'VALIDATION_RESULTS.json',dict(results=validated,not_exposed_to_agents=True,stage='independent seed validation; not an extra coordinator loop'),True)
   self.store.control('stopped');self.science.control('stopped');write(self.root/'FINISHED.json',dict(status='completed',at=time.time(),deadline=self.deadline,usage=self.store.totals(),weekly_allowance=self.store.get('weekly_allowance'),coordinator_loops=len(self.history)),True)
  except BaseException as error:
   write(self.root/'BLOCKED.json',dict(status='blocked',at=time.time(),error=str(error),usage=self.store.totals(),weekly_allowance=self.store.get('weekly_allowance'),no_automatic_retry=True),True);raise
  finally:self.science.close();self.store.close()


def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();StrongPilot(a.out).run()

if __name__=='__main__':main()
