"""Two-loop reference review and answer-withheld configuration-recovery pilot.

Uses published restricted transports/accounting and the new evidence cycle.
No generated code is executed on the host. Recovery explores a fixed SRN class,
not unrestricted architecture/program discovery. Each call is fresh/ephemeral.
"""
import argparse,concurrent.futures,hashlib,json,math,re,resource,shutil,time,uuid
from pathlib import Path
import jsonschema
from research_search.common import read,write,sha
from experiments.cloud_role_runner_v1.docker import launch
from experiments.cloud_role_runner_v1.accounting import assess
from experiments.cloud_development_search_v1.native_auth import refresh_auth
from experiments.cloud_development_search_v1.percentage_budget import PercentageUsageStore
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1 import engine,records,research_cycle
from .reproduction import readable_tree

CONFIG=dict(type='object',additionalProperties=False,required=['weight_scale','context_scale','learning_rate','steps','block_size'],properties=dict(weight_scale=dict(type='number',minimum=0,maximum=10),context_scale=dict(type='number',minimum=0,maximum=10),learning_rate=dict(type='number',minimum=.00001,maximum=.1),steps=dict(type='integer',minimum=40,maximum=1000),block_size=dict(type='integer',minimum=2,maximum=40)))
CANDIDATE=dict(type='object',additionalProperties=False,required=['id','hypothesis','alternative','prediction','inconclusive_if','configuration'],properties=dict(id=dict(type='string',pattern='^[A-Za-z0-9_-]{1,40}$'),hypothesis=dict(type='string'),alternative=dict(type='string'),prediction=dict(type='string'),inconclusive_if=dict(type='string'),configuration=CONFIG))
PROPOSAL=dict(type='object',additionalProperties=False,required=['candidates','rationale'],properties=dict(candidates=dict(type='array',minItems=1,maxItems=3,items=CANDIDATE),rationale=dict(type='string')))
REVIEW=dict(type='object',additionalProperties=False,required=['assessment','limitations','next_test','recommended_id'],properties={k:dict(type='string') for k in ['assessment','limitations','next_test','recommended_id']})
DECISION=dict(type='object',additionalProperties=False,required=['selected_ids','reason','predicted_outcomes'],properties=dict(selected_ids=dict(type='array',minItems=1,maxItems=2,items=dict(type='string')),reason=dict(type='string'),predicted_outcomes=dict(type='string')))
TARGET='''Find a simple recurrent next-symbol predictor that learns the SAME sequence in contexts A and B yet shows context-dependent learning. Training in the active context should reduce its loss preferentially, with much less improvement in the inactive context; returning to a context should reveal a behavioral loss gap, with reasonably consistent context-specific learning over training. Hidden-state trajectories for the two cues should differ. Low endpoint loss alone is insufficient. Context carries no information about the correct next symbol. Negative and inconclusive evidence must be retained. This benchmark does not require C/no-context/mixed transfer, which is a different extension.
The fixed model is a single six-unit tanh RNN plus linear four-logit output, Gaussian-smoothed token input sigma0.7, two-dimensional one-hot cue supplied at every step, zero initial biases. Sequence=[0,1,2,0,3,1,2,3]. Initial weights are zero-mean Gaussian; weight_scale sets non-context matrices, context_scale sets context-input columns. You may choose these scales, Adam learning_rate, steps (sequence passes), and alternating-context block_size through the provided configuration interface. This is a bounded configuration-recovery benchmark, not unrestricted code/architecture discovery. No published winning settings or previous experiment evidence are supplied. Propose competing explanations and cheap discriminating tests before seeing results. Keep the biological target distinct from descriptive metrics. Metrics include absolute and signed block-boundary loss changes, frozen-parameter context losses at saved block boundaries and hidden-state trajectory separation. Absolute jumps do not establish a positive switching cost. No behavioral acceptance threshold is given. All selected runs save full history and checkpoints; logical update counts are reported, not an independently enforced optimizer meter.'''


def safe_b_prompt(prompt):
 forbidden=[r'Gupta',r'Taylor',r'2026\.11\.08',r'Same Movements, Different Skills',r'WITHHELD_EVALUATOR_CANARY',r'reproduction-corrected',r'paper-recovery-reference']
 if any(re.search(x,prompt,re.I) for x in forbidden):raise ValueError('Answer-withheld prompt failed information-boundary check')
 return True


def compact_report(r):
 keep=['seed','config','initial_parameter_sha256','completed_updates','published_mean_absolute_boundary_change','final_losses','final_centroid_distance','final_trajectory_separation','learning_failure','context_losses_at_block_boundaries','scope']
 out={k:r.get(k) for k in keep};bounds=out.get('context_losses_at_block_boundaries') or []
 # Compact curve view; all measurements remain in immutable report artifacts.
 if len(bounds)>3:
  out['context_losses_at_block_boundaries']=[bounds[0],bounds[1],bounds[-1]]
  out['omitted_boundary_measurements']=len(bounds)-3
 events=r.get('signed_boundary_events',[]);out['signed_boundary_summary']={}
 for direction in sorted({e['direction'] for e in events}):
  values=[e['signed_boundary_change'] for e in events if e['direction']==direction]
  out['signed_boundary_summary'][direction]=dict(mean=sum(values)/len(values),positive_fraction=sum(x>0 for x in values)/len(values),n=len(values))
 return out


class Pilot:
 def __init__(self,root):
  self.root=Path(root).resolve();self.auth=read(self.root/'AUTHORIZATION.json');self.deadline=self.auth['deadline'];self.runtime=read('/workspace/lab-restart-assets/role-runtime-v4-prompt-advisory/RUNTIME.json')
  if time.time()>=self.deadline:raise RuntimeError('Authorized pilot expired')
  self.limits=dict(c.LIMITS,wall_seconds=7200,cpu_seconds=5000)
  self.store=PercentageUsageStore(self.root/'lab_accounting',self.limits)
  if self.store.get('started') is not None:raise ValueError('Existing pilot run; no automatic replay')
  self.store.control('running');self.store.set('started',self.auth['recorded_at'])
  pre=read(self.root/'PREFLIGHT_CORRECTED_SUMMARY.json')
  previous=dict(spent=self.auth['prior_spent_percentage_points'],last_percent=self.auth['prior_last_provider_weekly_percent'],reset=self.auth['prior_quota_reset'])
  allowance=c.advance_allowance(previous,pre['weekly_window'],58);self.store.set('weekly_allowance',allowance)
  self.cumulative_stop=allowance['spent']+max(0,48-pre['weekly_percent'])
  self.store.reserve_cpu('prior-preflight-unknown',80)
  for label in ['account-quota-preflight-corrected']:
   v=read(self.root/label/'RECEIPT.json');self.store.reserve_cpu(label,80);self.store.reconcile_cpu(label,v['CPU_seconds']+v['relay_CPU_seconds'])
  write(self.root/'LAB_PROTOCOL.json',dict(recorded_at=time.time(),deadline=self.deadline,max_coordinator_loops_per_arm=2,weekly_ceiling=50,dispatch_stop=48,cumulative_start=allowance,cumulative_dispatch_stop=self.cumulative_stop,prior_unknown_CPU_hold_seconds=80,model='gpt-6.1-sol',thinking='medium',reference_review='original fixed sweep followed by agent interpretation; not agent-originated prospective replication',recovery='answer-withheld bounded configuration search with two independent specialist proposals, critic and PI',development_seeds=[101,102],heldout_seeds=[103,104,105],heldout_controls='selected config; global scale=.02 only; context scale=.02 only; both=.02; same optimizer/schedule',holdout_not_exposed_to_agents=True,information_boundary='ephemeral roles; only schema/runtime/work mounts; tools/memories/project docs disabled; no paper/baseline/reproduction transcript in role inputs',pretraining_contamination_unverifiable=True),True)
 def guard(self):
  self.store.check()
  if time.time()>=self.deadline:raise RuntimeError('Authorized pilot deadline reached')
  if self.store.db.execute("select 1 from calls where status!='reconciled'").fetchone():raise RuntimeError('Unknown call usage: no further model dispatch')
 def call(self,label,schema,prompt,withheld=False):
  self.guard()
  if withheld:safe_b_prompt(prompt)
  write(self.root/'requests'/(label+'.json'),dict(label=label,schema=schema,prompt=prompt,recorded_at=time.time(),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),answer_withheld=withheld),True)
  auth=refresh_auth('/workspace/private-lab-login-v2/auth.json',self.root,self.deadline)
  def operation(mode,seconds,cpu):
   cpu_id=label+'-'+mode;self.store.reserve_cpu(cpu_id,120)
   before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.process_time()
   v=launch(self.runtime,self.root/'calls'/(label+'-'+mode),mode,schema,auth=auth,prompt=prompt if mode=='exec' else '',timeout=seconds,cpu_seconds=cpu,setup_timeout=60,campaign_timeout=self.deadline-time.time(),cancel_check=lambda:time.time()>=self.deadline)
   after=resource.getrusage(resource.RUSAGE_CHILDREN)
   if v.get('CPU_seconds') is not None and v.get('relay_CPU_seconds') is not None:self.store.reconcile_cpu(cpu_id,v['CPU_seconds']+v['relay_CPU_seconds']+time.process_time()-start+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime)
   if v.get('resources_removed') is not True:raise RuntimeError('Unresolved role cleanup')
   return v
  pre=operation('preflight',35,40)
  if not pre.get('passed'):raise RuntimeError('Preflight failed; no automatic retry: '+str(pre.get('reason')))
  window=c.weekly_window(pre['process']['quota']);p=c.weekly_usage(pre['process']['quota']);allowance=c.advance_allowance(self.store.get('weekly_allowance'),window,58);self.store.set('weekly_allowance',allowance)
  if p>=getattr(self,'dispatch_percent',48) or allowance['spent']>=self.cumulative_stop:raise RuntimeError('Quota dispatch boundary')
  call_id=label;self.store.reserve_call(call_id,'pilot_agent',32000,False)
  result=operation('exec',600,60)
  events=[json.loads(x) for x in result.get('stdout','').splitlines() if x.startswith('{')]
  checked=assess(events,result.get('returncode',1),32000,result.get('timed_out',False),enforce_reservation=False)
  actual=checked.get('usage')
  if actual is None:
   complete=[e for e in events if e.get('type')=='turn.completed'];actual=complete[0].get('usage') if len(complete)==1 else None
  self.store.reconcile_call(call_id,actual)
  if not result.get('passed') or not checked.get('passed') or actual is None:raise RuntimeError('Role failed or actual usage unavailable; no retry: '+label)
  reply=checked['reply'];jsonschema.validate(reply,schema)
  write(self.root/'replies'/(label+'.json'),dict(reply=reply,usage=actual,weekly_percent=p,receipt='calls/'+label+'-exec/RECEIPT.json'),True)
  return reply
 def reference(self):
  raw=read(self.root/'reproduction-corrected/RESULT.json')
  evidence=[dict(condition=x['condition'],seed=x['seed'],passed=x['passed'],report=compact_report(x['report']) if x.get('report') else None) for x in raw['runs']]
  context=dict(reference_setup=dict(cells={'LL':[.02,.02],'LH':[.02,2],'HL':[2,.02],'HH':[2,2]},reported_finding='high/high gives stronger context-specific learning and representational separation; neither factor alone sufficient',metric='published mean absolute loss change across block boundary, NOT frozen signed switch cost'),saved_runs=evidence)
  for n in [1,2]:
   critique=self.call('reference-r%d-critic'%n,REVIEW,'REFERENCE-ASSISTED REPLICATION REVIEW. Check actual evidence against the reported general finding; retain negative seeds, learning failures, differences in schedule and metric meaning. This is interpretation of already executed runs, not a prospective agent-designed replication. Return JSON.\n'+json.dumps(context))
   decision=self.call('reference-r%d-coordinator'%n,REVIEW,'REFERENCE-ASSISTED COORDINATOR. Assess whether this small original-code factorial pilot recovers the general finding. Distinguish partial from full reproduction and absolute from signed costs. Return concise evidence-based interpretation and any unresolved question; no new run is requested.\n'+json.dumps(dict(context,critic=critique)))
   context['prior_interpretation']=decision
  write(self.root/'REFERENCE_ASSESSMENT.json',dict(interpretation=decision,critic=critique,coordinator_loops=2,numerical_reference='reproduction-corrected/RESULT.json'),True)
 def numerical(self,root,definition,plan):
  if time.time()>=self.deadline:raise RuntimeError('Numerical admission deadline reached')
  store=PercentageUsageStore(root/'data',self.limits)
  try:return engine.run_job(root,definition,store,plan,self.deadline)
  finally:store.close()
 def recovery(self):
  root=self.root/'target-only';root.mkdir(exist_ok=False)
  shutil.copytree(self.root/'reproduction-corrected/source',root/'source');readable_tree(root/'source')
  # No LLM receives these source files or writes executable code in this benchmark.
  definition=dict(numerical_image=self.runtime['image'],dependencies='/workspace/lab-restart-assets/python-deps',source_hashes={str(p.relative_to(root/'source')):sha(p) for p in (root/'source').rglob('*.py')},runtime='/workspace/lab-restart-assets/role-runtime-v4-prompt-advisory/RUNTIME.json')
  write(root/'definition.json',definition,True)
  store=PercentageUsageStore(root/'data',self.limits);engine.install(store);store.control('running');store.set('started',self.auth['recorded_at'])
  source=Path(__file__).with_name('worker.py').read_text();program=dict(id='bounded_srn_configuration',hypothesis='Seek context-specific learning on identical prediction targets',alternative='Shared learning or mere cue-dependent expression explains apparent gaps',source=source);engine.register(store,program)
  pool=[];history=[]
  for role,lens in [('initialization','Compare plausible initialization and context-input regimes'),('learning','Consider optimization and timescale explanations; challenge simplistic initialization accounts')]:
   reply=self.call('target-proposal-'+role,PROPOSAL,TARGET+'\nSpecialist lens: '+lens+'\nPropose up to three distinct cheap configurations, each with a competing explanation and prospective metric prediction. Do not infer an observed result. Return JSON.',True)
   for candidate in reply['candidates']:
    candidate['id']=role+'-'+candidate['id'];pool.append(candidate)
  by_id={p['id']:p for p in pool}
  for number in [1,2]:
   board=research_cycle.build(root,store,history)
   context=dict(candidate_pool=pool,evidence_board=research_cycle.context(board),round=number,max_rounds=2,development_seed_ids=[101,102])
   critic=self.call('target-r%d-critic'%number,REVIEW,TARGET+'\nCRITIC: Evaluate competing predictions, controls, observed loss signatures and what remains inconclusive. Recommend a specific candidate ID or comparison using only supplied evidence.\n'+json.dumps(context),True)
   decision=self.call('target-r%d-coordinator'%number,DECISION,TARGET+'\nCOORDINATOR: Select at most two candidate IDs for paired runs. Choose cheap discriminating comparisons, including contrast to a plausible alternative. Use new numerical evidence when available; unchanged completed requests will be reused, not counted as independent replication. Explain predicted outcomes prospectively.\n'+json.dumps(dict(context,critic=critic)),True)
   selected=decision['selected_ids']
   if len(set(selected))!=len(selected) or any(x not in by_id for x in selected):raise ValueError('Coordinator selected an unavailable/duplicate candidate ID')
   plans=[]
   for cid in selected:
    candidate=by_id[cid]
    for seed in [101,102]:
     req=dict(candidate['configuration'],condition=cid,seed=seed,research_design=dict(stage='pilot',question=candidate['hypothesis'],alternatives=[dict(explanation=candidate['hypothesis'],prediction=candidate['prediction']),dict(explanation=candidate['alternative'],prediction='Outcome inconsistent with preferred account or explained by shared improvements')],decision_if_supported='Consider independent seeds and causal controls',decision_if_contradicted='Revise explanation or choose alternative',inconclusive_if=candidate['inconclusive_if']))
     notes=dict(prior_observations=['No development results yet' if number==1 else 'Saved first-round evidence board supplied'],changes=json.dumps(candidate['configuration']),rationale=decision['reason'],predictions=[dict(metric='context-specific loss curves and boundary/geometry measures',effect=candidate['prediction'],basis=candidate['hypothesis'])],interpretation_criteria=candidate['inconclusive_if'])
     plan=dict(action='pilot',program=program['id'],parent=None,cpu_seconds=60,wall_seconds=90,request=req,reason=candidate['hypothesis'],outcomes=decision['predicted_outcomes'],research_log=notes)
     eid=records.propose(root,store,plan,number,len(plans));plans.append((plan,eid))
   def work(pair):
    plan,eid=pair;result=self.numerical(root,definition,plan);result['experiment_id']=eid;records.finish_proposal(root,eid,result);return result
   with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:results=list(executor.map(work,plans))
   entry=dict(round=number,plans=[p for p,e in plans],results=results+[dict(action='analyze',review=dict(assessment=critic['assessment'],uncertainties=critic['limitations'],next_test=critic['next_test']))]);history.append(entry)
   write(root/'open_rounds'/str(number)/'RESULT.json',entry,True);research_cycle.save(root,research_cycle.build(root,store,history),number);store.set('open_history',history)
  final=self.call('target-final-critic',REVIEW,TARGET+'\nFINAL CRITIC: Two coordinator loops are complete. Summarize evidence and nominate one candidate ID for independent held-out assessment, or empty string if none is scientifically defensible. Do not claim held-out success.\n'+json.dumps(dict(candidate_pool=pool,evidence_board=research_cycle.context(research_cycle.build(root,store,history)))),True)
  write(root/'DEVELOPMENT_ASSESSMENT.json',final,True)
  cid=final['recommended_id']
  if cid not in by_id:
   write(root/'HOLDOUT.json',dict(status='not_admitted_no_valid_nomination',interpretation=final),True);store.close();return
  config=by_id[cid]['configuration'];controls={'selected':config,'global_low':dict(config,weight_scale=.02),'context_low':dict(config,context_scale=.02),'both_low':dict(config,weight_scale=.02,context_scale=.02)}
  # This evaluator-only manifest and all following results are never passed to roles.
  write(self.root/'WITHHELD_EVALUATOR.json',dict(canary='WITHHELD_EVALUATOR_CANARY',recorded_at=time.time(),selected_id=cid,seeds=[103,104,105],conditions=controls,criteria='Describe paired changes in absolute boundary gaps, signed effects, active/inactive loss gains and trajectory separation; no post hoc acceptance threshold; no claim that cue geometry proves separate skills'),True)
  holdplans=[]
  for seed in [103,104,105]:
   for label,cfg in controls.items():
    holdplans.append(dict(action='pilot',program=program['id'],parent=None,cpu_seconds=60,wall_seconds=90,request=dict(cfg,condition='heldout-'+label,seed=seed),reason='Untouched held-out benchmark comparison',outcomes='Generalization of selected account and separately varied controls'))
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:holdout=list(executor.map(lambda p:self.numerical(root,definition,p),holdplans))
  write(root/'HOLDOUT.json',dict(selected_id=cid,results=holdout,not_exposed_to_agents=True),True);store.close()
 def run(self):
  try:
   self.reference();self.recovery();write(self.root/'LAB_FINISHED.json',dict(status='completed',at=time.time(),deadline=self.deadline,usage=self.store.totals(),weekly_allowance=self.store.get('weekly_allowance')),True)
  except BaseException as e:
   write(self.root/'LAB_BLOCKED.json',dict(status='blocked',at=time.time(),error=str(e),usage=self.store.totals(),weekly_allowance=self.store.get('weekly_allowance'),no_automatic_retry=True),True);raise
  finally:self.store.close()


def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();Pilot(a.out).run()

if __name__=='__main__':main()
