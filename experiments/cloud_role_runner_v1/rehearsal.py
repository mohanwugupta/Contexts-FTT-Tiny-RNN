"""Fresh, manually gated five-role rehearsal; archived evidence replay only."""
import csv,json,resource,time
from pathlib import Path
from .contract import ROOT,auth_bytes,remaining,save,sha
from .agent import guard_campaign
from .native import binding,native_input
from research_search.orchestration.store import Store
LIMITS=dict(tokens=100000,cpu_seconds=900,optimizer_steps=0,wall_seconds=21600,proposals=2,active_branches=1)
PHASES=['specialist_initialization','specialist_learning','coordinator_select','critic','coordinator_review']
POLICY=dict(zip(PHASES,[('initialization','proposal',19000),('learning','proposal',19000),('coordinator','review',21000),('critic','critic',21000),('coordinator','coordinator',20000)]))
INPUTS={'seed_task_results.csv':'c971caf4546c24aed4678e93d27fe584675f436b28f3a5ca42d54bca9a2510bc','background_competence.json':'e00d1543d216fa6a9c18afda6a8256d99d77f1254de7b34b80c3a2fda02c1ab2','RESULT.json':'cad0086eb1870c7918a375b8a6fa49851ecf3d830a3a5cccb99aa914ad00e566'}

class RehearsalStore(Store):
 def reserve_call(self,id,activity,maximum,speculative=True):
  # This finite rehearsal uses the previously registered pilot-agent pool,
  # not the72h campaign's percentage allocations. Global limits still apply.
  return super().reserve_call(id,'pilot_agent',maximum,speculative)

def code():
 files=list(Path(__file__).parent.glob('*.py'))+[ROOT/'research_search/orchestration'/n for n in ['agent_backend.py','isolation.py','store.py','budget.py','queue.py']]+[ROOT/'research_search/agents'/f'{r}.md' for r in ['initialization','learning','coordinator','critic']]
 return {str(p.relative_to(ROOT)):sha(p) for p in files}

def prepare(out,runtime,evidence):
 out=Path(out).absolute();guard_campaign(out)
 if out.exists() or out.is_symlink() or any(p.is_symlink() for p in out.parents):raise ValueError('Fresh canonical rehearsal path required')
 evidence=Path(evidence).resolve()
 for name,h in INPUTS.items():
  if sha(evidence/name)!=h:raise ValueError('Published evidence changed: '+name)
 if runtime.get('synthetic'):raise ValueError('Prepare a live-pinned runtime; fixture mode itself makes no calls')
 if json.loads((Path(runtime['directory'])/'RUNTIME.json').read_text())!=runtime:raise ValueError('Runtime changed')
 out.mkdir(parents=True,mode=0o700)
 definition=dict(version='linux-native-rehearsal-v1',limits=LIMITS,phases=PHASES,reservations={p:POLICY[p][2] for p in PHASES},code=code(),inputs=INPUTS,evidence=str(evidence),runtime_sha256=sha(Path(runtime['directory'])/'RUNTIME.json'),clock_policy='start_at_first_individually_approved_dispatch',scientific_scope='operational_replay_of_known_archived_results; proposed_future_tests_not_executed',training_authorized=False,full_campaign_authorized=False,confirmation_authorized=False,old_planning_holds=117000,old_provider_usage=None)
 save(out/'definition.json',definition);save(out/'budgets.json',LIMITS)
 s=RehearsalStore(out,LIMITS);s.set('phase',PHASES[0]);s.set('manual_checkpoints',True);s.close()
 return dict(prepared=True,started=None,deadline=None,new_agent_calls=0,limits=LIMITS,next='request',out=str(out))

def open_store(out):
 out=Path(out).resolve();guard_campaign(out)
 if not (out/'campaign.sqlite').is_file():raise ValueError('Prepare rehearsal explicitly first')
 d=json.loads((out/'definition.json').read_text())
 limits=json.loads((out/'budgets.json').read_text())
 if d.get('version')!='linux-native-rehearsal-v1' or d.get('code')!=code() or limits!=LIMITS:raise ValueError('Foreign or changed rehearsal definition; ledger not opened')
 for name,h in d['inputs'].items():
  if sha(Path(d['evidence'])/name)!=h:raise ValueError('Evidence changed')
 if d.get('recovery'):
  from .recovery import manifest
  source=d['recovery']
  if manifest(Path(source['predecessor']))!=source['predecessor_hashes']:raise ValueError('Predecessor changed; recovery ledger not opened')
 return RehearsalStore(out,limits)


def obj(fields):return dict(type='object',properties=fields,required=list(fields),additionalProperties=False)
def schema(phase):
 text={'type':'string'}
 if phase.startswith('specialist_'):return obj(dict(id={'type':'string','enum':[phase.removeprefix('specialist_')+'-proposal']},hypothesis=text,prediction=text,alternative=text))
 if phase=='coordinator_select':return obj(dict(selected={'type':'string','enum':['initialization-proposal','learning-proposal']},reason=text))
 if phase=='critic':return obj(dict(failed_prediction=text,alternatives={'type':'array','items':text,'minItems':2},recommendation=text))
 return obj(dict(decision={'type':'string','enum':['inconclusive','investigate_later','reject']},reason=text,stop_now={'type':'boolean','enum':[True]}))

def evaluate(store):
 d=json.loads((store.directory/'definition.json').read_text());base=Path(d['evidence'])
 rows=list(csv.DictReader((base/'seed_task_results.csv').open()));comp=json.loads((base/'background_competence.json').read_text())
 if len(rows)!=16 or len({(r['arm'],r['seed'],r['task_id']) for r in rows})!=16:raise ValueError('Missing/duplicate evidence cell')
 truth=lambda x:str(x).lower()=='true'
 groups={}
 for arm in ['control','candidate']:
  rr=[r for r in rows if r['arm']==arm];assert len(rr)==8
  for r in rr:
   good={c:float(r[c+'_ce'])<=.5 and float(r[c+'_correct'])>=6 for c in ['A','B','C','Mixed','NoContext']}
   assert truth(r['familiar'])==(good['A'] and good['B'])
   assert truth(r['joint_four_outcome'])==(truth(r['original_early_phenotype']) and all(good.values()))
  groups[arm]={k:sum(truth(r[k]) for r in rr) for k in ['familiar','original_early_phenotype','C_useful','Mixed_useful','NoContext_useful','joint_four_outcome']}
  cc=[r for r in comp if r['arm']==arm];assert len(cc)==6
  for r in cc:assert r['all_practiced_contexts_useful']==all(v['ce']<=.5 and v['correct_count']>=6 for v in r['rows'])
  groups[arm]['competence_passed']=sum(r['all_practiced_contexts_useful'] for r in cc)
 return dict(scope='known archived phenotype replay; neither proposed future test executed',status='background_inconclusive',groups=groups,n_independent_seeds=2,new_model_forwards=0,new_optimizer_steps=0,confirmation_evaluations=0)

def request(store,runtime):
 phase=store.get('phase')
 if phase not in PHASES:raise ValueError('No pending live role; run compute or stop')
 if store.get('started') is not None:remaining(store.get('started'),LIMITS['wall_seconds'])
 role,kind,reservation=POLICY[phase];d=json.loads((store.directory/'definition.json').read_text())
 if sha(Path(runtime['directory'])/'RUNTIME.json')!=d['runtime_sha256']:raise ValueError('Runtime identity changed')
 ctx=dict(scope=d['scientific_scope'],known_evidence=evaluate(store),constraints='No tools, training, new scientific experiment, confirmation, threshold changes or mechanistic claims from this replay. At most250 words. Two seeds; preserve negative and inconclusive outcomes.')
 visible=[] if phase.startswith('specialist_') else PHASES[:2] if phase=='coordinator_select' else PHASES[:3] if phase=='critic' else PHASES[:4]
 for p in visible:
  path=store.directory/'replies'/(p+'.json')
  if path.exists():ctx[p]=json.loads(path.read_text())
 if phase.startswith('specialist_'):instruction='Propose one future saved-only diagnostic of the failed prior/transfer result, with a falsifiable prediction and alternative. Initialization specialist considers state handoff/expression; learning specialist considers adaptation. The proposal will NOT be executed here; the queued worker only replays known phenotype gates.'
 elif phase=='coordinator_select':instruction='Compare both proposals, retain both and select one for design discussion only. Do not claim its proposed causal test has run.'
 elif phase=='critic':instruction='Critique the selected proposal against the independent archived replay. Explain that no new prediction was tested; give two alternatives and one smallest future diagnostic.'
 else:instruction='Review the evidence and critic. Record uncertainty and stop now. Do not authorize training or a larger campaign.'
 prompt='Return only JSON matching '+json.dumps(schema(phase),separators=(',',':'))+'. '+instruction
 value=dict(version='native-rehearsal-request-v1',phase=phase,role=role,kind=kind,reservation=reservation,prompt=prompt,context=ctx,schema=schema(phase),runtime_sha256=d['runtime_sha256'],definition_sha256=sha(store.directory/'definition.json'),started=store.get('started'),clock_policy=d['clock_policy'],limits=LIMITS)
 path=store.directory/'requests'/(phase+'.json')
 if path.exists():
  if json.loads(path.read_text())!=value:raise ValueError('Existing request changed; adjudicate rather than retry')
 else:save(path,value)
 return dict(phase=phase,role=role,approval_sha=sha(path),request=str(path),reservation=reservation,started=store.get('started'),deadline=None if store.get('started') is None else store.get('started')+LIMITS['wall_seconds'],clock_policy=d['clock_policy'],new_agent_calls=0)

def call(store,runtime,approval,auth_file=None):
 from research_search.orchestration.queue import worker_lock,enqueue
 from research_search.orchestration import agent_backend as backend
 with worker_lock(store.directory/'rehearsal_dispatch'):
  packet=request(store,runtime);path=Path(packet['request'])
  if approval!=packet['approval_sha']:raise PermissionError('Approve the exact displayed rehearsal packet before any call or clock start')
  phase=store.get('phase');req=json.loads(path.read_text());attempt=store.directory/'attempts'/phase
  if attempt.exists():raise RuntimeError('Role already attempted; no automatic retry')
  if store.get('started') is not None:remaining(store.get('started'),LIMITS['wall_seconds'])
  source=Path(auth_file or Path.home()/'.codex/auth.json').resolve();auth=auth_bytes(source.read_bytes());auth_hash=sha(source)
  recovery=bool(json.loads((store.directory/'definition.json').read_text()).get('recovery'))
  store.control('running');cpu_id=('owner-recovery-' if recovery else 'owner-')+phase;store.reserve_cpu(cpu_id,120)
  start=time.process_time();before=resource.getrusage(resource.RUSAGE_CHILDREN);bound=None;result=None
  try:
   with binding(runtime,auth,attempt,store,native_input(req['role'],req['prompt'],req['context']),req['schema'],req['reservation']) as bound:
    response=backend.invoke(store,req['role'],req['prompt'],req['kind'],req['context'])
   reply=json.loads(response['text']);save(store.directory/'replies'/(phase+'.json'),reply)
   result=dict(passed=True,phase=phase,call_id=response['call_id'],usage=response['usage'],reply=reply,live_usage_verified=True,parent_agent_isolation_certified=False)
   if phase=='coordinator_select':
    store.control('ready');store.register(dict(id='cached-review',parent_candidate=None,config=dict(operator='archived_phenotype_replay'),selected=reply['selected']),'fixed-replay-v1');store.set('active',dict(id='cached-review'));enqueue(store,'cached-review','cached-review',dict(kind='cached_review'));store.set('phase','compute_ready');store.control('manual_checkpoint')
   elif phase=='coordinator_review':store.db.execute("UPDATE nodes SET status='closed' WHERE status='active'");store.set('phase','complete');store.control('stopped')
   else:store.set('phase',PHASES[PHASES.index(phase)+1])
  except BaseException as e:
   result=dict(passed=False,status='failed_or_unknown',reason=str(e)[:400],parent_agent_isolation_certified=False)
   store.set('phase','failed');store.control('stopped')
  finally:
   after=resource.getrusage(resource.RUSAGE_CHILDREN);owner_cpu=time.process_time()-start+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
   known=True
   if bound:
    for r in bound['receipts']:
     if r.get('CPU_seconds') is None or r.get('relay_CPU_seconds') is None:known=False
     else:owner_cpu+=r['CPU_seconds']+r['relay_CPU_seconds']
    owner_cpu-=bound['native_accounted_cpu']
   if known:store.reconcile_cpu(cpu_id,max(0,owner_cpu))
   else:result.update(passed=False,owner_CPU_reservation_held=True)
   if sha(source)!=auth_hash:result.update(passed=False,reason='Host authentication changed');store.control('stopped')
   inflight=store.get('agent_inflight') or {}
   record=store.db.execute('SELECT * FROM calls WHERE id=?',(inflight.get('id'),)).fetchone() if inflight.get('phase')==phase else None
   usage=json.loads(record['raw']) if record and record['raw'] else None
   result['role_isolation_verified']=bool(bound and bound['receipts'] and all(x.get('isolation',{}).get('passed') is True for x in bound['receipts']))
   result.update(call_id=record['id'] if record else None,provider_usage=usage,provider_usage_verified=bool(record and record['status']=='reconciled'),model_dispatch_attempted=record is not None,reported_tokens=record['total'] if record else None)
   result.update(started=store.get('started'),deadline=store.get('started')+LIMITS['wall_seconds'],ledger=store.state(),phase=store.get('phase'),requires_manual_checkpoint=True)
   save(store.directory/'receipts'/(phase+'.json'),result)
  return result

def compute(store):
 from research_search.orchestration.queue import claim,finish,worker_lock
 if store.get('phase')!='compute_ready':raise ValueError('Coordinator selection required')
 with worker_lock(store.directory/'rehearsal_dispatch'):
  store.control('running');job=claim(store)
  if not job:raise ValueError('No queued replay')
  store.reserve_cpu('cached-review',20);start=time.process_time()
  try:
   result=evaluate(store);save(store.directory/'evaluation_result.json',result);store.result('cached-review',result);finish(store,job['id'],'completed');store.set('phase','critic');store.control('manual_checkpoint')
  except BaseException as e:finish(store,job['id'],'failed',repr(e));store.set('phase','failed');store.control('stopped');raise
  finally:store.reconcile_cpu('cached-review',time.process_time()-start)
 return result

def status(store):
 start=store.get('started')
 return store.state()|dict(phase=store.get('phase'),deadline=None if start is None else start+LIMITS['wall_seconds'],full_campaign_started=False,new_optimizer_steps=store.totals()['optimizer_steps'])
