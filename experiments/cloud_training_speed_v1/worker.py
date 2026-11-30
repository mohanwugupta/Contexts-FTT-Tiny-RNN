"""No-network, non-scientific native-math benchmark worker."""
import os,sys,time,json,resource,random,contextlib,io
from pathlib import Path

def main():
    root=Path('/trial');seed=int(sys.argv[1]);mode=sys.argv[2];serializer=sys.argv[3]
    os.environ.clear();os.environ.update(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/tmp',TMPDIR='/tmp',LANG='C.UTF-8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/mpl',RESEARCH_CPU_SECONDS='420',RESEARCH_WALL_SECONDS='600')
    os.nice(10);sys.path[:0]=['/workspace','/workspace/src','/deps']
    from experiments.worker_isolation_preflight_v1.container_probe import probe
    from experiments.worker_isolation_preflight_v1.preflight import verify_checks
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):probe()
    proof=json.loads(stream.getvalue());verify_checks(proof['checks'])
    import numpy as np,torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    from research_search.orchestration.store import Store
    from research_search.runners import train
    from research_search.runners.candidate import build_model,DEFAULT
    from experiments.joint_phenotype_hypothesis_screen.common import digest
    from experiments.cloud_native_trial_v1.worker import guarded_runtime
    from experiments.cloud_training_speed_v1.fast_store import FastStore
    from experiments.cloud_training_speed_v1.checkpoints import atomic_legacy
    fixture=json.loads((root/'FIXTURE.json').read_text());limits=fixture['limits']
    store=(Store if mode=='baseline' else FastStore)(root,limits)
    original_atomic=train.atomic
    if serializer=='legacy':train.atomic=atomic_legacy
    profile={};step_digests=[];phase='startup'
    def timed(name,fn):
        def wrapped(*args,**kwargs):
            start=time.perf_counter()
            try:return fn(*args,**kwargs)
            finally:
                item=profile.setdefault(name,{'calls':0,'wall_seconds':0.});item['calls']+=1;item['wall_seconds']+=time.perf_counter()-start
        return wrapped
    for method in ['totals','charge_step','complete_step']:setattr(store,method,timed(method,getattr(store,method)))
    train.atomic=timed('checkpoint_save',train.atomic);train.sha=timed('checkpoint_hash',train.sha)
    Base=guarded_runtime(train.NativeRuntime)
    class Runtime(Base):
        def state(self,*args,**kwargs):
            start=time.perf_counter();cp=super().state(*args,**kwargs)
            item=profile.setdefault('state_copy',{'calls':0,'wall_seconds':0.});item['calls']+=1;item['wall_seconds']+=time.perf_counter()-start
            step_digests.append({'phase':phase,'update':cp['attempts'],'digest':digest((cp['model'],cp['policy'],cp['optimizer'],cp['rng']))})
            return cp
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=build_model(DEFAULT,seed);started=time.perf_counter();cpu=time.process_time();times={}
    phase='prior';runtime=Runtime(store,'bench-prior-'+str(seed),root/'jobs'/('bench-prior-'+str(seed)),DEFAULT,seed,'non-scientific-speed-fixture-v1')
    begin=time.perf_counter();model=runtime.pretrain(model,DEFAULT,fixture['background']);times['prior_seconds']=time.perf_counter()-begin
    prior_cp=torch.load(runtime.path,weights_only=False);prior_digest=digest(prior_cp)
    phase='target';runtime=Runtime(store,'bench-target-'+str(seed),root/'jobs'/('bench-target-'+str(seed)),DEFAULT,seed,'non-scientific-speed-fixture-v1')
    begin=time.perf_counter();runtime.target(model,DEFAULT,fixture['task']);times['target_seconds']=time.perf_counter()-begin
    target_cp=torch.load(runtime.path,weights_only=False);a=np.load(runtime.folder/'predictions.npz');prediction_digest=digest({k:a[k] for k in a.files})
    # Exact restart validation, with no attempted update replay.
    restored=Runtime(store,runtime.job,runtime.folder,DEFAULT,seed,'non-scientific-speed-fixture-v1')
    restored.restore(restored.saved,True)
    audit=True
    if mode!='baseline':audit=store.audit_counters()
    result=dict(passed=True,fixture_only=True,seed=seed,mode=mode,serializer=serializer,wall_seconds=time.perf_counter()-started,CPU_seconds=time.process_time()-cpu,max_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,times=times,profile=profile,prior_checkpoint_digest=prior_digest,target_checkpoint_digest=digest(target_cp),prediction_digest=prediction_digest,step_state_digests=step_digests,attempted_updates=len(fixture['background'])*20+330,restart_verified=True,accounting_audit_passed=audit,isolation=proof,scientific_claim='No research result; truncated prior fixture with distinct benchmark seeds')
    store.close();train.atomic=original_atomic
    p=root/('RESULT-'+str(seed)+'.json');p.write_text(json.dumps(result,indent=2)+'\n');p.chmod(0o666)
    print(json.dumps({k:result[k] for k in ['passed','seed','mode','serializer','wall_seconds','CPU_seconds','max_RSS_kib']}))
if __name__=='__main__':main()
