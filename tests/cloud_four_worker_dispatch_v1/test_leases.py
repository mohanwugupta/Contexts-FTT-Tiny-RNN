import json
import pytest
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1.parallel import install,enqueue_once,claim_batch,complete_owned,release,WorkerStore,unresolved
LIMITS=dict(tokens=100000,cpu_seconds=100,optimizer_steps=1000,wall_seconds=1000,proposals=4,active_branches=1)

def ready(path):
    s=Store(path,LIMITS);s.control('running');install(s,4)
    return s

def queued(s,n=6):
    for k in range(n):enqueue_once(s,'job-'+str(k),'candidate',dict(kind='target',fixture_steps=2,seed=k))

def test_bounded_claim_and_cpu_reserve_are_atomic(tmp_path):
    s=ready(tmp_path);queued(s)
    jobs=claim_batch(s,4,CPU_cap=10,deadline=10**20)
    assert len(jobs)==4 and len({j['_lease_token'] for j in jobs})==4
    assert s.totals()['reserved_cpu_seconds']==40
    assert not claim_batch(s,4,CPU_cap=10,deadline=10**20)
    assert len(unresolved(s))==4
    s.close()

def test_dedup_does_not_repeat_reservations_and_rejects_edits(tmp_path):
    s=ready(tmp_path);payload=dict(kind='prior',tasks=[{}],config=dict(model={'width':8},prior={'episodes':1},target={'steps':330}))
    assert enqueue_once(s,'shared','first',payload)
    changed=json.loads(json.dumps(payload));changed['config']['target']['steps']=10
    assert not enqueue_once(s,'shared','second',changed)
    assert s.totals()['reserved_optimizer_steps']==20
    changed['config']['model']['width']=16
    with pytest.raises(ValueError):enqueue_once(s,'shared','second',changed)
    s.close()

def test_fencing_cleanup_and_stale_leases_never_replay(tmp_path):
    s=ready(tmp_path);queued(s,1);job=claim_batch(s,4,CPU_cap=10,deadline=10**20)[0]
    with pytest.raises(ValueError):complete_owned(s,{**job,'_lease_token':'wrong'},'completed')
    w=WorkerStore(tmp_path,LIMITS,job=job['id'],token=job['_lease_token'])
    w.charge_step(job['id'],1)
    with pytest.raises(Exception):w.recover(job['id'],0)
    w.complete_step(job['id'],1,'hash');w.close()
    complete_owned(s,job,'completed')
    with pytest.raises(ValueError):release(s,job,cleanup_verified=False)
    with pytest.raises(ValueError):release(s,job,cleanup_verified=True)
    s.reconcile_cpu(job['_cpu_attempt'],1)
    release(s,job,cleanup_verified=True)
    with pytest.raises(ValueError):WorkerStore(tmp_path,LIMITS,job=job['id'],token=job['_lease_token'])
    assert not unresolved(s)
    assert s.totals()['optimizer_steps']==1
    s.close()

def test_no_claim_after_deadline_stop_or_unowned_running_job(tmp_path):
    s=ready(tmp_path);queued(s)
    assert not claim_batch(s,4,CPU_cap=10,deadline=0)
    s.db.execute("UPDATE jobs SET status='running' WHERE id='job-0'")
    with pytest.raises(RuntimeError):claim_batch(s,4,CPU_cap=10,deadline=10**20)
    s.close()


def _claim_process(path,output):
    s=Store(path,LIMITS)
    try:output.put([j['id'] for j in claim_batch(s,4,CPU_cap=10,deadline=10**20)])
    finally:s.close()


def test_competing_processes_cannot_exceed_four_or_duplicate_jobs(tmp_path):
    import multiprocessing
    s=ready(tmp_path);queued(s,10)
    ctx=multiprocessing.get_context('spawn');output=ctx.Queue()
    processes=[ctx.Process(target=_claim_process,args=(str(tmp_path),output)) for _ in range(3)]
    for process in processes:process.start()
    results=[output.get(timeout=15) for _ in processes]
    for process in processes:process.join(15);assert process.exitcode==0
    jobs=sum(results,[])
    assert len(jobs)==4 and len(set(jobs))==4
    assert s.totals()['reserved_cpu_seconds']==40
    s.close()


def test_claim_failure_rolls_back_job_cpu_and_lease(tmp_path,monkeypatch):
    s=ready(tmp_path);queued(s)
    before=s.totals()
    def fail(*args,**kwargs):raise OSError('injected journal failure')
    monkeypatch.setattr(s,'event',fail)
    with pytest.raises(OSError):claim_batch(s,4,CPU_cap=10,deadline=10**20)
    assert s.totals()==before and not unresolved(s)
    assert not s.db.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone()
    s.close()


def test_stopped_quarantine_retains_all_unknown_usage(tmp_path):
    from experiments.cloud_development_search_v1.parallel import quarantine_stopped,validate,VERSION
    s=ready(tmp_path);queued(s,1);job=claim_batch(s,4,CPU_cap=10,deadline=10**20)[0]
    w=WorkerStore(tmp_path,LIMITS,job=job['id'],token=job['_lease_token']);w.charge_step(job['id'],1);w.close()
    before=s.totals()
    with pytest.raises(RuntimeError):validate(s,dict(numerical_dispatch_version=VERSION,numerical_workers=4))
    quarantine_stopped(s,job,cleanup_verified=True)
    assert s.totals()==before and s.totals()['reserved_cpu_seconds']==10
    assert s.db.execute('SELECT status FROM steps').fetchone()[0]=='uncertain'
    assert s.db.execute('SELECT status FROM jobs').fetchone()[0]=='uncertain'
    with pytest.raises(RuntimeError):claim_batch(s,4,CPU_cap=10,deadline=10**20)
    with pytest.raises(ValueError):WorkerStore(tmp_path,LIMITS,job=job['id'],token=job['_lease_token'])
    s.close()


def test_startup_rejects_unowned_running_job_before_role_calls(tmp_path):
    from experiments.cloud_development_search_v1.parallel import validate,VERSION
    s=ready(tmp_path);queued(s,1)
    s.db.execute("UPDATE jobs SET status='running' WHERE id='job-0'")
    with pytest.raises(RuntimeError):validate(s,dict(numerical_dispatch_version=VERSION,numerical_workers=4))
    s.close()


def test_failed_uncertain_optimizer_attempt_keeps_ownership_held(tmp_path):
    s=ready(tmp_path);queued(s,1);job=claim_batch(s,4,CPU_cap=10,deadline=10**20)[0]
    w=WorkerStore(tmp_path,LIMITS,job=job['id'],token=job['_lease_token']);w.charge_step(job['id'],1);w.close()
    s.reconcile_cpu(job['_cpu_attempt'],1);complete_owned(s,job,'failed')
    with pytest.raises(ValueError):release(s,job,cleanup_verified=True)
    assert unresolved(s) and s.totals()['optimizer_steps']==1
    s.close()
