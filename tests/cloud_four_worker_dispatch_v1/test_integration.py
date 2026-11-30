import time
import pytest
from research_search.common import write,read
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_development_search_v1 import parallel as p


def test_prepare_defaults_four_and_stages_indexed_worker(tmp_path,monkeypatch):
    runtime=tmp_path/'runtime.json';write(runtime,{})
    dependencies=tmp_path/'deps';(dependencies/'torch').mkdir(parents=True)
    monkeypatch.setattr(c,'import_archive',lambda *args:None)
    out=tmp_path/'future'
    c.prepare(out,runtime,'sha256:'+'a'*64,dependencies,workflow='legacy')
    definition=read(out/'definition.json')
    assert definition['numerical_workers']==4 and definition['numerical_dispatch_version']==p.VERSION
    manifest=read(out/'source/STAGED_FILES.json')
    assert 'experiments/cloud_training_speed_v1/fast_store.py' in manifest
    assert 'experiments/cloud_development_search_v1/parallel.py' in manifest
    s=Store(out/'data',c.LIMITS)
    p.validate(s,definition)
    assert s.get('numerical_dispatch')['workers']==4
    s.close()


def test_receipt_identity_cpu_and_isolation_are_validated_before_completion():
    job=dict(id='x',_lease_token='owned')
    with pytest.raises(ValueError):p.validate_receipt(job,dict(job='different',cpu_seconds=1,passed=True,isolation={'passed':True}))
    with pytest.raises(ValueError):p.validate_receipt(job,dict(job='x',cpu_seconds=float('nan'),passed=True,isolation={'passed':True}))
    with pytest.raises(ValueError):p.validate_receipt(job,dict(job='x',cpu_seconds=1,passed=True,isolation={'passed':False}))
    p.validate_receipt(job,dict(job='x',cpu_seconds=1,passed=False,isolation={'passed':True}))


def test_worker_scratch_is_unique_and_legacy_command_stays_compatible(tmp_path):
    args=c.numerical_command(tmp_path,'sha256:'+'a'*64,'name',60,'job','/deps',lease_token='unique')
    assert args[-1]=='unique' and any('fixture/outputs/unique,dst=/output' in x for x in args)
    old=c.numerical_command(tmp_path,'sha256:'+'a'*64,'name',60,'job','/deps')
    assert old[-1]=='60' and any('fixture/output,dst=/output' in x for x in old)


def test_batch_failure_drains_other_workers_and_preserves_unknown_hold(tmp_path,monkeypatch):
    import threading
    from experiments.cloud_development_search_v1 import storage
    definition=dict(version='cloud-development-search-v1',new_run=True,output_root=str(tmp_path),limits=c.LIMITS,numerical_dispatch_version=p.VERSION,numerical_workers=4)
    write(tmp_path/'definition.json',definition)
    s=Store(tmp_path/'data',c.LIMITS);p.install(s,4);s.control('running')
    def schedule(root,store,config,candidate):
        for k in range(4):p.enqueue_once(store,'job-'+str(k),candidate,dict(kind='target',fixture_steps=1,config=c.DEFAULT))
    barrier=threading.Barrier(4);ended=[];lock=threading.Lock()
    def work(root,definition,store,job,deadline):
        barrier.wait(timeout=5)
        try:
            if job['id']=='job-0':
                p.complete_owned(store,job,'uncertain');raise RuntimeError('lost transport')
            store.reconcile_cpu(job['_cpu_attempt'],1)
            p.complete_owned(store,job,'completed');p.release(store,job,cleanup_verified=True)
        finally:
            with lock:ended.append(job['id'])
    monkeypatch.setattr(c,'add_jobs',schedule);monkeypatch.setattr(c,'run_job',work)
    monkeypatch.setattr(storage,'compact_completed',lambda *args,**kwargs:dict(stop_new_work=False))
    try:
        with pytest.raises(RuntimeError,match='lost transport'):
            p.evaluate(tmp_path,s,dict(id='candidate',config=c.DEFAULT),1,time.time()+100)
        assert len(ended)==4 and len(p.unresolved(s))==1
        assert s.totals()['reserved_cpu_seconds']>0
        assert s.db.execute("SELECT count(*) FROM jobs WHERE status='completed'").fetchone()[0]==3
    finally:s.close()


def test_legacy_definition_does_not_install_or_claim_parallel_jobs(tmp_path):
    s=Store(tmp_path,c.LIMITS)
    p.validate(s,{})
    assert s.get('numerical_dispatch') is None
    s.close()
