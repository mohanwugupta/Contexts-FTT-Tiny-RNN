import pytest
from research_search.orchestration.store import Store
from research_search.orchestration.budget import BudgetError
from experiments.cloud_training_speed_v1.fast_store import FastStore
LIMITS=dict(tokens=100000,cpu_seconds=1000,optimizer_steps=10000,wall_seconds=10000,proposals=4,active_branches=1)

def assert_equal(store):assert store.totals()==Store.totals(store)

def test_counter_install_and_external_writers_are_exact(tmp_path):
    slow=Store(tmp_path,LIMITS);slow.control('running')
    slow.db.execute("INSERT INTO update_reservations VALUES('job',3)")
    slow.charge_step('job',1);slow.complete_step('job',1,'hash1');slow.close()
    fast=FastStore(tmp_path,LIMITS,install=True);other=Store(tmp_path,LIMITS)
    try:
        assert_equal(fast);other.charge_step('job',2);assert_equal(fast)
        other.complete_step('job',2,'hash2');assert_equal(fast)
        other.db.execute("UPDATE update_reservations SET ceiling=5 WHERE job='job'");assert_equal(fast)
        other.db.execute("DELETE FROM update_reservations WHERE job='job'");assert_equal(fast)
        other.db.execute("INSERT INTO update_reservations VALUES('job',1)");assert_equal(fast)
        other.db.execute("DELETE FROM steps WHERE job='job' AND k=2");assert_equal(fast)
    finally:other.close();fast.close()

def test_rollbacks_and_uncertain_update_never_replay(tmp_path):
    s=FastStore(tmp_path,LIMITS,install=True);s.control('running')
    try:
        before=s.totals()
        with pytest.raises(RuntimeError):
            with s.transaction():
                s.db.execute("INSERT INTO steps VALUES('x',1,'uncertain',NULL)")
                raise RuntimeError('simulated transaction failure')
        assert s.totals()==before
        s.charge_step('x',1)
        with pytest.raises(BudgetError):s.recover('x',0)
        with pytest.raises(BudgetError):s.charge_step('x',1)
        assert_equal(s)
        s.complete_step('x',1,'saved');assert s.recover('x',1)==1
    finally:s.close()

def test_opt_in_and_corrupt_index_refused(tmp_path):
    with pytest.raises(ValueError):FastStore(tmp_path,LIMITS)
    s=FastStore(tmp_path,LIMITS,install=True);s.db.execute('UPDATE speed_counters SET attempted=123 WHERE singleton=1')
    try:
        with pytest.raises(ValueError):s.audit_counters()
    finally:s.close()


def _writer(folder,job):
    s=FastStore(folder,LIMITS)
    for k in range(1,21):
        s.charge_step(job,k);s.complete_step(job,k,'hash-'+str(k))
    s.close()


def test_two_processes_share_exact_counters(tmp_path):
    import multiprocessing
    s=FastStore(tmp_path,LIMITS,install=True);s.control('running')
    for job in ['a','b']:s.db.execute('INSERT INTO update_reservations VALUES(?,20)',(job,))
    context=multiprocessing.get_context('spawn')
    workers=[context.Process(target=_writer,args=(str(tmp_path),job)) for job in ['a','b']]
    for worker in workers:worker.start()
    for worker in workers:worker.join(20);assert worker.exitcode==0
    assert s.audit_counters()
    assert s.totals()['optimizer_steps']==40
    assert s.totals()['reserved_optimizer_steps']==0
    s.close()


def test_modified_trigger_is_refused_on_reopen(tmp_path):
    s=FastStore(tmp_path,LIMITS,install=True)
    s.db.execute('DROP TRIGGER speed_step_insert')
    s.db.execute('CREATE TRIGGER speed_step_insert AFTER INSERT ON steps BEGIN SELECT 1; END')
    s.close()
    with pytest.raises(ValueError,match='trigger'):FastStore(tmp_path,LIMITS)
