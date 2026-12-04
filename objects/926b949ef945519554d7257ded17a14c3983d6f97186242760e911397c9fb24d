"""Future-run bounded numerical dispatch with durable, non-expiring ownership."""
import concurrent.futures
import json
import math
import os
import time
import uuid
from research_search.common import encoded,identifier
from research_search.orchestration.budget import BudgetError
from experiments.cloud_training_speed_v1.fast_store import FastStore

VERSION='four-worker-dispatch-v1'


def install(store,workers):
    if type(workers) is not int or workers not in [1,2,4]:raise ValueError('Registered worker count required')
    fast=FastStore(store.directory,store.limits,install=True)
    try:fast.audit_counters()
    finally:fast.close()
    with store.transaction():
        prior=store.get('numerical_dispatch')
        setting=dict(version=VERSION,workers=workers)
        if prior is not None and prior!=setting:raise ValueError('Numerical dispatch settings are immutable')
        store.db.execute('CREATE TABLE IF NOT EXISTS numerical_leases(job TEXT PRIMARY KEY,token TEXT UNIQUE NOT NULL,cpu_id TEXT UNIQUE NOT NULL,cap INTEGER NOT NULL,owner INTEGER NOT NULL,claimed_at REAL NOT NULL,state TEXT NOT NULL)')
        store.set('numerical_dispatch',setting)


def unresolved(store):
    return [dict(r) for r in store.db.execute("SELECT * FROM numerical_leases WHERE state!='closed' ORDER BY claimed_at")]


def validate(store,definition):
    setting=store.get('numerical_dispatch')
    version=definition.get('numerical_dispatch_version')
    if version is None:
        if setting is not None:raise ValueError('Cannot downgrade a leased campaign to legacy dispatch')
        return
    expected=dict(version=VERSION,workers=definition.get('numerical_workers'))
    if version!=VERSION or type(expected['workers']) is not int or expected['workers'] not in [1,2,4] or setting!=expected:
        raise ValueError('Prepared numerical dispatch configuration differs')
    if unresolved(store):raise RuntimeError('Unresolved numerical ownership; inspect receipts and reconcile explicitly, never replay')
    if store.db.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone():
        raise RuntimeError('Unowned running numerical job at startup; explicit reconciliation required')


def payload_identity(payload):
    value=json.loads(json.dumps(payload))
    if value.get('kind')=='prior' and 'config' in value:value['config'].pop('target',None)
    return value


def enqueue_once(store,job,candidate,payload):
    job=identifier(job)
    with store.transaction():
        store.check()
        old=store.db.execute('SELECT payload FROM jobs WHERE id=?',(job,)).fetchone()
        if old:
            if payload_identity(json.loads(old['payload']))!=payload_identity(payload):raise ValueError('Shared job identity changed')
            return False
        kind=payload.get('kind')
        steps=len(payload.get('tasks',[]))*20 if kind in ['prior','competence'] else payload.get('fixture_steps') or 330 if kind=='target' else 0
        total=store.totals()
        if total['optimizer_steps']+total['reserved_optimizer_steps']+steps>store.limits['optimizer_steps']:raise BudgetError('Optimizer reserve exceeded')
        if kind:store.db.execute('INSERT INTO update_reservations VALUES(?,?)',(job,steps))
        store.db.execute("INSERT INTO jobs VALUES(?,?,?,'queued',NULL,NULL)",(job,candidate,encoded(payload).decode()))
        store.event('queued',dict(id=job,reserved_updates=steps))
        return True


def claim_batch(store,workers,*,CPU_cap=18000,deadline):
    if type(workers) is not int or workers not in [1,2,4] or type(CPU_cap) is not int or not 6<=CPU_cap<=18000:
        raise ValueError("Registered worker count and CPU cap required")
    with store.transaction():
        setting=store.get('numerical_dispatch')
        if setting!=dict(version=VERSION,workers=workers):raise ValueError('Prepared worker count differs')
        store.check()
        if time.time()>=deadline or (store.directory/'STOP_REQUESTED').exists():return []
        orphan=store.db.execute("SELECT j.id FROM jobs j LEFT JOIN numerical_leases l ON j.id=l.job AND l.state='active' WHERE j.status='running' AND l.job IS NULL").fetchone()
        if orphan:raise RuntimeError('Unowned running numerical job; never replay')
        if store.db.execute("SELECT 1 FROM numerical_leases WHERE state NOT IN ('active','closed')").fetchone():raise RuntimeError('Quarantined numerical ownership requires reconciliation')
        slots=workers-store.db.execute("SELECT count(*) FROM numerical_leases WHERE state='active'").fetchone()[0]
        if slots<=0:return []
        rows=store.db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY rowid LIMIT ?",(slots,)).fetchall()
        if not rows:return []
        totals=store.totals();remaining=store.limits['cpu_seconds']-totals['cpu_seconds']-totals['reserved_cpu_seconds']
        cap=min(CPU_cap,int(remaining//len(rows)))
        if cap<6:raise BudgetError('Insufficient CPU reservation for a useful numerical batch')
        result=[]
        for row in rows:
            token=uuid.uuid4().hex;cpu='numeric-'+uuid.uuid4().hex
            store.db.execute("INSERT INTO cpu VALUES(?,?,NULL,'reserved')",(cpu,cap))
            store.db.execute("INSERT INTO numerical_leases VALUES(?,?,?,?,?,?,'active')",(row['id'],token,cpu,cap,os.getpid(),time.time()))
            store.db.execute("UPDATE jobs SET status='running',pid=? WHERE id=?",(os.getpid(),row['id']))
            store.event('numerical_claimed',dict(job=row['id'],token=token,cpu_id=cpu,cap=cap))
            result.append(dict(row)|dict(_lease_token=token,_cpu_attempt=cpu,_cpu_cap=cap))
        return result


def owned(store,job):
    row=store.db.execute("SELECT * FROM numerical_leases WHERE job=? AND token=? AND state='active'",(job['id'],job['_lease_token'])).fetchone()
    if row is None:raise ValueError('Numerical ownership token is not active')
    return row


def complete_owned(store,job,status,error=None):
    if status not in ['completed','failed','paused','uncertain']:raise ValueError(status)
    with store.transaction():
        owned(store,job)
        row=store.db.execute('SELECT status FROM jobs WHERE id=?',(job['id'],)).fetchone()
        if row is None or row['status']!='running':raise ValueError('Numerical job is no longer running')
        store.db.execute('UPDATE jobs SET status=?,error=?,pid=NULL WHERE id=?',(status,error,job['id']))
        store.event('job_'+status,job['id'])


def release(store,job,*,cleanup_verified):
    if cleanup_verified is not True:raise ValueError('Verified container cleanup required')
    with store.transaction():
        lease=owned(store,job)
        status=store.db.execute('SELECT status FROM jobs WHERE id=?',(job['id'],)).fetchone()[0]
        cpu=store.db.execute('SELECT status FROM cpu WHERE id=?',(lease['cpu_id'],)).fetchone()[0]
        uncertain=store.db.execute("SELECT 1 FROM steps WHERE job=? AND status!='completed'",(job['id'],)).fetchone()
        if status not in ['completed','failed','paused'] or cpu!='reconciled' or uncertain:raise ValueError('Uncertain work or usage remains held')
        store.db.execute("UPDATE numerical_leases SET state='closed' WHERE token=?",(job['_lease_token'],))
        store.event('numerical_released',dict(job=job['id'],token=job['_lease_token']))


def quarantine_stopped(store,job,*,cleanup_verified):
    """Explicit stopped-container adjudication; never releases usage or requeues."""
    if cleanup_verified is not True:raise ValueError('Verified stopped-container cleanup required')
    with store.transaction():
        owned(store,job)
        store.db.execute("UPDATE jobs SET status='uncertain',pid=NULL,error='Stopped ownership quarantined; no automatic replay' WHERE id=?",(job['id'],))
        store.db.execute("UPDATE numerical_leases SET state='quarantined' WHERE token=?",(job['_lease_token'],))
        store.event('numerical_quarantined',dict(job=job['id'],token=job['_lease_token']))


def validate_receipt(job,receipt):
    cpu=receipt.get('cpu_seconds')
    if receipt.get('job')!=job['id'] or type(cpu) not in [int,float] or not math.isfinite(cpu) or cpu<0:
        raise ValueError('Numerical receipt identity or CPU usage invalid')
    if type(receipt.get('passed')) is not bool or receipt.get('isolation',{}).get('passed') is not True:
        raise ValueError('Numerical receipt isolation missing')


class WorkerStore(FastStore):
    def __init__(self,directory,limits,*,job,token):
        self.worker_job=job;self.worker_token=token
        super().__init__(directory,limits)
        try:self.check_ownership()
        except BaseException:self.close();raise

    def check_ownership(self):
        owned(self,dict(id=self.worker_job,_lease_token=self.worker_token))
        row=self.db.execute('SELECT status FROM jobs WHERE id=?',(self.worker_job,)).fetchone()
        if row is None or row['status']!='running':raise ValueError('Numerical job is not running')

    def check(self):
        super().check();self.check_ownership()

    def charge_step(self,job,k):
        if job!=self.worker_job:raise ValueError('Worker cannot charge another numerical job')
        super().charge_step(job,k)


def evaluate(root,store,candidate,round_number,deadline):
    from . import controller as c
    from .percentage_budget import open_usage_store
    definition=c.read(root/'definition.json');validate(store,definition)
    workers=definition['numerical_workers']
    for directory in [root/'data/jobs',root/'data/worker_receipts',root/'fixture/outputs']:
        directory.mkdir(parents=True,exist_ok=True);directory.chmod(0o777)
    c.shared_permissions(root/'data')
    def work(job):
        local=open_usage_store(root/'data',definition)
        try:c.run_job(root,definition,local,job,deadline)
        finally:local.close()
    while True:
        if (root/'STOP_REQUESTED').exists() or time.time()>=deadline:raise BudgetError('Numerical admission closed at stop/deadline')
        for name,config in [('matched-control',c.DEFAULT),(candidate['id'],candidate['config'])]:c.add_jobs(root,store,config,name)
        jobs=claim_batch(store,workers,deadline=deadline)
        if not jobs:break
        c.state(root,phase='training',active_jobs=[j['id'] for j in jobs],round=round_number)
        errors=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(work,job) for job in jobs]
            for future in futures:
                try:future.result()
                except BaseException as error:errors.append(error)
        completed=[j['id'] for j in jobs if store.db.execute('SELECT status FROM jobs WHERE id=?',(j['id'],)).fetchone()[0]=='completed']
        if completed:
            from .storage import compact_completed
            if compact_completed(root,completed,include_target_states=True).get('stop_new_work'):errors.append(RuntimeError('Storage limit reached after numerical batch'))
        c.state(root,active_jobs=[])
        if errors:
            failed=[j for j in jobs if store.db.execute('SELECT status FROM jobs WHERE id=?',(j['id'],)).fetchone()[0]=='failed']
            safe=(len(failed)==len(errors) and not unresolved(store) and all(
                c.can_quarantine_numeric_failure(store,j['id'],c.read(root/'data/worker_receipts'/j['id']/'RESULT.json')) for j in failed))
            if safe:raise c.RecoverableNumericalError('Known failed numerical batch quarantined after draining all workers; no replay')
            serious=[e for e in errors if not isinstance(e,c.RecoverableNumericalError)]
            raise (serious or errors)[0]
        if unresolved(store):raise RuntimeError('Numerical ownership unresolved after batch')
    return c.summarize(root,candidate)
