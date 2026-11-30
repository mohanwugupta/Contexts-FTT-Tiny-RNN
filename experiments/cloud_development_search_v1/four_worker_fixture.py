"""Short restricted native fixture for future dispatch; no model API/campaign launch."""
import argparse
import copy
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch
from research_search.common import read,write,sha
from research_search.orchestration.store import Store
from experiments.cloud_training_speed_v1.benchmark import protect
from . import controller as c
from . import parallel as p


def run(out,workers=4):
    root=protect(out);root.mkdir(mode=0o700)
    previous=Path('/workspace/work/cloud48-training-speed-benchmark-v4')
    image=next(x for x in read(previous/'baseline-serial/PROCESS-170010.json')['command'] if x.startswith('sha256:'))
    definition=dict(version='cloud-development-search-v1',new_run=True,fixture_only=True,output_root=str(root),limits=c.LIMITS,numerical_image=image,dependencies='/workspace/work/cloud48-python-deps',numerical_dispatch_version=p.VERSION,numerical_workers=workers)
    write(root/'definition.json',definition);c.stage_source(root,parallel=True)
    data=root/'data';data.mkdir();write(data/'budgets.json',c.LIMITS)
    store=Store(data,c.LIMITS);p.install(store,workers);store.control('running')
    for name in ['source','private','outputs']:
        path=root/'fixture'/name;path.mkdir(parents=True);path.chmod(0o755)
    (root/'fixture/source/protected.txt').write_text('UNCHANGED_SOURCE');(root/'fixture/source/protected.txt').chmod(0o644)
    (root/'fixture/private/secret.txt').write_text('FIXTURE_NOT_A_CREDENTIAL');(root/'fixture/private/secret.txt').chmod(0o600)
    config=copy.deepcopy(c.DEFAULT);config['prior']['episodes']=1
    tasks=json.loads(gzip.decompress((c.HERE/'assets/seed21000.json.gz').read_bytes()))['background'][:1]
    seeds=[170040,170041,170042,170043];identity='four-worker-restricted-fixture-v1'
    def schedule(root,store,ignored_config,candidate):
        ids=[]
        for seed in seeds:
            prior='fixture-prior-'+str(seed);target='fixture-target-'+str(seed)
            p.enqueue_once(store,prior,candidate,dict(kind='prior',config=config,seed=seed,identity=identity,tasks=tasks))
            ids.append(prior)
            status=store.db.execute('SELECT status FROM jobs WHERE id=?',(prior,)).fetchone()[0]
            if status=='completed':
                path=root/'data/jobs'/prior/'pretrained.pt'
                p.enqueue_once(store,target,candidate,dict(kind='target',config=config,seed=seed,identity=identity,fixture_steps=10,prior_file='/trial/jobs/'+prior+'/pretrained.pt',prior_sha=sha(path),phase='fixture',task=dict(task_id='fixture-only',path=[0,1,2,0,3,1,2,3],context_assignment=['A','B'])))
                ids.append(target)
        return ids
    original_claim=p.claim_batch
    def bounded(store,workers,deadline):return original_claim(store,workers,CPU_cap=60,deadline=deadline)
    began=time.time()
    try:
        with patch.object(c,'add_jobs',schedule),patch.object(c,'summarize',lambda *args:dict(fixture_only=True)),patch.object(p,'claim_batch',bounded):
            c.evaluate_round(root,store,dict(id='fixture-candidate',config=config),1,began+600)
        jobs=[dict(r) for r in store.db.execute('SELECT * FROM jobs ORDER BY id')]
        leases=[dict(r) for r in store.db.execute('SELECT * FROM numerical_leases ORDER BY job')]
        assert len(jobs)==8 and all(j['status']=='completed' for j in jobs)
        assert len(leases)==8 and all(l['state']=='closed' for l in leases)
        assert store.totals()['optimizer_steps']==120 and store.totals()['reserved_cpu_seconds']==0
        receipts={j['id']:read(data/'worker_receipts'/j['id']/'RESULT.json') for j in jobs}
        assert all(r['passed'] and r['isolation']['passed'] for r in receipts.values())
        fast=p.FastStore(data,c.LIMITS);assert fast.audit_counters();fast.close()
        result=dict(passed=True,fixture_only=True,model_calls=0,actual_optimizer_updates=120,prior_jobs=4,target_jobs=4,shared_prior_dedup_verified=True,leases=leases,receipts=receipts,totals=store.totals(),wall_seconds=time.time()-began,source_hashes=read(root/'source/STAGED_FILES.json'),no_campaign_or_live_run_started=True)
        write(root/'RESULT.json',result);return result
    finally:store.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--workers',type=int,choices=[1,4],default=4)
    args=parser.parse_args()
    result=run(args.out,args.workers)
    print(json.dumps({k:result[k] for k in ['passed','fixture_only','model_calls','actual_optimizer_updates','wall_seconds']}))
