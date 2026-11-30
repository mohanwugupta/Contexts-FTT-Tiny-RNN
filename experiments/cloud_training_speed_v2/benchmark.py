"""Fixed four-seed throughput comparison; never modifies the active campaign."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import time
from research_search.common import read,write,sha
from research_search.orchestration.queue import enqueue
from experiments.cloud_training_speed_v1 import benchmark as base
from experiments.cloud_training_speed_v1.fast_store import FastStore

SEEDS=(170020,170021,170022,170023)
PREVIOUS=Path('/workspace/work/cloud48-training-speed-benchmark-v4')
KEYS=('prior_checkpoint_digest','target_checkpoint_digest','prediction_digest','step_state_digests')


def execute_case(seeds,workers,worker):
    if workers not in (2,4) or len(seeds)!=4 or len(set(seeds))!=4:
        raise ValueError('Four distinct seeds and two or four workers required')
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(worker,seeds))


def live_workers():
    result=[]
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        try:
            if b'/workspace/experiments/cloud_development_search_v1/numerical_worker.py' not in (folder/'cmdline').read_bytes().split(b'\0'):continue
            fields=(folder/'stat').read_text().split()
            result.append(dict(pid=int(folder.name),CPU_ticks=int(fields[13])+int(fields[14]),nice=int(fields[18]),RSS_pages=int(fields[23])))
        except (OSError,ValueError,IndexError):continue
    return result


def prepare(root,name,fixture):
    folder=root/name;folder.mkdir()
    shutil.copyfile(PREVIOUS/'synthetic-history/campaign.sqlite',folder/'campaign.sqlite')
    write(folder/'FIXTURE.json',fixture)
    store=FastStore(folder,base.LIMITS,install=True)
    for seed in SEEDS:
        enqueue(store,'bench-prior-'+str(seed),'performance-fixture',dict(kind='prior',tasks=fixture['background']))
        enqueue(store,'bench-target-'+str(seed),'performance-fixture',dict(kind='target'))
    assert store.audit_counters()
    store.db.execute('PRAGMA wal_checkpoint(TRUNCATE)');store.close()
    folder.chmod(0o777)
    for path in folder.iterdir():path.chmod(0o666)
    return folder


def run(out):
    root=base.protect(out)
    fixture=read(PREVIOUS/'baseline-serial/FIXTURE.json')
    image=next(x for x in read(PREVIOUS/'baseline-serial/PROCESS-170010.json')['command'] if x.startswith('sha256:'))
    base.docker(['image','inspect',image],timeout=30)
    root.mkdir(mode=0o700);os.nice(10)
    plan=dict(fixture_only=True,seeds=SEEDS,workers_compared=[2,4],updates_per_seed=370,actual_fixture_optimizer_updates=2960,synthetic_history_rows_not_training=1228800,accounting='indexed FULL synchronous',checkpoint='original zip every update with fsync/replace',image=image,threads_per_worker=1,max_benchmark_workers=4,existing_live_workers=live_workers(),parent_cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),no_model_calls=True,no_active_run_mutations=True,order='two workers then four workers; one timing execution per case',live_priority_preserved=True)
    write(root/'PLAN.json',plan);base.stage(root)
    code=root/'source/experiments/cloud_training_speed_v2';code.mkdir();code.chmod(0o755)
    for source in Path(__file__).parent.glob('*.py'):
        target=code/source.name;shutil.copyfile(source,target);target.chmod(0o644)
    write(root/'BENCHMARK_SOURCE_HASHES.json',{str(p.relative_to(root/'source')):sha(p) for p in (root/'source').rglob('*.py')})
    for name in ['fixture-source','fixture-private']:
        (root/name).mkdir();(root/name).chmod(0o755)
    (root/'fixture-source/protected.txt').write_text('UNCHANGED_SOURCE');(root/'fixture-source/protected.txt').chmod(0o644)
    (root/'fixture-private/secret.txt').write_text('BENCHMARK_SENTINEL_NOT_A_CREDENTIAL');(root/'fixture-private/secret.txt').chmod(0o600)
    cases={};reference=None
    for count in [2,4]:
        name=f'indexed-{count}-workers';folder=prepare(root,name,fixture);began=time.perf_counter()
        values=execute_case(SEEDS,count,lambda seed:base.run_worker(root,folder,seed,'indexed','zip',image,Path('/workspace/work/cloud48-python-deps')))
        wall=time.perf_counter()-began
        if reference:
            for left,right in zip(reference,values):
                for key in KEYS:assert left[key]==right[key],(left['seed'],key)
        else:reference=values
        cases[name]=dict(end_to_end_wall_seconds=wall,worker_training_seconds=sum(v['wall_seconds'] for v in values),workers=[{k:v[k] for k in ['seed','wall_seconds','CPU_seconds','max_RSS_kib','times','profile','prior_checkpoint_digest','target_checkpoint_digest','prediction_digest','attempted_updates']} for v in values])
        write(root/'RESULTS_PARTIAL.json',cases)
        print(json.dumps(dict(case=name,wall_seconds=wall,parity_passed=True)),flush=True)
    summary=dict(plan=plan,cases=cases,all_trajectory_optimizer_rng_prediction_digests_equal=True,model_calls=0,actual_fixture_optimizer_updates=2960,live_workers_after=live_workers(),four_vs_two_throughput=cases['indexed-2-workers']['end_to_end_wall_seconds']/cases['indexed-4-workers']['end_to_end_wall_seconds'])
    write(root/'RESULTS.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    run(parser.parse_args().out)
