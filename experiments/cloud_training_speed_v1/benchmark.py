"""Bounded isolated training benchmark. Never opens the active campaign ledger."""
import argparse,concurrent.futures,gzip,hashlib,json,os,shutil,sqlite3,subprocess,time,uuid
from pathlib import Path
from research_search.orchestration.store import Store
from research_search.orchestration.queue import enqueue
from research_search.common import write,read,sha
from experiments.cloud_development_search_v1.controller import stage_source
from .fast_store import FastStore

SEEDS=(170010,170011)
LIMITS=dict(tokens=3000000,cpu_seconds=3600,optimizer_steps=3000000,wall_seconds=7200,proposals=48,active_branches=1)
HERE=Path(__file__).resolve().parent

def docker(args,**kwargs):
    return subprocess.run(['docker','--host=unix:///var/run/docker.sock',*args],text=True,capture_output=True,check=True,**kwargs)

def protect(out):
    out=Path(out).absolute()
    pointer=Path('/workspace/work/CURRENT_CLOUD48_RUN.json')
    active=Path(read(pointer)['run']).resolve() if pointer.exists() else None
    if out.exists() or out.is_symlink() or any(p.is_symlink() for p in out.parents):raise ValueError('Fresh canonical benchmark output required')
    if active and (out.resolve()==active or out.resolve().is_relative_to(active) or active.is_relative_to(out.resolve())):raise ValueError('Active campaign path prohibited')
    return out

def seed_history(folder,rows):
    s=Store(folder,LIMITS);s.control('running')
    with s.transaction():
        s.db.execute('WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<?) INSERT INTO steps SELECT printf(\'history-%02d\',(x-1)/38400),(x-1)%38400+1,\'completed\',\'synthetic-history-not-optimizer-updates\' FROM seq',(rows,))
        s.db.execute('INSERT INTO update_reservations SELECT job,count(*) FROM steps GROUP BY job')
        for n in range(336):s.db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?)',(f'synthetic-call-{n}','fixture',32000,'reconciled',0,0,'{}'))
        for n in range(1000):s.db.execute('INSERT INTO cpu VALUES(?,?,?,?)',(f'synthetic-cpu-{n}',1,0,'reconciled'))
    s.db.execute('PRAGMA wal_checkpoint(TRUNCATE)');s.close()

def prepare_case(root,name,base,fixture,indexed):
    folder=root/name;folder.mkdir();shutil.copyfile(base/'campaign.sqlite',folder/'campaign.sqlite');write(folder/'FIXTURE.json',fixture)
    s=FastStore(folder,LIMITS,install=True) if indexed else Store(folder,LIMITS)
    for seed in SEEDS:
        enqueue(s,'bench-prior-'+str(seed),'performance-fixture',dict(kind='prior',tasks=fixture['background']))
        enqueue(s,'bench-target-'+str(seed),'performance-fixture',dict(kind='target'))
    s.db.execute('PRAGMA wal_checkpoint(TRUNCATE)');s.close()
    folder.chmod(0o777)
    for p in folder.rglob('*'):
        if not p.is_symlink():p.chmod(0o777 if p.is_dir() else 0o666)
    return folder

def stage(root):
    stage_source(root)
    source=root/'source'
    for p in HERE.glob('*.py'):
        target=source/'experiments/cloud_training_speed_v1'/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);target.chmod(0o644)
    for p in (source/'experiments/cloud_training_speed_v1').parents:
        if p==source:break
        p.chmod(0o755)
    for p in source.rglob('*'):
        if p.is_dir():p.chmod(0o755)
    write(root/'BENCHMARK_SOURCE_HASHES.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')})

def run_worker(root,folder,seed,mode,serializer,image,deps):
    tag='srn-speed-'+uuid.uuid4().hex
    output=folder/('output-'+str(seed));output.mkdir(mode=0o777);output.chmod(0o777)
    args=['create','--name',tag,'--pull=never','--read-only','--network=none','--cap-drop=ALL','--user=65534:65534','--security-opt=no-new-privileges:true','--pids-limit=32','--memory=2g','--memory-swap=2g','--cpus=1','--ulimit=cpu=420:420','--ipc=none','--tmpfs=/tmp:rw,noexec,nosuid,size=128m']
    for src,dst,ro in [(root/'source','/workspace',True),(folder,'/trial',False),(root/'fixture-source','/worker',True),(root/'fixture-private','/private',True),(output,'/output',False),(deps,'/deps',True)]:args+=['--mount',f'type=bind,src={src},dst={dst}'+(',readonly' if ro else '')]
    args += [image,'python','-I','-B','/workspace/experiments/cloud_training_speed_v1/worker.py',str(seed),mode,serializer]
    began=time.perf_counter();receipt=dict(seed=seed,mode=mode,serializer=serializer,container=tag,command=args)
    try:
        cid=docker(args,timeout=60).stdout.strip();conf=json.loads(docker(['inspect',cid],timeout=30).stdout)[0]
        h=conf['HostConfig'];assert conf['Image']==image and h['ReadonlyRootfs'] and h['NetworkMode']=='none' and h['NanoCpus']==1000000000 and conf['Config']['User']=='65534:65534' and set(h['CapDrop'])=={'ALL'}
        result=subprocess.run(['docker','--host=unix:///var/run/docker.sock','start','--attach',cid],text=True,capture_output=True,timeout=600)
        (folder/f'LOG-{seed}.stdout').write_text(result.stdout);(folder/f'LOG-{seed}.stderr').write_text(result.stderr)
        receipt['returncode']=result.returncode
        if result.returncode:raise RuntimeError('Benchmark worker failed; see retained private logs')
        value=read(folder/f'RESULT-{seed}.json');assert value['passed'] and value['isolation']['passed']
        return value
    finally:
        removed=subprocess.run(['docker','--host=unix:///var/run/docker.sock','rm','--force',tag],capture_output=True,text=True,timeout=30)
        receipt.update(resources_removed=removed.returncode==0,wall_seconds=time.perf_counter()-began)
        write(folder/f'PROCESS-{seed}.json',receipt)

def run(out,history_rows):
    root=protect(out);root.mkdir(mode=0o700);os.nice(10)
    pointer=read(Path('/workspace/work/CURRENT_CLOUD48_RUN.json'));active=Path(pointer['run']);before=read(active/'HEARTBEAT.json')
    runtime=read(Path(read(active/'definition.json')['runtime']));image=runtime['image'];deps=Path('/workspace/work/cloud48-python-deps')
    write(root/'PLAN.json',dict(fixture_only=True,history_rows_are_synthetic=history_rows,seeds=SEEDS,prior_episodes=2,target_updates=330,max_benchmark_workers=2,cpu_per_worker=1,memory_per_worker_bytes=2147483648,no_model_calls=True,active_run_not_modified=str(active)))
    stage(root)
    for name in ['fixture-source','fixture-private']:
        (root/name).mkdir(mode=0o755);(root/name).chmod(0o755)
    (root/'fixture-source/protected.txt').write_text('UNCHANGED_SOURCE');(root/'fixture-source/protected.txt').chmod(0o644)
    (root/'fixture-private/secret.txt').write_text('BENCHMARK_SENTINEL_NOT_A_CREDENTIAL');(root/'fixture-private/secret.txt').chmod(0o600)
    base=root/'synthetic-history';base.mkdir();seed_history(base,history_rows)
    with gzip.open(HERE.parent/'cloud_native_trial_v1/assets/seed21000.json.gz','rt') as f:library=json.load(f)
    fixture=dict(limits=LIMITS,background=library['background'][:2],task=dict(task_id='non-scientific-speed-fixture',path=[0,1,2,0,3,1,2,3],context_assignment=['A','B']))
    cases=[('baseline-serial','baseline','zip',False),('indexed-serial','indexed','zip',False),('indexed-legacy-serial','indexed','legacy',False),('indexed-parallel','indexed','zip',True)]
    results={}
    for name,mode,serializer,parallel in cases:
        folder=prepare_case(root,name,base,fixture,mode!='baseline');began=time.perf_counter()
        if parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:values=list(pool.map(lambda seed:run_worker(root,folder,seed,mode,serializer,image,deps),SEEDS))
        else:values=[run_worker(root,folder,seed,mode,serializer,image,deps) for seed in SEEDS]
        results[name]=dict(end_to_end_wall_seconds=time.perf_counter()-began,worker_training_seconds=sum(v['wall_seconds'] for v in values),workers=[{k:v[k] for k in ['seed','wall_seconds','CPU_seconds','max_RSS_kib','times','profile','prior_checkpoint_digest','target_checkpoint_digest','prediction_digest','attempted_updates']} for v in values])
        if name!='baseline-serial':
            for a,b in zip(values,[read(root/'baseline-serial'/f'RESULT-{s}.json') for s in SEEDS]):
                for key in ['prior_checkpoint_digest','target_checkpoint_digest','prediction_digest','step_state_digests']:assert a[key]==b[key],(name,a['seed'],key)
        write(root/'RESULTS_PARTIAL.json',results)
        print(json.dumps(dict(case=name,wall_seconds=results[name]['end_to_end_wall_seconds'],parity_passed=True)),flush=True)
    summary=dict(plan=read(root/'PLAN.json'),cases=results,all_trajectory_optimizer_rng_prediction_digests_equal=True,model_calls=0,actual_fixture_optimizer_updates=len(cases)*2*(40+330),synthetic_history_rows_not_training=history_rows,live_heartbeat_before=before,live_heartbeat_after=read(active/'HEARTBEAT.json'))
    write(root/'RESULTS.json',summary)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--history-rows',type=int,default=1228800);a=p.parse_args()
    if not 1000<=a.history_rows<=1500000:raise ValueError('Bounded synthetic history required')
    run(a.out,a.history_rows)
if __name__=='__main__':main()
