from experiments.known_result_benchmark_v1.worker import clean
from experiments.known_result_benchmark_v1.reproduction import summarize

def test_negative_signed_effect_is_not_called_a_positive_cost():
 v=summarize([{'condition':'HH','seed':0,'passed':True,'report':{'published_mean_absolute_boundary_change':.2,'signed_boundary_events':[{'signed_boundary_change':-.2}],'learning_failure':False}}])
 assert v['runs'][0]['report']['signed_boundary_events'][0]['signed_boundary_change']==-.2
 assert v['scientific_status']=='pilot_only' and v['full_paper_replication'] is False

def test_failed_and_nan_outputs_are_preserved_without_zero_imputation():
 v=summarize([{'condition':'HH','seed':0,'passed':False,'error':'timeout'},{'condition':'LL','seed':0,'passed':True,'report':{'published_mean_absolute_boundary_change':None}}])
 assert v['attempts']==2 and v['completed']==1 and v['failed']==1
 assert v['runs'][0]['error']=='timeout' and clean(float('nan')) is None


def test_baseline_copy_is_readable_with_private_umask(tmp_path):
 import os
 from experiments.known_result_benchmark_v1.reproduction import readable_tree
 p=tmp_path/'source';p.mkdir(mode=0o700);d=p/'experiments';d.mkdir(mode=0o700);f=d/'probe.py';f.write_text('x=1');f.chmod(0o600)
 readable_tree(p)
 assert p.stat().st_mode&0o777==0o755 and d.stat().st_mode&0o777==0o755 and f.stat().st_mode&0o777==0o644


def test_runtime_snapshot_scripts_are_readable_without_changing_original(tmp_path):
 import hashlib
 from experiments.cloud_role_runner_v1.docker import stage_runtime_source
 source=tmp_path/'source';source.mkdir(mode=0o700)
 (source/'proxy.py').write_text('print("fixture")');(source/'proxy.py').chmod(0o600)
 (source/'codex').write_bytes(b'cli fixture');(source/'codex').chmod(0o555)
 dest=tmp_path/'stage';stage_runtime_source(source,dest,hashlib.sha256(b'cli fixture').hexdigest())
 assert (dest/'proxy.py').stat().st_mode&0o444==0o444
 assert (source/'proxy.py').stat().st_mode&0o777==0o600
 assert dest.stat().st_mode&0o777==0o755
