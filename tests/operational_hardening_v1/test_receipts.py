import subprocess,sys,time,json
from experiments.cloud_role_runner_v1.bootstrap import monitor_child
from experiments.cloud_role_runner_v1.docker import harvest_output
from experiments.cloud_role_runner_v1.timing import inner_deadline


def test_inner_deadline_leaves_receipt_time_without_extending_allowance():
    d=inner_deadline(100,600,now=101)
    assert 101<d<700
    assert inner_deadline(100,600,absolute_deadline=110,now=101)<110


def test_blocked_large_prompt_write_is_timed_out_and_reaped():
    p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    began=time.monotonic()
    r=monitor_child(p,b'x'*1000000,None,'fixture_timeout',b'{}',began+.2)
    assert r['timed_out'] and p.poll() is not None
    assert time.monotonic()-began<3


def test_harvest_missing_receipt_preserves_timeout_and_unknown_cpu(tmp_path):
    (tmp_path/'output').mkdir()
    r={'timed_out':True,'returncode':137}
    harvest_output(tmp_path,r,b'{}')
    assert r['timed_out'] is True and r['CPU_seconds'] is None
    assert r['receipt_status']=='missing_process'
    assert r.get('isolation') is None


def test_cooperative_cancel_reaps_child():
    p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    r=monitor_child(p,b'',None,'fixture_timeout',b'{}',time.monotonic()+5,cancelled=lambda:True)
    assert r['cancelled'] and not r['timed_out'] and p.poll() is not None


def test_normal_complete_prompt_is_delivered():
    p=subprocess.Popen([sys.executable,'-c','import sys;print(len(sys.stdin.buffer.read()))'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    r=monitor_child(p,b'x'*1000000,None,'fixture_success',b'{}',time.monotonic()+5)
    assert bytes(r['out']).strip()==b'1000000' and not r['timed_out']


def test_atomic_receipt_and_valid_harvest(tmp_path):
    from experiments.cloud_role_runner_v1.bootstrap import save_process
    out=tmp_path/'output';save_process(out,{'CPU_seconds':.25,'timed_out':True,'returncode':-9})
    r={};harvest_output(tmp_path,r,b'{}')
    assert r['CPU_seconds']==.25 and r['timed_out']
    assert not list(out.glob('*.tmp'))


def test_invalid_cpu_cannot_be_accepted_as_process_receipt(tmp_path):
    out=tmp_path/'output';out.mkdir();(out/'PROCESS.json').write_text('{"CPU_seconds":-1,"returncode":0}')
    r={};assert harvest_output(tmp_path,r,b'{}') is None
    assert r['CPU_seconds'] is None and r['receipt_status']=='invalid_process'
