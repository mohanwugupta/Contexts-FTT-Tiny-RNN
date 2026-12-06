import pytest

def test_live_log_reader_rejects_symlinks_and_hardlinks(tmp_path):
 from experiments.cloud_open_research_v1.supervisor import log_chunk
 import os
 secret=tmp_path/'secret';secret.write_text('PRIVATE')
 link=tmp_path/'STDOUT.log';link.symlink_to(secret)
 assert log_chunk(link,0)==b''
 link.unlink();os.link(secret,link);assert log_chunk(link,0)==b''



def fixture(tmp_path):
 import json,time
 from research_search.orchestration.store import Store
 from experiments.cloud_open_research_v1 import engine
 s=Store(tmp_path/'data',dict(tokens=1000,cpu_seconds=100,optimizer_steps=100,wall_seconds=100,proposals=48,active_branches=1));engine.install(s);s.control('running')
 engine.register(s,dict(id='p',hypothesis='h',alternative='a',source='def run(r,o):pass\ndef predict(r,p):pass\n'))
 plan=dict(action='pilot',program='p',parent=None,cpu_seconds=5,wall_seconds=10,request={},reason='test',outcomes='test')
 job=engine.admit(tmp_path,s,plan,time.time()+50);return s,job,plan


def test_cancellation_reconciles_cpu_and_is_not_replayed(tmp_path,monkeypatch):
 import time
 from research_search.common import write
 from experiments.cloud_open_research_v1 import engine
 s,job,plan=fixture(tmp_path);s.db.execute('delete from open_jobs');s.db.execute('delete from cpu');s.db.commit()
 def execute(root,definition,program,job,checkpoint=None):
  folder=root/'open_attempts'/job['id'];art=folder/'artifacts';art.mkdir(parents=True);(art/'STDOUT.log').write_text('partial progress')
  receipt=dict(cpu_seconds=1,passed=False,cancelled=True);write(folder/'PROCESS.json',receipt);write(folder/'LIFECYCLE.json',dict(resources_removed=True));return receipt
 monkeypatch.setattr(engine,'execute',execute);result=engine.run_job(tmp_path,{},s,plan,time.time()+50)
 assert result['cancelled'] and s.totals()['reserved_cpu_seconds']==0 and s.totals()['cpu_seconds']==1
 assert s.db.execute('select status from open_jobs').fetchone()[0]=='cancelled'
 with pytest.raises(ValueError,match='replayed'):engine.admit(tmp_path,s,plan,time.time()+50)
 s.close()


def test_old_workers_have_no_kill_fallback(tmp_path):
 from experiments.lab_tools_v1 import operations
 s,job,plan=fixture(tmp_path)
 with pytest.raises(ValueError,match='predates'):operations.cancel(tmp_path,job['id'],'stop')
 assert not (tmp_path/'open_attempts'/job['id']/'control/CANCEL.json').exists();s.close()


def test_live_identity_mismatch_cannot_cancel(tmp_path,monkeypatch):
 from research_search.common import write
 from experiments.lab_tools_v1 import operations
 from experiments.cloud_open_research_v1 import engine
 import json,types
 s,job,plan=fixture(tmp_path);folder=tmp_path/'open_attempts'/job['id'];(folder/'control').mkdir(parents=True)
 source=json.loads(s.db.execute('select value from open_programs').fetchone()[0])['source']
 write(folder/'LIVE.json',dict(version='live-numerical-job-v1',job_id=job['id'],container_id='a'*64,container_name='srn-open-'+'b'*32,image='sha256:x',control_mount=str((folder/'control').resolve()),source_sha256=engine.sha_source(source)))
 monkeypatch.setattr(operations.subprocess,'run',lambda *a,**k:types.SimpleNamespace(returncode=0,stdout='\n'.join(json.dumps(x) for x in ['WRONG','/srn-open-'+'b'*32,'sha256:x','running',[]])))
 with pytest.raises(ValueError,match='identity'):operations.cancel(tmp_path,job['id'],'stop')
 assert not (folder/'control/CANCEL.json').exists();s.close()


def test_live_log_byte_windows(tmp_path):
 from experiments.cloud_open_research_v1.supervisor import log_chunk
 p=tmp_path/'STDOUT.log';p.write_bytes(b'abcdef')
 assert log_chunk(p,2)==b'cdef'


def test_capture_demultiplexes_experiment_chunks_only(tmp_path):
 import sys,base64
 from experiments.cloud_open_research_v1.transport import capture_attach
 chunk=base64.b64encode(b'progress').decode()
 script="print('LIVE_LOG STDOUT.log 0 "+chunk+"');print('ARTIFACTS_BYTES 1');print('xRECEIPT_PRIVATE')"
 assert capture_attach([sys.executable,'-c',script],tmp_path/'raw',tmp_path/'err',tmp_path/'live',5)==0
 assert (tmp_path/'live/STDOUT.log').read_text()=='progress'
 assert 'PRIVATE' not in (tmp_path/'live/STDOUT.log').read_text()
 assert (tmp_path/'raw').read_text().startswith('ARTIFACTS_BYTES')


def test_live_log_offsets_are_independent_per_stream(tmp_path,monkeypatch):
 from experiments.lab_tools_v1 import operations
 folder=tmp_path/'job';(folder/'live').mkdir(parents=True);(folder/'live/STDOUT.log').write_text('long output');(folder/'live/STDERR.log').write_text('new')
 monkeypatch.setattr(operations,'_identity',lambda *a:({'status':'running'},folder,{'container_id':'x'}))
 monkeypatch.setattr(operations,'_container',lambda *a:{'state':'running'})
 v=operations.logs(tmp_path,'job',{'STDOUT.log':5,'STDERR.log':0})
 assert v['streams']['STDOUT.log']['content']=='output' and v['streams']['STDERR.log']['content']=='new'


def test_rescore_cannot_import_running_or_cancelled_work(tmp_path):
 from experiments.lab_tools_v1.rescore import rescore
 s,job,plan=fixture(tmp_path)
 with pytest.raises(ValueError,match='completed'):rescore(tmp_path,job['id'],tmp_path.parent/(tmp_path.name+'-out'))
 s.close()


def test_backend_error_never_exposes_receipt_key(monkeypatch):
 import subprocess
 from experiments.cloud_open_research_v1 import transport
 def fail(*a,**k):raise subprocess.CalledProcessError(1,['docker','--env','OPEN_RECEIPT_KEY=PRIVATE'])
 monkeypatch.setattr(transport.subprocess,'run',fail)
 with pytest.raises(RuntimeError) as e:transport.docker(['create'])
 assert 'PRIVATE' not in str(e.value) and 'OPEN_RECEIPT' not in str(e.value)
