import io,json,tarfile,time,hashlib,hmac
from pathlib import Path
import pytest
from research_search.orchestration.store import Store
from experiments.cloud_open_research_v1 import engine,transport
from experiments.cloud_open_research_v1.fixture import SOURCE
LIMITS=dict(tokens=10000,cpu_seconds=1000,optimizer_steps=100,wall_seconds=1000,proposals=48,active_branches=1)

def setup(tmp):
 s=Store(tmp/'data',LIMITS);engine.install(s);s.control('running');engine.register(s,dict(id='idea',hypothesis='h',alternative='a',source=SOURCE));return s

def plan(**kwargs):return dict(action='pilot',program='idea',parent=None,cpu_seconds=10,wall_seconds=20,request={},reason='decision',outcomes='changes next action')|kwargs

def test_four_global_slots_and_failed_job_not_replayed(tmp_path):
 s=setup(tmp_path)
 jobs=[engine.admit(tmp_path,s,plan(request={'seed':i}),time.time()+100) for i in range(4)]
 assert len({j['id'] for j in jobs})==4
 with pytest.raises(Exception):engine.admit(tmp_path,s,plan(request={'seed':5}),time.time()+100)
 assert s.totals()['reserved_cpu_seconds']==60
 s.db.execute("UPDATE open_jobs SET status='failed' WHERE id=?",(jobs[0]['id'],))
 with pytest.raises(ValueError):engine.admit(tmp_path,s,plan(request={'seed':0}),time.time()+100)
 s.close()

def test_source_version_and_unknown_parent_guards(tmp_path):
 s=setup(tmp_path)
 with pytest.raises(ValueError):engine.register(s,dict(id='idea',hypothesis='h',alternative='a',source=SOURCE+'\n# changed'))
 with pytest.raises(ValueError):engine.admit(tmp_path,s,plan(action='extend',parent='missing'),time.time()+100)
 assert s.totals()['reserved_cpu_seconds']==0
 s.close()

def test_receipt_signature_nonce_and_cpu_validation():
 r=dict(nonce='job',cpu_seconds=1);raw=json.dumps(r,sort_keys=True,separators=(',',':'));key='secret'
 value=json.dumps(dict(receipt=r,mac=hmac.new(key.encode(),raw.encode(),hashlib.sha256).hexdigest()))
 assert transport.verify_envelope(value,key,'job')['cpu_seconds']==1
 with pytest.raises(ValueError):transport.verify_envelope(value,'wrong','job')
 with pytest.raises(ValueError):transport.verify_envelope(value,key,'other')

@pytest.mark.parametrize('name,kind',[('../escape',tarfile.REGTYPE),('/absolute',tarfile.REGTYPE),('link',tarfile.SYMTYPE),('hardlink',tarfile.LNKTYPE)])
def test_untrusted_archives_cannot_escape(tmp_path,name,kind):
 buffer=io.BytesIO()
 with tarfile.open(fileobj=buffer,mode='w') as t:
  member=tarfile.TarInfo(name);member.type=kind;member.size=0;member.linkname='/outside';t.addfile(member)
 buffer.seek(0)
 with pytest.raises(ValueError):transport.extract_archive(buffer,tmp_path/'artifacts')
 assert not (tmp_path/'escape').exists()

def test_checkpoint_tampering_rejected(tmp_path):
 f=tmp_path/'open_attempts/parent/artifacts';f.mkdir(parents=True);(f/'model').write_text('before')
 from research_search.common import write,sha
 write(f.parent/'ARTIFACTS.json',{'model':sha(f/'model')});(f/'model').write_text('after')
 with pytest.raises(ValueError):engine.artifacts(tmp_path,'parent')


def test_cleanup_failure_blocks_further_dispatch_even_with_known_cpu(tmp_path,monkeypatch):
 from research_search.common import write
 s=setup(tmp_path)
 def broken(root,definition,program,job,checkpoint=None):
  folder=root/'open_attempts'/job['id'];folder.mkdir(parents=True)
  write(folder/'PROCESS.json',{'cpu_seconds':1})
  write(folder/'LIFECYCLE.json',{'resources_removed':False})
  raise RuntimeError('cleanup failed')
 monkeypatch.setattr(engine,'execute',broken)
 with pytest.raises(RuntimeError):engine.run_job(tmp_path,{},s,plan(),time.time()+100)
 assert s.totals()['cpu_seconds']==1
 assert s.db.execute('SELECT status FROM open_jobs').fetchone()[0]=='unknown'
 with pytest.raises(Exception):engine.admit(tmp_path,s,plan(request={'other':True}),time.time()+100)
 s.close()


def test_storage_boundary_does_not_charge_a_job(tmp_path,monkeypatch):
 from research_search.orchestration.budget import BudgetError
 s=setup(tmp_path)
 def full(*args):raise BudgetError('storage full')
 monkeypatch.setattr(engine,'storage_guard',full)
 with pytest.raises(BudgetError):engine.admit(tmp_path,s,plan(),time.time()+100)
 assert s.totals()['reserved_cpu_seconds']==0 and s.db.execute('SELECT count(*) FROM open_jobs').fetchone()[0]==0
 s.close()


def test_regular_artifact_extracts_with_exact_contents(tmp_path):
 data=b'checkpoint-content';buffer=io.BytesIO()
 with tarfile.open(fileobj=buffer,mode='w') as t:
  member=tarfile.TarInfo('nested/model.pt');member.size=len(data);t.addfile(member,io.BytesIO(data))
 buffer.seek(0);result=transport.extract_archive(buffer,tmp_path/'artifacts')
 assert result==dict(files=1,bytes=len(data))
 assert (tmp_path/'artifacts/nested/model.pt').read_bytes()==data

@pytest.mark.parametrize('job',['../outside','/outside','x/../../y'])
def test_saved_artifact_lookup_is_confined(tmp_path,job):
 with pytest.raises(ValueError):engine.artifacts(tmp_path,job)

def test_admitted_job_can_finish_in_bounded_grace_without_new_admission(tmp_path,monkeypatch):
 from research_search.common import write
 s=setup(tmp_path);received=[]
 def completed(root,definition,program,job,checkpoint=None):
  received.append(job['wall_seconds'])
  folder=root/'open_attempts'/job['id']/'artifacts';folder.mkdir(parents=True)
  write(folder/'RETURN.json',{})
  return dict(passed=True,cpu_seconds=1)
 monkeypatch.setattr(engine,'execute',completed)
 result=engine.run_job(tmp_path,{'finish_active_grace_seconds':900},s,plan(),time.time()+2)
 assert result['passed'] and received==[20]
 with pytest.raises(Exception):engine.admit(tmp_path,s,plan(request={'late':True}),time.time()-1)
 s.close()
