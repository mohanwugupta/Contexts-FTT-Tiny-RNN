import json,subprocess
import pytest
from research_search.common import read,write

def test_backup_retries_push_without_recollecting_or_recommitting(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import durable_backup as b
 root=tmp_path/'run';repo=tmp_path/'repo';repo.mkdir();seen=[];sleeps=[]
 monkeypatch.setattr(b,'collect',lambda *a:dict(files={}))
 monkeypatch.setattr(b.time,'sleep',lambda n:sleeps.append(n))
 def run(cmd,**kwargs):
  op=cmd[3];seen.append(op)
  return subprocess.CompletedProcess(cmd,1 if op=='push' and seen.count('push')<3 else 0,stdout='commit\n',stderr='')
 monkeypatch.setattr(b.subprocess,'run',run)
 v=b.checkpoint(root,None,7,dict(repository=str(repo),github_config='existing',branch='archive'))
 assert seen.count('commit')==1 and seen.count('push')==3 and len(sleeps)==2
 assert len(v['push_attempts'])==3 and v['remote_push_succeeded']

def test_persistent_backup_failure_keeps_prior_success_receipt(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import durable_backup as b
 root=tmp_path/'run';repo=tmp_path/'repo';repo.mkdir();write(root/'DURABLE_BACKUP.json',{'commit':'previous'})
 monkeypatch.setattr(b,'collect',lambda *a:dict(files={}))
 monkeypatch.setattr(b.time,'sleep',lambda n:None)
 seen=[]
 def run(cmd,**kwargs):
  seen.append(cmd[3]);return subprocess.CompletedProcess(cmd,1 if cmd[3]=='push' else 0,stdout='commit',stderr='private diagnostic must not appear')
 monkeypatch.setattr(b.subprocess,'run',run)
 with pytest.raises(RuntimeError):b.checkpoint(root,None,8,dict(repository=str(repo),github_config='existing',branch='archive'))
 assert seen.count('push')==5 and read(root/'DURABLE_BACKUP.json')['commit']=='previous'

def test_large_list_item_returns_nested_paths_and_remains_partial(tmp_path):
 from experiments.cloud_open_research_v1.evidence import artifact_view
 write(tmp_path/'report.json',{'measurements':[{'step':0,'raw_pairs':['x'*2000]*30,'directional_ce':{'A':.1,'B':.2}}]})
 v,_=artifact_view(tmp_path,'report.json',{'json_path':['measurements'],'offset':0,'limit':1})
 assert not v['complete'];item=v['content'][0]
 assert item['fields']['step']==0 and item['fields']['directional_ce']=={'A':.1,'B':.2}
 assert item['fields']['raw_pairs']['fetch_json_path']==['measurements',0,'raw_pairs']

def test_only_closed_prestart_failure_may_have_absent_cli_snapshot(tmp_path):
 from tests.cloud_open_research_v1.test_open_storage import setup_snapshots
 from experiments.cloud_open_research_v1.storage import compact_runtime_snapshots
 r,d,paths=setup_snapshots(tmp_path);paths[0].unlink()
 write(r/'calls/first/RECEIPT.json',dict(resources_removed=True,failure_stage='setup',role_start_requested=False,execution_wall_seconds=0))
 assert compact_runtime_snapshots(r,d)['missing_prestart_snapshot_paths']
 write(r/'calls/first/RECEIPT.json',dict(resources_removed=True,passed=True))
 with pytest.raises(ValueError,match='Missing'):compact_runtime_snapshots(r,d)

def test_optional_maintenance_io_defers_but_integrity_is_operational_error(tmp_path,monkeypatch):
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 from experiments.cloud_open_research_v1 import storage
 s=Store(tmp_path/'data',LIMITS);s.control('running')
 def fail(*a):raise OSError('temporary filesystem issue')
 monkeypatch.setattr(storage,'compact_runtime_snapshots',fail)
 assert storage.maintain(tmp_path,{},s)['status']=='deferred'
 def corrupt(*a):raise ValueError('hash changed')
 monkeypatch.setattr(storage,'compact_runtime_snapshots',corrupt)
 with pytest.raises(RuntimeError,match='integrity'):storage.maintain(tmp_path,{},s)
 assert s.db.execute("SELECT count(*) FROM cpu WHERE status!='reconciled'").fetchone()[0]==0
 s.close()

def test_completed_role_is_saved_before_integrity_maintenance_and_reused(tmp_path,monkeypatch):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1 import manager,storage,engine
 from experiments.cloud_open_research_v1.fixture import SOURCE
 from experiments.cloud_development_search_v1 import controller as c
 from research_search.common import sha
 out,_=prepared(tmp_path);d=read(out/'definition.json');runtime=read(d['runtime']);source=tmp_path/'runtime-source';source.mkdir();(source/'codex').write_bytes(b'fixture');runtime['source']=str(source);write(d['runtime'],runtime);d['runtime_sha256']=sha(d['runtime']);write(out/'definition.json',d)
 seen=[]
 def call(root,definition,store,rt,auth,n,role,context,deadline):
  seen.append(role)
  if role in manager.PROPOSERS:return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
  if role=='open_critic':return dict(assessment='test',next_test='none',uncertainties='unknown')
  return dict(plans=[],stop=True,reason='fixture',addressed_message_ids=[])
 monkeypatch.setattr(c,'call_role',call);monkeypatch.setattr(engine,'storage_guard',lambda *a,**k:None)
 def corrupt(*a):raise ValueError('hash changed')
 monkeypatch.setattr(storage,'compact_runtime_snapshots',corrupt)
 with pytest.raises(RuntimeError,match='integrity'):manager.run(out,'unused')
 assert read(out/'open_rounds/1/open_initialization.json')['reply']['id']=='open_initialization'
 monkeypatch.setattr(storage,'compact_runtime_snapshots',lambda *a:None)
 manager.run(out,'unused')
 assert seen.count('open_initialization')==1
