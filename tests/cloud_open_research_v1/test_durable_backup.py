from pathlib import Path
import sqlite3
from research_search.common import write,sha
from experiments.cloud_open_research_v1.durable_backup import collect

def test_scientific_snapshot_retains_failure_checkpoint_and_consistent_SQL_without_auth(tmp_path):
 root=tmp_path/'run';(root/'data').mkdir(parents=True)
 with sqlite3.connect(root/'data/campaign.sqlite') as db:
  db.execute('CREATE TABLE evidence(status TEXT)');db.execute("INSERT INTO evidence VALUES('failed')")
 write(root/'definition.json',{'new_cohort':True});write(root/'open_rounds/287/RESULT.json',{'status':'failed'})
 model=root/'open_attempts/job/artifacts/model.pt';model.parent.mkdir(parents=True);model.write_bytes(b'checkpoint')
 write(root/'calls/role/stage/auth/auth.json',{'secret':'DO NOT COPY'});write(root/'credential_renewals/one/stdout.private.log',{'secret':'DO NOT COPY'})
 out=tmp_path/'archive';m=collect(root,out)
 assert 'open_attempts/job/artifacts/model.pt' in m['files']
 assert 'open_rounds/287/RESULT.json' in m['files']
 assert not any('auth' in k or 'credential_renewals' in k for k in m['files'])
 for v in m['files'].values():assert sha(out/'objects'/v['sha256'])==v['sha256']
 with sqlite3.connect(out/'objects'/m['files']['data/campaign.sqlite']['sha256']) as db:
  assert db.execute('SELECT status FROM evidence').fetchone()[0]=='failed'
 second=collect(root,out);assert set(second['files'])==set(m['files'])
 assert len(list((out/'objects').iterdir()))==len({v['sha256'] for v in second['files'].values()})


def test_ready_role_proof_is_selected_for_remote_recovery(tmp_path):
 from experiments.cloud_open_research_v1.durable_backup import selected_files
 write(tmp_path/'calls/role-READY.json',{'reconciled':True})
 write(tmp_path/'calls/role/stage/auth/auth.json',{'secret':'exclude'})
 assert [str(p.relative_to(tmp_path)) for p in selected_files(tmp_path)]==['calls/role-READY.json']


def test_controller_failure_is_backed_up_without_restarting(tmp_path,monkeypatch):
 import pytest
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1 import manager,durable_backup
 out,_=prepared(tmp_path);d=__import__('json').loads((out/'definition.json').read_text());d['durable_backup']={'fixture':True};write(out/'definition.json',d);seen=[]
 def backup(root,store,label,config):seen.append((label,__import__('json').loads((root/'state.json').read_text()).get('status')))
 def call(*a):raise RuntimeError('fixture quota interruption')
 monkeypatch.setattr(durable_backup,'checkpoint',backup)
 with pytest.raises(RuntimeError,match='quota interruption'):manager.run(out,None,call=call)
 assert seen[-1]==('interrupted','blocked')
 assert len(seen)==2


def test_safe_standalone_role_requests_are_archived_but_auth_is_excluded(tmp_path):
 from experiments.cloud_open_research_v1.durable_backup import selected_files
 from research_search.common import write
 write(tmp_path/'requests/author.json',{'prompt':'scientific observations only'})
 write(tmp_path/'requests/auth.json',{'synthetic_secret':True})
 assert tmp_path/'requests/author.json' in selected_files(tmp_path)
 assert tmp_path/'requests/auth.json' not in selected_files(tmp_path)


def test_backup_serializes_message_retirement(tmp_path,monkeypatch):
 import fcntl,os,pytest
 from experiments.cloud_open_research_v1 import durable_backup as backup
 root=tmp_path/'run';(root/'data').mkdir(parents=True)
 with sqlite3.connect(root/'data/campaign.sqlite') as db:db.execute('create table evidence(value)')
 write(root/'communication/messages/evtbl-old.json',{'preserved':True})
 original=backup.selected_files
 def selected(folder):
  fd=os.open(folder/'communication/.lock',os.O_CREAT|os.O_RDWR,0o600)
  try:
   with pytest.raises(BlockingIOError):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  finally:os.close(fd)
  return original(folder)
 monkeypatch.setattr(backup,'selected_files',selected)
 manifest=backup.collect(root,tmp_path/'archive')
 assert 'communication/messages/evtbl-old.json' in manifest['files']


def test_companion_retirement_waits_for_snapshot(tmp_path,monkeypatch):
 import threading
 from experiments.cloud_open_research_v1 import durable_backup as backup
 from experiments.cloud_open_research_v1.table_companion import publish
 root=tmp_path/'run';(root/'data').mkdir(parents=True)
 with sqlite3.connect(root/'data/campaign.sqlite') as db:db.execute('create table evidence(value)')
 publish(root,{'answer':'old'});old=next((root/'communication/messages').glob('evtbl-*.json'))
 enumerated=threading.Event();attempted=threading.Event();done=threading.Event();errors=[]
 original=backup.selected_files
 def selected(folder):
  paths=original(folder);enumerated.set();assert attempted.wait(2)
  assert not done.wait(.1)
  return paths
 monkeypatch.setattr(backup,'selected_files',selected)
 def retire():
  try:
   assert enumerated.wait(2);attempted.set();publish(root,{'answer':'new'})
  except BaseException as error:errors.append(error)
  finally:done.set()
 worker=threading.Thread(target=retire);worker.start()
 try:manifest=backup.collect(root,tmp_path/'archive')
 finally:worker.join(3)
 assert done.is_set() and not errors
 assert str(old.relative_to(root)) in manifest['files']
 assert not old.exists()
 assert (root/'research_records/evidence_tables_v1/messages_retired'/old.name).exists()
 for entry in manifest['files'].values():assert sha(tmp_path/'archive/objects'/entry['sha256'])==entry['sha256']
