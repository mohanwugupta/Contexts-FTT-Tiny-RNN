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
