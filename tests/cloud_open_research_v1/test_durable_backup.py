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
