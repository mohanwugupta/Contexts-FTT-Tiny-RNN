def test_push_diagnostic_is_classified_without_raw_stderr():
 from experiments.cloud_open_research_v1.durable_backup import push_failure
 v=push_failure(1,'fatal: Could not resolve host: github.com SECRET_TOKEN')
 assert v['category']=='dns' and 'SECRET' not in str(v)


def test_all_failure_attempts_and_backoff_preserve_last_good_backup(tmp_path,monkeypatch):
 import subprocess
 from experiments.cloud_open_research_v1 import durable_backup as b
 from research_search.common import write,read
 root=tmp_path/'run';repo=tmp_path/'repo';repo.mkdir();write(root/'DURABLE_BACKUP.json',{'commit':'old'})
 monkeypatch.setattr(b,'collect',lambda *a:dict(files={}))
 sleeps=[];monkeypatch.setattr(b.time,'sleep',sleeps.append)
 def run(cmd,**kwargs):return subprocess.CompletedProcess(cmd,1 if cmd[3]=='push' else 0,stdout='commit',stderr='fatal: connection reset PRIVATE')
 monkeypatch.setattr(b.subprocess,'run',run)
 import pytest
 with pytest.raises(RuntimeError):b.checkpoint(root,None,45,dict(repository=str(repo),github_config='existing',branch='archive'))
 assert sleeps==[2,10,30,60] and read(root/'DURABLE_BACKUP.json')=={'commit':'old'}
 records=list((root/'research_records/backup_attempts').glob('*.json'));assert len(records)==5
 for p in records:assert 'PRIVATE' not in p.read_text()
 assert read(max(records,key=lambda p:p.stat().st_mtime))['attempts'][-1]['diagnostic']['category']=='connection_reset'


def test_recovery_manifest_is_included_in_scientific_backup(tmp_path):
 from experiments.cloud_open_research_v1.durable_backup import selected_files
 p=tmp_path/'RUN_MANIFEST-backup-push-repair-v2.json';p.write_text('{}')
 assert p in selected_files(tmp_path)
