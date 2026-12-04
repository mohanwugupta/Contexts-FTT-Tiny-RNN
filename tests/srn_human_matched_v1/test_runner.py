import json,time,sqlite3
from pathlib import Path
from research_search.common import read,write,sha


def test_fresh_cohort_inherits_resources_without_old_science(tmp_path,monkeypatch):
 from experiments.srn_behavior_discovery_v2 import baseline24 as b
 from experiments.srn_human_matched_v1 import runner as h
 from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
 checkpoint=tmp_path/'previous.json';write(checkpoint,{'weekly_allowance':{'last_percent':19,'spent':71,'reset':1796888287}})
 runtime=tmp_path/'runtime.json';write(runtime,{'image':'sha256:'+'a'*64})
 previous=tmp_path/'old';old=b.prepare(previous,checkpoint_path=checkpoint,runtime_path=runtime,backup_repository=tmp_path/'old-backup');started=time.time()-100
 store=open_usage_store(previous/'data',old);store.set('started',started);store.reserve_cpu('previous_work',5);store.reconcile_cpu('previous_work',3);store.control('stopped');store.close()
 write(previous/'START.json',{'started_at':started,'deadline':started+86400});write(previous/'FINISHED.json',{'status':'completed','weekly_allowance':{'last_percent':19,'spent':71,'reset':1796888287},'usage':{'cpu_seconds':3}});write(previous/'state.json',{'status':'completed'})
 root=tmp_path/'new';before=b.PATTERNS;d=h.prepare(root,previous,tmp_path/'new-backup',runtime_path=runtime)
 assert b.PATTERNS==before and d['admission_deadline']==started+86400
 store=open_usage_store(root/'data',d);assert store.get('weekly_allowance')['spent']==71
 assert store.totals()['cpu_seconds']==3 and store.totals()['reserved_cpu_seconds']==80
 assert not store.db.execute('select 1 from calls').fetchone() and not store.db.execute('select 1 from open_jobs').fetchone();store.close()
 monkeypatch.setattr(b.manager,'run',lambda *a,**k:{'status':'completed','history':[]});monkeypatch.setattr(b.durable_backup,'checkpoint',lambda *a,**k:None)
 h.run(root);assert read(root/'START.json')['deadline']==started+86400 and read(root/'START.json')['cohort_started_at']>started
 assert read(root/'BASELINE_PROTOCOL.json')['paper_recipe_supplied'] is False


def test_missing_trace_is_advisory_and_preserved(tmp_path):
 from experiments.srn_human_matched_v1.audit import audit_job
 from experiments.srn_human_matched_v1.protocol import protocol
 write(tmp_path/'HUMAN_PROTOCOL.json',protocol())
 d={'human_protocol_file':'HUMAN_PROTOCOL.json','human_protocol_sha256':sha(tmp_path/'HUMAN_PROTOCOL.json')}
 r=audit_job(tmp_path,d,'open-fixture',{})
 assert r['status']=='unavailable' and not r['full_behavioral_target_verified'] and (tmp_path/r['source']).exists()


def test_companion_cannot_launch_before_controller_start(tmp_path,monkeypatch):
 import pytest
 from experiments.srn_human_matched_v1.launch import start_companion
 import subprocess
 monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('Must not launch before controller readiness'))
 with pytest.raises(ValueError,match='START'):start_companion(tmp_path,tmp_path)
