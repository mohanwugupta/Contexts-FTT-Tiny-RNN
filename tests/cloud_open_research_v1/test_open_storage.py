import os,hashlib
from pathlib import Path
import pytest
from research_search.common import write,sha
from experiments.cloud_open_research_v1.engine import storage_guard

def setup_snapshots(tmp):
 root=tmp/'run';root.mkdir();runtime=tmp/'runtime.json'
 data=b'pinned CLI fixture\n';expected=hashlib.sha256(data).hexdigest()
 write(runtime,dict(source_hashes={'codex':expected}))
 definition=dict(runtime=str(runtime),runtime_sha256=sha(runtime))
 paths=[]
 for label,clean in [('first',True),('second',True),('active',False)]:
  p=root/'calls'/label/'stage/source/codex';p.parent.mkdir(parents=True);p.write_bytes(data);p.chmod(0o755)
  write(root/'calls'/label/'RECEIPT.json',dict(resources_removed=clean))
  paths.append(p)
 return root,definition,paths

def test_verified_completed_snapshots_share_bytes_and_active_snapshot_stays_separate(tmp_path):
 from experiments.cloud_open_research_v1.storage import compact_runtime_snapshots
 root,d,paths=setup_snapshots(tmp_path);hashes=[sha(p) for p in paths]
 receipt=compact_runtime_snapshots(root,d)
 assert [sha(p) for p in paths]==hashes
 assert paths[0].stat().st_ino==paths[1].stat().st_ino
 assert paths[2].stat().st_ino!=paths[0].stat().st_ino
 assert receipt['newly_shared_files']==2 and receipt['duplicate_file_bytes_reclaimed']==paths[0].stat().st_size
 assert compact_runtime_snapshots(root,d)['newly_shared_files']==0

def test_snapshot_hash_mismatch_preserves_original_bytes(tmp_path):
 from experiments.cloud_open_research_v1.storage import compact_runtime_snapshots
 root,d,paths=setup_snapshots(tmp_path);paths[0].write_bytes(b'changed')
 before=[p.read_bytes() for p in paths]
 with pytest.raises(ValueError,match='hash'):compact_runtime_snapshots(root,d)
 assert [p.read_bytes() for p in paths]==before

def test_storage_guard_counts_hardlinked_retained_content_once(tmp_path):
 p=tmp_path/'large-sparse';p.touch()
 with p.open('r+b') as f:f.truncate(6*1024**3)
 os.link(p,tmp_path/'same-content')
 value=storage_guard(tmp_path)
 assert value['used_bytes']==6*1024**3

def test_later_compaction_counts_only_newly_shared_snapshot(tmp_path):
 from experiments.cloud_open_research_v1.storage import compact_runtime_snapshots
 root,d,paths=setup_snapshots(tmp_path)
 first=compact_runtime_snapshots(root,d)
 write(root/'calls/active/RECEIPT.json',dict(resources_removed=True))
 second=compact_runtime_snapshots(root,d)
 assert second['newly_shared_files']==1
 assert second['cumulative_duplicate_file_bytes_reclaimed']==first['duplicate_file_bytes_reclaimed']+paths[2].stat().st_size
 assert len({p.stat().st_ino for p in paths})==1
