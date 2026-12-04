"""Share only verified CLI snapshots after transport cleanup; preserve all bytes."""
import os,time,uuid,stat,re
from pathlib import Path
from research_search.common import read,write,sha


def compact_runtime_snapshots(root,definition):
 root=Path(root).resolve();runtime_path=Path(definition['runtime'])
 if sha(runtime_path)!=definition['runtime_sha256']:raise ValueError('Runtime definition hash changed')
 expected=read(runtime_path)['source_hashes']['codex']
 if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('Invalid CLI hash identity')
 cache=root/'runtime_cache'/expected/'codex'
 if (root/'runtime_cache').is_symlink() or cache.parent.is_symlink():raise ValueError('Symlink in CLI cache path')
 if cache.exists() and (cache.is_symlink() or cache.resolve()!=cache or sha(cache)!=expected):raise ValueError('CLI cache hash changed')
 cached=cache.stat() if cache.exists() else None
 candidates=[];missing=[]
 for receipt in sorted((root/'calls').glob('*/RECEIPT.json')):
  if receipt.is_symlink() or receipt.parent.resolve()!=receipt.parent:raise ValueError('Symlink in transport evidence')
  saved=read(receipt)
  if saved.get('resources_removed') is not True:continue
  path=receipt.parent/'stage/source/codex'
  if not path.exists() and not path.is_symlink():
   if saved.get('failure_stage')=='setup' and saved.get('role_start_requested') is False and saved.get('execution_wall_seconds')==0:
    missing.append(str(path.relative_to(root)));continue
   raise ValueError('Missing CLI snapshot for completed execution')
  if path.is_symlink() or path.resolve()!=path or not stat.S_ISREG(path.stat().st_mode):raise ValueError('Unsafe CLI snapshot')
  metadata=path.stat()
  already_shared=cached is not None and (metadata.st_dev,metadata.st_ino)==(cached.st_dev,cached.st_ino)
  if not already_shared and sha(path)!=expected:raise ValueError('CLI snapshot hash changed')
  candidates.append(path)
 changed=0;reclaimed=0
 if candidates:
  cache.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
  if not cache.exists():os.link(candidates[0],cache);changed+=1
  cache.chmod(0o555)
  canonical=cache.stat()
  for path in candidates:
   old=path.stat()
   if (old.st_dev,old.st_ino)==(canonical.st_dev,canonical.st_ino):continue
   temporary=path.with_name('.codex-share-'+uuid.uuid4().hex)
   try:
    os.link(cache,temporary);os.replace(temporary,path)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
   finally:temporary.unlink(missing_ok=True)
   if sha(path)!=expected:raise ValueError('Shared CLI hash differs')
   changed+=1
   if old.st_nlink==1:reclaimed+=old.st_size
 prior=read(root/'RUNTIME_COMPACTION.json') if (root/'RUNTIME_COMPACTION.json').exists() else {}
 receipt=dict(cumulative_duplicate_file_bytes_reclaimed=prior.get('cumulative_duplicate_file_bytes_reclaimed',0)+reclaimed,at=time.time(),kind='verified-CLI-snapshot-sharing-v1',binary_sha256=expected,verified_completed_snapshots=len(candidates),verified_snapshot_paths=[str(p.relative_to(root)) for p in candidates],newly_shared_files=changed,duplicate_file_bytes_reclaimed=reclaimed,all_content_hashes_preserved=True,live_or_unresolved_transports_untouched=True,credentials_read_or_changed=False)
 receipt['missing_prestart_snapshot_paths']=missing
 write(root/'RUNTIME_COMPACTION.json',receipt)
 return receipt


def maintain(root,definition,store):
 """Optional byte sharing must not conceal scientific output or integrity errors."""
 cpu_id='open-storage-'+uuid.uuid4().hex
 store.reserve_cpu(cpu_id,30);began=time.process_time()
 try:
  try:return compact_runtime_snapshots(root,definition)
  except OSError as error:
   value=dict(at=time.time(),status='deferred',error_type=type(error).__name__,reason=str(error)[:500],scientific_artifacts_unchanged=True)
   write(Path(root)/'research_records/storage_maintenance'/(uuid.uuid4().hex+'.json'),value,True)
   return value
  except ValueError as error:raise RuntimeError('Runtime snapshot integrity failure: '+str(error)) from error
 finally:store.reconcile_cpu(cpu_id,time.process_time()-began)
