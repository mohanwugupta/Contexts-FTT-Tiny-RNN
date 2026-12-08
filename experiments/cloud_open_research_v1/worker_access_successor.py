"""Audited saved-round2 successor after explicit acceptance of both timeouts."""
import sqlite3,shutil
from pathlib import Path
from research_search.common import read,sha
from . import records
from .owner_successor import rows,CONTROL,copy_cli_snapshots,restore_worker_source_permissions
from .owner_timeout_restart import validate_rows,validate_evidence

def clone_saved_progress(previous,root,ack):
 from .status import project
 from .durable_backup import selected_files
 previous=Path(previous).resolve();root=Path(root).resolve();s=project(previous)
 if s['controller'].get('alive') or s['companion'].get('alive') or s['active_jobs'] or s['state'].get('status')!='blocked':raise ValueError('Stopped blocked donor with no active work required')
 before=sha(previous/'data/campaign.sqlite')
 if before!=ack['previous_ledger_sha256']:raise ValueError('Owner-accepted donor changed')
 validate_evidence(previous,ack)
 with sqlite3.connect((previous/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  db.row_factory=sqlite3.Row;original=rows(db)
  validate_rows(ack,[r for r in original['calls'] if r['status']!='reconciled'],[dict(r) for r in db.execute("select * from cpu where status!='reconciled' order by id")])
  expected_calls=9 if ack.get('version')=='owner-three-timeout-holds-v1' else 8
  if len(original['calls'])!=expected_calls or len(original['open_jobs'])!=1 or original['open_jobs'][0]['status']!='failed':raise ValueError('Exact saved round2 donor required')
  next_round=__import__('json').loads(db.execute("select value from meta where key='open_next_round'").fetchone()[0])
  if next_round!=2:raise ValueError('Saved next round changed')
  if root.exists():raise ValueError('Fresh successor root required')
  root.mkdir(parents=True,mode=0o700);archive=root/'research_records/owner_ceiling85/original';archive.mkdir(parents=True)
  for source in selected_files(previous):
   rel=source.relative_to(previous)
   if len(rel.parts)==1 and (source.name in CONTROL or source.name.startswith('OWNER_')):target=archive/rel
   elif rel.parts[:2] in [('research_records','owner_ceiling85'),('research_records','owner_timeout_restart')]:target=archive/'prior_owner_records'/rel
   else:target=root/rel
   target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
  for rel in ['research_records/decision_support_v1/STOP_COMPANION','research_records/evidence_tables_v1/FINISHED.json','research_records/evidence_tables_v1/HEARTBEAT.json']:
   p=root/rel
   if p.exists():
    q=archive/'service_controls'/rel;q.parent.mkdir(parents=True,exist_ok=True);p.rename(q)
  copy_cli_snapshots(previous,root,read(previous/'definition.json')['runtime']);restore_worker_source_permissions(root,read(previous/'definition.json'))
  (root/'data').mkdir(exist_ok=True)
  with sqlite3.connect(root/'data/campaign.sqlite') as new:db.backup(new)
 with sqlite3.connect(root/'data/campaign.sqlite') as db:
  if rows(db)!=original:raise ValueError('Copied accounting/work changed')
 if sha(previous/'data/campaign.sqlite')!=before:raise ValueError('Original donor changed')
 proof=dict(previous_root=str(previous),previous_ledger_sha256=before,original_start=read(previous/'START.json'),original_blocked=read(previous/('OWNER_CONTINUATION_BLOCKED.json' if (previous/'OWNER_CONTINUATION_BLOCKED.json').exists() else 'BLOCKED.json')),next_round=2,cached_roles=['open_initialization','open_learning','open_capacity','open_alternative','round1-open_critic','round1-open_pi'],retained_rows=original,same_scientific_lab=True,no_failed_job_replayed=True)
 records.seal(archive/'LINEAGE.json',proof);return proof
