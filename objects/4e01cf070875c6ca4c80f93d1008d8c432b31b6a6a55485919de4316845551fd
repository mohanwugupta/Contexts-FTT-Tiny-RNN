"""Opt-in frozen-checkpoint evaluation; no automatic dispatch or live feedback."""
import json,os,sqlite3,time
from pathlib import Path
from research_search.common import read,sha
from . import records,engine
from .contract import ID,digest,score_predictions


def vault_path(root,vault,identity):
 root=Path(root).resolve();raw_vault=Path(vault).absolute();vault=raw_vault.resolve();project=Path(__file__).resolve().parents[2]
 if not isinstance(identity,str) or not ID.fullmatch(identity):raise ValueError('Invalid heldout identity')
 if vault.is_relative_to(root) or vault.is_relative_to(project) or root.is_relative_to(vault):raise ValueError('Private vault must be outside run and repository')
 if any(p.is_symlink() for p in [raw_vault,*raw_vault.parents]):raise ValueError('Unsafe vault')
 return vault/identity


def freeze(root,vault,identity,program,job_id,cases,protocol):
 root=Path(root).resolve();private=vault_path(root,vault,identity)
 if private.exists():raise ValueError('Heldout identity already frozen')
 if not isinstance(cases,list) or not cases or len(cases)>10000:raise ValueError('Bounded heldout cases required')
 for case in cases:
  if not isinstance(case,dict) or set(case)!={'input','label'} or not isinstance(case['input'],dict) or type(case['label']) is not int or not 0<=case['label']<4:raise ValueError('Invalid heldout case')
 known=set()
 for name in ['TRAINING.json','EVALUATION.json']:
  for case in read(root/name):known.add(digest(case['input']))
 if any(digest(c['input']) in known for c in cases):raise ValueError('Heldout inputs overlap training/development cases')
 folder=engine.artifacts(root,job_id);manifest=read(folder.parent/'ARTIFACTS.json')
 private.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
 if private.parent.stat().st_mode & 0o077:raise ValueError('Use a private0700vault directory')
 private.mkdir(mode=0o700,exist_ok=False)
 value=dict(version='frozen-heldout-v1',frozen_at=time.time(),program=program,program_sha256=digest(program),job_id=job_id,checkpoint_manifest=manifest,checkpoint_manifest_sha256=sha(folder.parent/'ARTIFACTS.json'),cases=cases,cases_sha256=digest(cases),protocol=protocol,training_seed_replication=False,scope='Frozen-model generalization only; not proof of switching/selective learning or independent-seed replication')
 records.seal(private/'FROZEN.json',value);os.chmod(private/'FROZEN.json',0o600)
 commitment={k:value[k] for k in ['version','frozen_at','program_sha256','job_id','checkpoint_manifest_sha256','cases_sha256','scope','training_seed_replication']}
 commitment['protocol_sha256']=digest(protocol);records.seal(root/'research_records/heldout_v1'/identity/'COMMITMENT.json',commitment)
 return commitment


def load(root,vault,identity):
 private=vault_path(root,vault,identity);value=records.unseal(private/'FROZEN.json');root=Path(root).resolve()
 commitment=records.unseal(root/'research_records/heldout_v1'/identity/'COMMITMENT.json')
 if digest(value['cases'])!=commitment['cases_sha256'] or digest(value['program'])!=commitment['program_sha256'] or digest(value['protocol'])!=commitment['protocol_sha256']:raise ValueError('Frozen heldout changed')
 folder=engine.artifacts(root,value['job_id'])
 if sha(folder.parent/'ARTIFACTS.json')!=commitment['checkpoint_manifest_sha256']:raise ValueError('Frozen checkpoint changed')
 return value


def evaluate(root,vault,identity,definition,store,deadline,*,cpu_seconds=30,wall_seconds=60):
 """Explicit caller only; existing worker restrictions and ledger admission apply."""
 root=Path(root).resolve();private=vault_path(root,vault,identity);value=load(root,vault,identity)
 row=store.db.execute('SELECT value FROM open_programs WHERE id=?',(value['program']['id'],)).fetchone()
 if row is None or digest(json.loads(row[0]))!=value['program_sha256']:raise ValueError('Registered frozen program changed')
 if deadline!=read(root/'START.json')['deadline']:raise ValueError('Original deadline must be preserved')
 if time.time()>=deadline:raise ValueError('Original deadline expired')
 attempt=private/'ATTEMPT.json'
 # Exclusive publication prevents concurrent evaluation/replay of this test.
 with attempt.open('x') as f:json.dump(dict(at=time.time(),cases_sha256=value['cases_sha256']),f)
 os.chmod(attempt,0o600)
 plan=dict(action='pilot',program=value['program']['id'],parent=value['job_id'],cpu_seconds=cpu_seconds,wall_seconds=wall_seconds,request={'inputs':[c['input'] for c in value['cases']]},reason='Frozen heldout inference',outcomes='Unreleased independent endpoint loss, no fitting')
 try:
  result=engine.run_job(root,definition,store,plan,deadline,mode='evaluate')
  if not result['passed']:raise ValueError('Heldout inference failed; no automatic retry')
  probabilities=read(engine.artifacts(root,result['job_id'])/'RETURN.json').get('probabilities',[])
  scores=score_predictions(probabilities,[c['label'] for c in value['cases']])
  report=dict(status='scored_private',evaluation_job=result['job_id'],scores=scores,commitment_sha256=sha(root/'research_records/heldout_v1'/identity/'COMMITMENT.json'),scope=value['scope'],training_seed_replication=False,full_behavioral_target_verified=False)
  records.seal(private/'RESULT.json',report);os.chmod(private/'RESULT.json',0o600);return dict(status='scored_private',evaluation_job=result['job_id'],feedback_withheld=True)
 except BaseException as error:
  records.seal(private/'FAILURE.json',dict(type=type(error).__name__,at=time.time(),retry=False));raise


def release(root,vault,identity):
 root=Path(root).resolve();state=read(root/'state.json')
 if state.get('status')!='completed' or not (root/'FINISHED.json').exists():raise ValueError('Withhold heldout feedback until study completion')
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  if db.execute("SELECT 1 FROM calls WHERE status!='reconciled'").fetchone() or db.execute("SELECT 1 FROM open_jobs WHERE status IN ('running','unknown')").fetchone():raise ValueError('Unresolved usage/work prevents release')
 private=vault_path(root,vault,identity);load(root,vault,identity);report=records.unseal(private/'RESULT.json')
 records.seal(root/'research_records/heldout_v1'/identity/'RELEASED.json',report);return report
