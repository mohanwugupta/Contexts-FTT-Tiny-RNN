"""Fresh human-task cohort; resource clocks/accounting inherited explicitly."""
import argparse,contextlib,sqlite3,time,shutil
from pathlib import Path
from research_search.common import read,write,sha
from experiments.srn_behavior_discovery_v2 import baseline24 as baseline
from experiments.cloud_development_search_v1.percentage_budget import open_usage_store
from experiments.cloud_open_research_v1 import records
from experiments.cloud_open_research_v1.decision_support import GUIDANCE as DECISION_GUIDANCE
from . import protocol as task


@contextlib.contextmanager
def task_configuration():
 saved={k:getattr(baseline,k) for k in ['PATTERNS','INTERFACE','GUIDANCE','TASKS','cases']}
 try:
  baseline.PATTERNS=task.PATTERNS;baseline.INTERFACE=task.INTERFACE+'\n'+task.CONTRACT;baseline.cases=task.cases
  baseline.GUIDANCE=baseline.GUIDANCE.replace('This is a full fresh baseline, not a two-loop pilot.','This is a fresh human-task-matched cohort under the inherited resource window.')+'\n'+DECISION_GUIDANCE
  baseline.TASKS=dict(baseline.TASKS,open_learning='Independently consider learning dynamics and competing context mechanisms under the fixed human schedule.')
  yield
 finally:
  for k,v in saved.items():setattr(baseline,k,v)


def prepare(root,previous,backup_repository,*,runtime_path=baseline.RUNTIME):
 root=Path(root).resolve();previous=Path(previous).resolve();finish=read(previous/'FINISHED.json');start=read(previous/'START.json');now=time.time()
 if finish['status']!='completed' or read(previous/'state.json')['status']!='completed':raise ValueError('Previous cohort must finish gracefully')
 if now>=start['deadline']:raise ValueError('Original admission deadline expired')
 with sqlite3.connect((previous/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  if db.execute("SELECT 1 FROM calls WHERE status!='reconciled'").fetchone() or db.execute("SELECT 1 FROM open_jobs WHERE status IN ('running','unknown')").fetchone():raise ValueError('Unresolved prior work/usage')
  if db.execute("SELECT 1 FROM cpu WHERE status!='reconciled' AND id!='inherited_unknown_preflight_CPU'").fetchone():raise ValueError('Unresolved prior CPU')
  actual=db.execute("SELECT coalesce(sum(actual),0) FROM cpu WHERE status='reconciled'").fetchone()[0]
 from experiments.cloud_open_research_v1.tasks import human_task
 d=baseline.prepare(root,checkpoint_path=previous/'FINISHED.json',runtime_path=runtime_path,backup_repository=backup_repository,task=human_task())
 p=task.protocol();write(root/'HUMAN_PROTOCOL.json',p,True)
 d.update(baseline_version='srn-human-matched-v1',resource_window_started_at=start['started_at'],admission_deadline=start['deadline'],human_protocol_file='HUMAN_PROTOCOL.json',human_protocol_sha256=sha(root/'HUMAN_PROTOCOL.json'),evaluation_version='human-task-endpoint-development-v1',evaluation_contract='Identical four-symbol next-token targets in A/B/NoContext. Endpoint CE is a proxy; primary human boundary/learning curves are separately recomputed from complete human_sequence_trace.json. Not a quantitative RT fit.',confirmation_authorized=False)
 d['human_task_source_hashes']={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
 d['durable_backup']['branch']='srn-human-matched-archive-v1';write(root/'definition.json',d)
 write(root/'AUTHORIZATION.json',dict(prepared_at=now,user_instruction='Close current replication and restart with human-matched fixes',scope='new scientific cohort, same resource window and cumulative accounting',prior_finish_sha256=sha(previous/'FINISHED.json'),deadline=start['deadline'],weekly_ceiling=50,dispatch_stop=48,inherited_allowance=finish['weekly_allowance'],inherited_actual_CPU_seconds=actual,inherited_unknown_preflight_CPU_seconds=80))
 write(root/'BASELINE_PROTOCOL.json',dict(version='srn-human-matched-v1',scientific_prompt=task.PATTERNS,operational_contract=task.INTERFACE+'\n'+task.CONTRACT,task=p,paper_recipe_supplied=False,previous_scientific_outcomes_supplied=False,RT_fit=False,resource_window_inherited=True,deadline=start['deadline'],familiarization='Analogue/omission declared; no motor RT equivalence assumed'))
 records.seal(root/'research_records/cohort_lineage/INHERITED_RESOURCES.json',dict(previous_run=str(previous),finish_sha256=sha(previous/'FINISHED.json'),start_sha256=sha(previous/'START.json'),previous_usage=finish['usage'],allowance=finish['weekly_allowance'],deadline=start['deadline'],actual_CPU_carried=actual,unresolved_preflight_CPU_carried=80,old_trials_not_reconstructed=True))
 store=open_usage_store(root/'data',d)
 try:
  store.set('definition',d)
  if actual>0:store.reserve_cpu('prior_cohort_reconciled_CPU',actual);store.reconcile_cpu('prior_cohort_reconciled_CPU',actual)
 finally:store.close()
 sources=root/'research_records/protocol_source';sources.mkdir(parents=True)
 for path in Path(__file__).parent.glob('*.py'):shutil.copyfile(path,sources/path.name)
 return d


def run(root):
 d=read(Path(root)/'definition.json')
 for name,expected in d['human_task_source_hashes'].items():
  if sha(Path(__file__).parent/name)!=expected:raise ValueError('Pinned human-task source changed')
 from experiments.cloud_open_research_v1.tasks import human_task
 return baseline.run(root,task=human_task())

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--out',required=True);p.add_argument('--previous');p.add_argument('--backup');a=p.parse_args()
 if a.action=='prepare':prepare(a.out,a.previous,a.backup)
 else:run(a.out)
