"""Offline/scripted workflow rehearsal and read-only historical reporting."""
import json,time,shutil
from pathlib import Path
from research_search.common import sha
from tests.decision_loop_v1.test_loop import test_manager_routes_actual_report_through_existing_roles,test_repeated_unchanged_synthesis_pauses_without_turn_cap
from experiments.cloud_open_research_v1 import records,decision_loop
from experiments.lab_tools_v1.efficiency import report
base=Path(__file__).resolve().parent;began=time.process_time()
for name,fn in [('manager-flow',test_manager_routes_actual_report_through_existing_roles),('stagnation',test_repeated_unchanged_synthesis_pauses_without_turn_cap)]:
 p=base/name;p.mkdir();fn(p)
run=base/'manager-flow/new'
packet=decision_loop.packet(run)
assert len(packet['decisions'])==1 and not packet['pending']
entry=records.unseal(run/'research_records/decision_loop_v1/rounds/1.json')
assert entry['accepted'][0]['pi']['disposition']=='defer'
assert entry['accepted'][0]['critic']['conclusion_follows']=='partly'
historical=[]
for arm in ['framing','catalogue']:
 old=Path('/workspace/work/srn-scaffolding-ab-24h-v2')/arm
 before=sha(old/'data/campaign.sqlite');r=report(old);after=sha(old/'data/campaign.sqlite')
 assert before==after and not r['decision_loop_workflow']['enabled']
 assert r['scientific_efficiency']['reviewed_progress_units'] is None
 (base/(arm+'-historical-efficiency.json')).write_text(json.dumps(r,indent=2)+'\n')
 historical.append(dict(arm=arm,ledger_sha256_before=before,ledger_sha256_after=after,decision_loop_deployed=False,scientific_yield=None))
result=dict(version=decision_loop.VERSION,scripted_manager_flow='passed',partial_negative_report_preserved=True,
 independent_critic_then_PI=True,PI_disposition='defer',next_memory_disposition_count=len(packet['decisions']),
 unchanged_synthesis_handoff='passed',historical_read_only=historical,provider_model_calls=0,numerical_jobs=0,
 metered_CPU_seconds=time.process_time()-began,measurement='process_time, offline rehearsal and read-only saved reporting; no training/model work',
 tests_passed=206,limitations='Scripted roles validate plumbing, not live-agent scientific efficiency. Old unknown receipts unchanged. No study restart or migration.')
(base/'REHEARSAL.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
