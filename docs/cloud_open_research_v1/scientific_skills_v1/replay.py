"""Offline integration smoke test; no model/provider/numerical dispatch.

Run from repo root with --out a fresh directory outside scientific runs.
Saved fixtures are for engineering validation only, never pilot investigator notes.
"""
import argparse,json,time
from pathlib import Path
from research_search.common import read,write,sha
from experiments.cloud_open_research_v1.tasks import human_task
from experiments.cloud_open_research_v1.prompt_transport import assemble
from experiments.cloud_open_research_v1 import records,scientific_skills as skills
from experiments.lab_tools_v1.question_benchmark import replay


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
 out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
 began=time.process_time();bundle=Path('benchmarks/question_fidelity_v1').resolve()
 # Hash only named non-private scientific records, never open their contents.
 historical=Path('/workspace/work/srn-scaffolding-ab-24h-v2')
 paths=[historical/arm/name for arm in ['framing','catalogue'] for name in ['data/campaign.sqlite','definition.json','START.json','TASK.json']]
 before={str(p):sha(p) for p in paths if p.is_file()}
 computed=replay(bundle,out/'saved-evidence')
 t=human_task(scaffolding=True);run=out/'role-inputs';run.mkdir();ref=t.save(run)
 write(run/'definition.json',dict(task_manifest=ref))
 inputs=[]
 for n in [46,47]:
  saved=read(bundle/f'pi-round{n}.json')
  context=dict(saved_PI_reply=saved,engineering_replay='Historical non-private reply, not a new agent judgment or future pilot note',decision_loop=dict(pending=[],outstanding_actions=[],research_direction_history=[dict(plans=[dict(action='analyze')]),dict(plans=[dict(action='analyze')])]))
  prompt=assemble(run,f'saved-pi-{n}',t,'open_pi',context,[])
  (out/f'pi-{n}-prompt.txt').write_text(prompt)
  audit=records.unseal(run/'research_records/prompt_transport_v1'/f'saved-pi-{n}-ORGANIZATION.json')
  assert 'successive_analysis_followups' in audit['scientific_skills']['guidance']['reflection']['triggers']
  assert prompt.count(t.patterns)==1
  assert audit['scientific_skills']['guidance']['reflection']['objective_sha256']==skills.digest(dict(objective=t.patterns,criteria=t.interface))
  inputs.append(dict(saved_reply_sha256=sha(bundle/f'pi-round{n}.json'),prompt_sha256=sha(out/f'pi-{n}-prompt.txt'),characters=len(prompt),skills=[x['name'] for x in audit['scientific_skills']['presented']]))
 after={str(p):sha(p) for p in paths if p.is_file()}
 assert before==after
 result=dict(version=skills.VERSION,skill_set=skills.identity(t.scientific_skills),saved_inputs=inputs,
     saved_evidence_replay=sha(out/'saved-evidence/REPLAY.json'),adverse_cases=computed['adverse_cases'],
     historical_hashes_before=before,historical_hashes_after=after,historical_files_unchanged=True,
     provider_calls=0,numerical_jobs=0,replay_process_CPU_seconds=time.process_time()-began,
     limits='Saved-data arithmetic, exact input retention and scripted routing only. No live scientific reasoning or benefit measured; replay CPU excludes pytest and other preparation.')
 write(out/'REPLAY.json',result,True)
 print(json.dumps(dict(out=str(out),provider_calls=0,numerical_jobs=0,historical_files_unchanged=True,skill_set_sha256=result['skill_set']['sha256'])))


if __name__=='__main__':main()
