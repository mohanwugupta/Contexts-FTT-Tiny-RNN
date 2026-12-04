"""Shared optional prompts and conservative stagnation signals. No executor."""
import argparse,json,hashlib
from collections import Counter
from pathlib import Path

VERSION='srn-scaffolding-ab-v1'
SHARED="""COMPUTATIONAL MECHANISMS FRAME. Think of the network as a dynamical learning system. Different interventions can affect the same computational property; a single intervention can affect several properties. Propose competing explanations at the level of computation, dynamics and representations. Connect each intervention to a predicted intermediate measurement and to the unchanged behavioral target. Choose experiments that distinguish explanations, retain negative results and distinguish lack of evidence from disconfirmation. You may use any method permitted by the shared task and execution policy, not only examples in a prompt. Do not treat mechanism counts or novelty as rewards. Maintain cumulative uncertainty and decisions using the existing research_log, decision_question and experiment_assessments. An informative null can advance science. Do not infer independent representations from endpoint learning or absolute boundary changes alone."""
REVIEW="""STAGNATION REVIEW (advisory, no dispatch gate). First classify whether the obstacle is missing/unread evidence, invalid execution, or scientific uncertainty. For an access problem, identify the exact missing measurements and use saved-data retrieval/repair without inventing conclusions or repeating training by default. For a scientific impasse, summarize supported/contradicted/unresolved accounts, reconsider a neglected assumption or a genuinely different account, and review relevant primary literature, including neighboring fields. State what conceptual connection each source contributes, its model-class/task limitations, and what would falsify the proposed connection. Keep citations and inspected excerpts/claims in the existing prospective research_log; record later interpretation through experiment_assessments. Propose the cheapest discriminating next test and decisions for supported, contradicted and inconclusive outcomes. A justified decision to continue is allowed. If literature access is unavailable, say so and record retrieval needs; never invent sources or imply a search occurred. This is not a requirement to change hypotheses every few rounds and does not modify scientific acceptance criteria or resources."""
POLICY=dict(window_rounds=4,repeated_question_rounds=3,cooldown_rounds=4,advisory_only=True)
PERMISSIONS='Same pinned minimal-SRN task, evaluator, execution policy and owner resource limits in both conditions. Catalogue entries are not permissions.'

def payload(arm):
 if arm not in ('catalogue','framing'):raise ValueError('Unknown scaffolding arm')
 return dict(version=VERSION,arm=arm,shared=SHARED,review_policy=POLICY,review_instructions=REVIEW,permissions=PERMISSIONS,catalogue=(Path(__file__).with_name('catalogue.md').read_text() if arm=='catalogue' else None))

def request(plan):
 value=plan.get('request',{})
 try:
  if 'request_json' in plan:value=json.loads(plan['request_json'])
 except (ValueError,TypeError):return {}
 return value if isinstance(value,dict) else {}

def review(history,*,last_review_round=None):
 # Repeated polling and repeated rows never create additional decision rounds.
 rounds={h['round']:h for h in history if type(h.get('round')) is int}
 ordered=[rounds[n] for n in sorted(rounds)]
 base=dict(version=VERSION,due=False,advisory_only=True,block_dispatch=False,scientific_verdict='unassessed',signals=[],review_kind=None,policy=POLICY,instructions=REVIEW)
 if not ordered:return base
 current=ordered[-1]['round'];base['through_round']=current
 if last_review_round is not None and current-last_review_round<POLICY['cooldown_rounds']:return base
 window=ordered[-POLICY['window_rounds']:];counts=Counter();new_measurement=False;access=False;explicit=False
 for h in window:
  keys=set()
  for p in h.get('plans',[]):
   req=request(p);question=req.get('decision_question',{});question=question if isinstance(question,dict) else {}
   text=question.get('uncertainty') or p.get('reason','')
   if text:keys.add(' '.join(str(text).lower().split()))
   explicit=explicit or bool(question.get('review_requested'))
  counts.update(keys)
  access=access or bool(h.get('errors'))
  for r in h.get('results',[]):
   # Host-recorded artifacts/reviews are new evidence, not necessarily scientific progress.
   new_measurement=new_measurement or bool(r.get('artifact_files') or r.get('review')) and r.get('status') not in ('failed','blocked')
   access=access or bool(r.get('error'))
 signals=[]
 if counts and max(counts.values())>=POLICY['repeated_question_rounds']:signals.append('repeated_question')
 if len(window)>=POLICY['window_rounds'] and not new_measurement:signals.append('no_new_measurement_or_review_in_window')
 if explicit:signals.append('agent_requested_review')
 base['signals']=signals;base['due']=bool(signals)
 if base['due']:base['review_kind']='access_and_execution_first' if access else 'hypothesis_and_literature'
 base['evidence_note']='Signals indicate a reason to review, not scientific failure. New files are not proof of information gain; assess substantive progress in the existing role turn.'
 return base

def context(definition,history):
 config=definition.get('research_scaffolding')
 if not isinstance(config,dict) or config.get('version')!=VERSION:return None
 p=payload(config['arm'])
 # A previous role can record a review in its normal decision_question, no extra call/schema.
 done=[]
 for h in history:
  if any(request(x).get('decision_question',{}).get('review_completed') is True for x in h.get('plans',[]) if isinstance(request(x).get('decision_question',{}),dict)):done.append(h['round'])
 p['stagnation_review']=review(history,last_review_round=max(done) if done else None)
 return p

def neutralize(prompt,context):
 """Remove the previous preferred mechanism only in explicitly opted-in arms."""
 if not context.get('research_scaffolding'):return prompt
 return prompt.replace('Investigate contextual encoding/presentation mechanisms within a minimal shared SRN;', 'Investigate competing computational explanations within a minimal shared SRN;')


def prepare(destination):
 dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
 (dest/'agent_packets').mkdir()
 hashes={}
 for arm in ('catalogue','framing'):
  text=json.dumps(payload(arm),indent=2)+'\n'
  (dest/'agent_packets'/(arm+'.json')).write_text(text);hashes[arm]=hashlib.sha256(text.encode()).hexdigest()
 study=dict(version=VERSION,launched=False,resource_allocation=None,experimental_unit='independent_lab_run',recommended_initial_pairs=3,confirmation='Pilot; no claim of population-level scaffold benefit from one pair.',packet_sha256=hashes,definition_overrides={a:dict(research_scaffolding=dict(version=VERSION,arm=a)) for a in hashes},policy='No launcher. Overrides apply only to a separately authorized fresh definition; never mutate an old run. All other arm inputs and permissions must match.')
 (dest/'STUDY.json').write_text(json.dumps(study,indent=2)+'\n')
 return study

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',required=True);a=p.parse_args();print(json.dumps(prepare(a.prepare),indent=2))
if __name__=='__main__':main()
