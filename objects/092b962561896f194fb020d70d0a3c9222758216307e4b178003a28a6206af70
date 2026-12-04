"""Soft decision context over saved work; never dispatches or rejects plans."""
import json

def summarize(history):
 since=0;followups=[];seen=set();counts={};known_jobs=set();new_rounds=[]
 for entry in history:
  fresh=False
  for plan in entry.get('plans',[]):counts[plan.get('action','unknown')]=counts.get(plan.get('action','unknown'),0)+1
  for result in entry.get('results',[]):
   job=result.get('job_id')
   if job and result.get('mode')!='evaluate' and job not in known_jobs and not result.get('reused'):fresh=True
   if job:known_jobs.add(job)
  new_rounds.append(fresh)
 for fresh in reversed(new_rounds):
  if fresh:break
  since+=1
 for entry in reversed(history):
  for result in entry.get('results',[]):
   texts=[result.get('review',{}).get('next_test','')]+result.get('deferred_work',[])
   for text in texts:
    if not text or text in seen:continue
    seen.add(text);followups.append(dict(round=entry.get('round'),program=result.get('program'),evidence_id=result.get('evidence_id'),proposal=text[:1200],status='suggested; relevance/completion must be checked against later evidence'))
    if len(followups)>=6:break
   if len(followups)>=6:break
  if len(followups)>=6:break
 return dict(version='empirical-flow-v1',rounds_since_new_execution=since,plan_action_counts=counts,
  unique_numerical_execution_ids=len(known_jobs),followups=followups,force_execution=False,
  advisories=['Several coordination rounds have produced no new numerical execution. Consider a bounded discriminating pilot, a coherent assay implementation, or another productive branch; explain what an additional review would change. This is advice, not a dispatch requirement.'] if since>=3 else [],
  interpretation='Numerical executions include diagnostics, not necessarily training or independent experiments. Counts are operational context, never a scientific success metric.')

GUIDANCE='''EMPIRICAL DECISION FLOW
Connect each important uncertainty to the next discriminating observation. Compare the expected information and total coordination cost of another review, a bounded pilot, and a coherent assay implementation. Proceed when evidence is sufficient for a useful exploratory test; unresolved confirmation questions need not block exploration. A critic should recommend the concrete next action and the result that would change the decision, without requiring every uncertainty be resolved first. Give a scientific or execution reason if another review is still preferable. Soft no-execution advisories never force training or change budgets, actions, acceptance rules or stopping safeguards.
For a source audit, request source_symbols=['run', 'relevant_helper'] with include_helpers=true to receive a bounded coherent bundle and explicit coverage. source_limit/source_offset for legacy pages are CHARACTERS, not lines; avoid tiny pages unless intentional. Review packets include actual saved job request, parent, filenames and available evaluation identity; do not guess artifact names. Reuse resolved conclusions and the supplied followups, verifying whether later evidence supersedes them. State what a review resolved and what decision follows rather than repeatedly auditing the same issue.
When behavioral measurement is missing, specify one coherent auxiliary pilot protocol: named loss metrics, before/after timing, active versus inactive context, matched seeds/inputs and comparison arms; for switching, specify switched versus repeated-context controls and hidden-state/reset policy; for transfer, probe C/NoContext/Mixed at defined training checkpoints without training those probes. These are design prompts, not a fixed assay, new thresholds or a claim that code implements them. Define needed details prospectively in request/notes, then implement/test the smallest runnable version. Mark missing measurements unassessed. Interpret a pilot narrowly and retain negative results. Use independent worker slots where informative, without manufacturing duplicates to increase counts.
Develop requests may implement a complete small measurement or experimental feature, including a needed diagnostic or switching control. A request is not automatically redirected into a correctness-only audit. Keep one coherent runnable change per revision, retain code/checkpoints and leave unrelated work deferred. Preserve linear-activation scope and the owner loss-based target. No model architecture, optimizer, data or evaluator is changed by this guidance itself.
'''
