"""Small source-linked context and descriptive efficiency; no scientific grading."""
import json,time
from pathlib import Path
from research_search.common import read,write


def brief(history,max_chars=7000):
 findings=[];seen=set();recent_jobs=[]
 for entry in reversed(history):
  for result in reversed(entry.get('results',[])):
   if result.get('job_id') and result['job_id'] not in seen:
    seen.add(result['job_id']);recent_jobs.append({k:result[k] for k in ['job_id','program','mode','passed','status','error'] if k in result})
   if result.get('action')!='analyze':continue
   identity=result.get('evidence_id') or (entry.get('round'),str(result.get('review')))
   if identity in seen:continue
   seen.add(identity);review=result.get('review',{})
   findings.append(dict(source='open_rounds/%s/RESULT.json'%entry.get('round'),evidence_id=result.get('evidence_id'),evidence_sha256=result.get('evidence_sha256'),evidence_complete=result.get('evidence_complete'),assessment=str(review.get('assessment',''))[:1200],uncertainties=str(review.get('uncertainties',''))[:450],suggested_next_test=str(review.get('next_test',''))[:650],status='saved model interpretation; check whether later evidence supersedes it'))
   if len(findings)>=8:break
  if len(findings)>=8:break
 while findings and len(json.dumps(findings))>max_chars:findings.pop()
 return dict(version='evidence-brief-v1',findings=findings,recent_execution_ids=recent_jobs[:8],scientific_success=None,notice='Evidence coverage and model interpretations are retained separately from verified outcomes. Suggested tests may already be resolved. Use review_memory identities for retrieval; no need to repeat unchanged reviews.')


def metrics(store,history,root=None):
 kinds=dict(training=0,diagnostic=0,evaluation=0,unknown=0);failed=0
 for row in store.db.execute('SELECT mode,status,result,request FROM open_jobs'):
  if row['status']=='failed':failed+=1
  if row['status']!='completed':continue
  result=json.loads(row['result'] or '{}');claims=result.get('untrusted_claims') or {};updates=result.get('optimizer_updates')
  if updates is None:updates=claims.get('optimizer_updates',claims.get('completed_optimizer_updates'))
  kind='evaluation' if row['mode']=='evaluate' else 'training' if isinstance(updates,(int,float)) and updates>0 else 'diagnostic' if updates==0 else 'unknown'
  kinds[kind]+=1
 row=store.db.execute("SELECT count(*) AS n,coalesce(sum(total),0) AS tokens FROM calls WHERE status='reconciled'").fetchone()
 pending=store.db.execute("SELECT count(*) FROM calls WHERE status!='reconciled'").fetchone()[0]
 reviews=[x for e in history for x in e.get('results',[]) if x.get('action')=='analyze'];reused=sum(bool(x.get('review_reused')) for x in reviews)
 validation=[]
 if root is not None:
  validation=[read(p) for p in (Path(root)/'open_rounds').glob('*/REVISION_VALIDATION_*.json')]
 first=store.db.execute("SELECT min(at) FROM events WHERE kind='open_job_finished' AND json_extract(data,'$.passed')=1").fetchone()[0]
 count=sum(kinds.values())-kinds['evaluation'];started=store.get('started')
 return dict(version='research-efficiency-v1',at=time.time(),completed_by_kind=kinds,classification_basis='Reported update counts, not independent verification; unavailable counts stay unknown. Evaluations identified by host mode.',failed_jobs=failed,reconciled_agent_calls=row['n'],reconciled_agent_tokens=row['tokens'],active_or_unresolved_calls=pending,reused_reviews=reused,new_reviews=len(reviews)-reused,review_reuse_fraction=reused/len(reviews) if reviews else None,static_validation_attempts=len(validation),static_validation_failures=sum(not x['passed'] for x in validation),repair_attempts=sum(x.get('attempt')==1 for x in validation),seconds_to_first_completed_execution=first-started if first is not None and started is not None else None,agent_tokens_per_completed_non_evaluation_job=row['tokens']/count if count else None,scientifically_informative_jobs=None,interpretation='Operational counts include exploratory diagnostics; no automatic informative-test label, success threshold, reward or experiment-count target.')


def save(root,store,history,number):
 """Append immutable samples; the rolling pointer is a convenience, not authority."""
 root=Path(root);path=root/'open_rounds'/str(number)/'EFFICIENCY.json'
 if path.exists():value=read(path)
 else:
  value=metrics(store,history,root);write(path,value,True)
 write(root/'RESEARCH_EFFICIENCY.json',dict(round=number,source=str(path.relative_to(root)),**value))
 return value

GUIDANCE='''EVIDENCE THROUGHPUT: Use the source-linked evidence_brief and cached review_memory to decide from existing evidence. Before another analyze plan, name the unanswered question, explain which decision the answer changes, and provide reanalysis_reason when revisiting unchanged evidence. This is guidance, not a rejection gate; consequential claims and missing evidence still warrant criticism. Prefer the cheapest test distinguishing competing explanations; specify predictions and inconclusive outcomes prospectively. Use up to four existing worker slots for genuinely independent controls, seeds or hypotheses once the implementation is ready; do not fill slots with dependent jobs or artificial duplicates. Keep the critic focused on new results and consequential uncertainties. Develop patches receive static syntax/base/anchor/interface checks and at most one metered repair with exact errors before returning to PI; this does not prove runtime validity. Runtime checks remain inside restricted numerical execution. Efficiency statistics are descriptive; do not optimize experiment count or claim that more jobs alone mean more science. Do not change the owner target, evaluator, scientific scope, quota or deadline.'''
