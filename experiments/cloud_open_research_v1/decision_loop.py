"""Hash-linked analyst -> independent critic -> PI handoff. No scientific scoring."""
from pathlib import Path
from research_search.common import read,sha
from . import records

VERSION='decision-loop-v1'
INSTRUCTIONS='''For every pending analysis report, independently check its exact question_id/report_sha256. Critic: assess controls, competing alternatives, coverage and whether the conclusion follows; missing evidence is not a negative effect. An unchanged report may reuse a prior hash-linked critic check supplied in prior_critic_check; inspect it and revise it if needed. PI: explicitly accept, revise_claim, request_analysis, schedule_experiment or defer each reviewed report, naming the reason, claim change, next action and remaining uncertainty. A schedule_experiment disposition is documentation: actual bounded plans are still required. A partial unresolved report is a valid handoff. Give a stable decision_key for the underlying decision; do not count restatements as new outcomes. Requested outcome labels are self-reports, not reviewed scientific yield. Reopening a question requires new evidence or an explicit defect/reanalysis_reason. No report hash or citation validates scientific reasoning.'''

def enabled(root):
 p=Path(root)/'definition.json'
 return p.exists() and read(p).get('decision_loop_version')==VERSION

def object_schema(properties):
 return dict(type='object',additionalProperties=False,required=list(properties),properties=properties)

STRING=dict(type='string')
CHECK=object_schema(dict(question_id=STRING,report_sha256=STRING,assessment=STRING,controls=STRING,alternatives=STRING,coverage=STRING,conclusion_follows=dict(type='string',enum=['yes','partly','no','unknown'])))
DISPOSITION=object_schema(dict(question_id=STRING,report_sha256=STRING,disposition=dict(type='string',enum=['accept','revise_claim','request_analysis','schedule_experiment','defer']),reason=STRING,claim_change=STRING,next_action=STRING,remaining_uncertainty=STRING,decision_key=STRING,outcome=dict(type='string',enum=['decision_resolved','uncertainty_narrowed','experiment_justified','no_demonstrated_progress','administrative'])))

def analyst_schema():
 import copy
 from .analysis_owner import SCHEMA
 s=copy.deepcopy(SCHEMA)
 for k in ['observations','interpretation','coverage']:s['properties'][k]=dict(type='string');s['required'].append(k)
 for k in ['competing_explanations','adverse_findings']:s['properties'][k]=dict(type='array',items=dict(type='string'));s['required'].append(k)
 return s

def _report(root,question):
 ref=question['reports'][-1];path=Path(root)/ref['source']
 if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()) or sha(path)!=ref['sha256']:raise ValueError('Analysis report identity changed')
 value=records.unseal(path)
 return dict(source=ref['source'],sha256=ref['sha256']),value

def packet(root):
 from .analysis_owner import base,read_question
 root=Path(root).resolve();reports=[];history=[];decisions=[];legacy_missing=[];prior_checks={}
 for path in sorted((root/'research_records/decision_loop_v1/rounds').glob('*.json'),key=lambda p:int(p.stem)):
  value=records.unseal(path);decisions.extend(value['accepted'])
  for check in value.get('validated_checks',[]):prior_checks[(check['question_id'],check['report_sha256'])]=check
  history.append(dict(source=str(path.relative_to(root)),sha256=sha(path),round=value['round'],accepted_count=len(value['accepted']),issues=value['issues']))
 acknowledged={(a['question_id'],a['report_sha256']) for a in decisions}
 for ptr in sorted(base(root).glob('*/CURRENT.json')):
  q=read_question(root,ptr.parent.name)
  if not q.get('reports'):
   legacy_missing.append(dict(question_id=q['id'],reason='No saved analyst report available'));continue
  if q['status']!='concluded' and not q.get('handoff'):continue
  ref,report=_report(root,q)
  if (q['id'],ref['sha256']) in acknowledged:continue
  reports.append(dict(prior_critic_check=prior_checks.get((q['id'],ref['sha256'])),question_id=q['id'],question=q['question'],question_record=q.get('question_record'),report=ref,
      analyst_reply=report['reply'],unverified_evidence_ids=report.get('unverified_evidence_ids',[]),
      evidence_index=[{k:e[k] for k in ['id','source_identity','content_identity','retained_source','retained_sha256','result_source','result_sha256','error','repeat_of'] if k in e} for e in q['evidence']],
      initial_evidence_identity=q['evidence_identity'],status=q['status'],handoff=q.get('handoff')))
 return dict(version=VERSION,pending=reports,decisions=decisions,history=history,unavailable_reports=legacy_missing,instructions=INSTRUCTIONS,
     scientific_yield='unreviewed',notice='Actual saved handoffs only; reported outcomes are workflow proxies, not scientific confirmation or efficiency adjudications.')

def record(root,number,critique,decision,context=None):
 import jsonschema
 offered=(context or packet(root))['pending'];expected={(p['question_id'],p['report']['sha256']) for p in offered}
 checks={(p['question_id'],p['report']['sha256']):p['prior_critic_check'] for p in offered if p.get('prior_critic_check')};accepted=[];issues=[];seen=set();seen_checks=set()
 for check in critique.get('analysis_checks',[]):
  try:
   jsonschema.validate(check,CHECK);key=(check['question_id'],check['report_sha256'])
   if key not in expected or key in seen_checks:raise ValueError('Unknown/stale or duplicate critic report')
   seen_checks.add(key);checks[key]=check
  except (jsonschema.ValidationError,ValueError) as e:issues.append(dict(stage='critic',reason=str(e),entry=check))
 for item in decision.get('analysis_dispositions',[]):
  try:
   jsonschema.validate(item,DISPOSITION);key=(item['question_id'],item['report_sha256'])
   if key not in expected or key in seen:raise ValueError('Unknown/stale or duplicate PI report')
   seen.add(key)
   if key not in checks:raise ValueError('No matching independent critic check')
   if not all(item[k].strip() for k in ['reason','next_action','decision_key']):raise ValueError('Reason, next action and decision key required')
   accepted.append(dict(question_id=key[0],report_sha256=key[1],critic=checks[key],pi=item,round=number))
  except (jsonschema.ValidationError,ValueError) as e:issues.append(dict(stage='pi',reason=str(e),entry=item))
 missing=expected-{(a['question_id'],a['report_sha256']) for a in accepted}
 issues.extend(dict(stage='handoff',question_id=q,report_sha256=h,reason='Pending explicit reviewed PI disposition') for q,h in sorted(missing))
 value=dict(version=VERSION,round=number,offered=offered,critique=critique,decision=decision,validated_checks=list(checks.values()),accepted=accepted,issues=issues,
     authority='Saved agent judgments; identity checks only. No automatic scientific verdict, reward, extra call or dispatch gate.')
 records.seal(Path(root)/'research_records/decision_loop_v1/rounds'/(str(number)+'.json'),value)
 return value

def workflow(root):
 if not enabled(root):return dict(enabled=False,pending_reports=None,reviewed_PI_dispositions=None,scientific_yield=None,notice='Decision loop not deployed in this run; no historical handoff compliance inferred.')
 p=packet(root);decisions=p['decisions'];keys={a['pi']['decision_key'] for a in decisions}
 return dict(enabled=True,pending_reports=len(p['pending']),reviewed_PI_dispositions=len(decisions),distinct_reported_decision_keys=len(keys),
     repeated_reported_decision_keys=len(decisions)-len(keys),stagnation_handoffs=sum(bool(x.get('handoff')) for x in p['pending']),
     scientific_yield=None,notice='Descriptive workflow counts. Named evidence-linked adjudications and complete usage denominator are separately required for scientific efficiency.')
