"""Hash-linked analyst -> independent critic -> PI handoff. No scientific scoring."""
from pathlib import Path
from research_search.common import read,sha
from . import records
from .contract import digest

VERSION='decision-loop-v1'
INSTRUCTIONS='''When report_handle is required by the supplied schema, select the exact offered handle; the host binds question/report/comparison identities. Never invent a handle or supply another report's judgment. For legacy identity schemas, copy each pending report's citation fields verbatim into the check/disposition; do not derive them from content hashes or evidence IDs. Independently check that exact question_id/report_sha256. Critic: assess controls, competing alternatives, coverage and whether the conclusion follows; missing evidence is not a negative effect. An unchanged report may reuse a prior hash-linked critic check supplied in prior_critic_check; inspect it and revise it if needed. PI: explicitly accept, revise_claim, request_analysis, schedule_experiment or defer each reviewed report, naming the reason, claim change, next action and remaining uncertainty. A schedule_experiment disposition is documentation: actual bounded plans are still required. A partial unresolved report is a valid handoff. Give a stable decision_key for the underlying decision; do not count restatements as new outcomes. Requested outcome labels are self-reports, not reviewed scientific yield. Reopening a question requires new evidence or an explicit defect/reanalysis_reason. No report hash or citation validates scientific reasoning. When a comparison contract is supplied, echo its comparison_sha256; the analyst uses answered_comparison_sha256. Preserve what varies, what stays fixed, windows and expected cells. For request_analysis/schedule_experiment link followup_plan_indices to actual plans. Outstanding actions remain pending after acknowledgement or execution. Resolve only using a later answering report, accept/revise_claim and explicit resolves_action_ids. Missing plans and failed work are not resolution.'''

def enabled(root):
 p=Path(root)/'definition.json'
 return p.exists() and read(p).get('decision_loop_version')==VERSION

def object_schema(properties):
 return dict(type='object',additionalProperties=False,required=list(properties),properties=properties)

STRING=dict(type='string')
CHECK=object_schema(dict(question_id=STRING,report_sha256=STRING,assessment=STRING,controls=STRING,alternatives=STRING,coverage=STRING,conclusion_follows=dict(type='string',enum=['yes','partly','no','unknown'])))
DISPOSITION=object_schema(dict(question_id=STRING,report_sha256=STRING,disposition=dict(type='string',enum=['accept','revise_claim','request_analysis','schedule_experiment','defer']),reason=STRING,claim_change=STRING,next_action=STRING,remaining_uncertainty=STRING,decision_key=STRING,outcome=dict(type='string',enum=['decision_resolved','uncertainty_narrowed','experiment_justified','no_demonstrated_progress','administrative'])))

def schemas(fidelity=False):
 import copy
 check=copy.deepcopy(CHECK);disposition=copy.deepcopy(DISPOSITION)
 if fidelity:
  for schema in [check,disposition]:schema['properties']['comparison_sha256']=dict(type='string');schema['required'].append('comparison_sha256')
  for key,items in [('followup_plan_indices',dict(type='integer',minimum=0)),('resolves_action_ids',dict(type='string'))]:
   disposition['properties'][key]=dict(type='array',items=items);disposition['required'].append(key)
 return check,disposition

def bound_schema(schema,pending):
 import copy
 value=copy.deepcopy(schema)
 for key in ['question_id','report_sha256','comparison_sha256']:
  value['properties'].pop(key,None)
  value['required']=[k for k in value['required'] if k!=key]
 value['properties']['report_handle']=dict(type='string',enum=[p['report_handle'] for p in pending] or ['__no_pending_reports__'])
 value['required'].append('report_handle')
 return value


def bind(value,pending):
 if 'report_handle' not in value:return value # Legacy saved responses remain readable.
 matches=[p for p in pending if p.get('report_handle')==value['report_handle']]
 if len(matches)!=1:raise ValueError('Unknown/stale report handle')
 packet=matches[0];bound=dict(value);bound.pop('report_handle')
 identities=dict(question_id=packet['question_id'],report_sha256=packet['report']['sha256'])
 if 'comparison_sha256' in packet:identities['comparison_sha256']=packet['comparison_sha256']
 for key,expected in identities.items():
  if key in bound and bound[key]!=expected:raise ValueError('Report handle conflicts with supplied identity')
  bound[key]=expected
 # Legacy checks have no comparison field; accept explicit binding only in fidelity schemas.
 return bound


def analyst_schema(fidelity=False,evidence_ids=None):
 import copy
 from .analysis_owner import SCHEMA
 s=copy.deepcopy(SCHEMA)
 if evidence_ids is not None:
  s['properties']['claims']['items']['properties']['evidence_ids']['items']=dict(type='string',enum=sorted(set(evidence_ids)) or ['__no_evidence__'])
 for k in ['observations','interpretation','coverage']:s['properties'][k]=dict(type='string');s['required'].append(k)
 for k in ['competing_explanations','adverse_findings']:s['properties'][k]=dict(type='array',items=dict(type='string'));s['required'].append(k)
 if fidelity:s['properties']['answered_comparison_sha256']=dict(type='string');s['required'].append('answered_comparison_sha256')
 return s

def _report(root,question):
 ref=question['reports'][-1];path=Path(root)/ref['source']
 if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()) or sha(path)!=ref['sha256']:raise ValueError('Analysis report identity changed')
 value=records.unseal(path)
 return dict(source=ref['source'],sha256=ref['sha256']),value

def packet(root):
 from .analysis_owner import base,read_question
 from .followup_actions import enabled as fidelity_enabled,outstanding
 root=Path(root).resolve();reports=[];history=[];decisions=[];legacy_missing=[];prior_checks={};direction_history=[]
 for path in sorted((root/'research_records/decision_loop_v1/rounds').glob('*.json'),key=lambda p:int(p.stem)):
  value=records.unseal(path);decisions.extend(value['accepted'])
  direction_history.append(dict(round=value['round'],reason=value['decision'].get('reason',''),plans=[{k:p[k] for k in ['action','program','parent','reason'] if k in p} for p in value['decision'].get('plans',[])],stop=value['decision'].get('stop'),source=str(path.relative_to(root)),sha256=sha(path)))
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
  from .analysis_state import view as operation_view
  citation=dict(question_id=q['id'],report_sha256=ref['sha256'],comparison_sha256=(q.get('question_record') or {}).get('comparison_sha256','unspecified'))
  reports.append(dict(analysis_state=report.get('analysis_state_snapshot') or operation_view(q),report_handle='report-'+digest(citation)[:20],citation=citation,prior_critic_check=prior_checks.get((q['id'],ref['sha256'])),question_id=q['id'],question=q['question'],question_record=q.get('question_record'),comparison_sha256=citation['comparison_sha256'],answered_comparison_sha256=report['reply'].get('answered_comparison_sha256'),answered_requested_comparison=report.get('answered_requested_comparison'),report=ref,
      analyst_reply=report['reply'],unverified_evidence_ids=report.get('unverified_evidence_ids',[]),
      evidence_index=[{k:e[k] for k in ['id','source_identity','content_identity','retained_source','retained_sha256','result_source','result_sha256','error','repeat_of'] if k in e} for e in q['evidence']],
      initial_evidence_identity=q['evidence_identity'],status=q['status'],handoff=q.get('handoff')))
 return dict(research_direction_history=direction_history[-3:],research_direction_records=len(direction_history),research_direction_coverage='Latest three direction decisions; complete immutable rounds referenced in history',outstanding_actions=outstanding(root) if fidelity_enabled(root) else [],version=VERSION,pending=reports,decisions=decisions,history=history,unavailable_reports=legacy_missing,instructions=INSTRUCTIONS,
     scientific_yield='unreviewed',notice='Actual saved handoffs only; reported outcomes are workflow proxies, not scientific confirmation or efficiency adjudications.')

def record(root,number,critique,decision,context=None):
 import jsonschema
 from .followup_actions import enabled as fidelity_enabled,note_dispositions
 fidelity=fidelity_enabled(root);check_schema,disposition_schema=schemas(fidelity)
 offered=(context or packet(root))['pending'];expected={(p['question_id'],p['report']['sha256']) for p in offered}
 checks={(p['question_id'],p['report']['sha256']):p['prior_critic_check'] for p in offered if p.get('prior_critic_check') and (not fidelity or p['prior_critic_check'].get('comparison_sha256')==p.get('comparison_sha256'))};accepted=[];issues=[];seen=set();seen_checks=set()
 for check in critique.get('analysis_checks',[]):
  try:
   check=bind(check,offered)
   if not fidelity:check.pop('comparison_sha256',None)
   jsonschema.validate(check,check_schema);key=(check['question_id'],check['report_sha256'])
   if key not in expected or key in seen_checks:raise ValueError('Unknown/stale or duplicate critic report')
   if fidelity and check['comparison_sha256']!=next(p['comparison_sha256'] for p in offered if p['question_id']==key[0]):raise ValueError('Critic answered a different comparison')
   seen_checks.add(key);checks[key]=check
  except (jsonschema.ValidationError,ValueError) as e:issues.append(dict(stage='critic',reason=str(e),entry=check))
 for item in decision.get('analysis_dispositions',[]):
  try:
   item=bind(item,offered)
   if not fidelity:item.pop('comparison_sha256',None)
   jsonschema.validate(item,disposition_schema);key=(item['question_id'],item['report_sha256'])
   if key not in expected or key in seen:raise ValueError('Unknown/stale or duplicate PI report')
   seen.add(key)
   if fidelity and item['comparison_sha256']!=next(p['comparison_sha256'] for p in offered if p['question_id']==key[0]):raise ValueError('PI answered a different comparison')
   if key not in checks:raise ValueError('No matching independent critic check')
   if not all(item[k].strip() for k in ['reason','next_action','decision_key']):raise ValueError('Reason, next action and decision key required')
   if fidelity:
    from .followup_actions import all_actions
    known_actions=all_actions(root);current=next(p for p in offered if p['question_id']==key[0])
    for aid in item['resolves_action_ids']:
     action=known_actions.get(aid)
     if action is None or action['status']=='resolved':raise ValueError('Unknown/already resolved action')
     if not current.get('answered_requested_comparison') or current.get('answered_comparison_sha256')!=current['comparison_sha256']:raise ValueError('Requested comparison was not answered by this report')
     lineage=[key[0]]+(current.get('question_record') or {}).get('predecessor_owner_ids',[])
     candidate_ids=[(t.get('result',{}).get('review') or {}).get('analysis_owner_id') for t in action['attempts']]
     if action['question_id'] not in lineage and key[0] not in candidate_ids:raise ValueError('Answering report is unrelated to requested action')
     from experiments.lab_tools_v1.comparisons import identity as comparison_identity
     if current['comparison_sha256']!=(comparison_identity(action.get('comparison')) or 'unspecified'):raise ValueError('Requested action comparison remains unanswered')
     if key[1]==action['report_sha256'] or item['disposition'] not in ['accept','revise_claim']:raise ValueError('Resolution requires a later answering report and explicit accepted/revised claim')
   accepted.append(dict(question_id=key[0],report_sha256=key[1],critic=checks[key],pi=item,round=number))
  except (jsonschema.ValidationError,ValueError) as e:issues.append(dict(stage='pi',reason=str(e),entry=item))
 missing=expected-{(a['question_id'],a['report_sha256']) for a in accepted}
 issues.extend(dict(stage='handoff',question_id=q,report_sha256=h,reason='Pending explicit reviewed PI disposition') for q,h in sorted(missing))
 value=dict(version=VERSION,round=number,offered=offered,critique=critique,decision=decision,validated_checks=list(checks.values()),accepted=accepted,issues=issues,
     authority='Saved agent judgments; identity checks only. No automatic scientific verdict, reward, extra call or dispatch gate.')
 records.seal(Path(root)/'research_records/decision_loop_v1/rounds'/(str(number)+'.json'),value)
 if fidelity:note_dispositions(root,number,accepted,offered,decision.get('plans',[]))
 return value

def workflow(root):
 if not enabled(root):return dict(enabled=False,pending_reports=None,reviewed_PI_dispositions=None,scientific_yield=None,notice='Decision loop not deployed in this run; no historical handoff compliance inferred.')
 p=packet(root);decisions=p['decisions'];keys={a['pi']['decision_key'] for a in decisions}
 return dict(outstanding_actions=len(p.get('outstanding_actions',[])),enabled=True,pending_reports=len(p['pending']),reviewed_PI_dispositions=len(decisions),distinct_reported_decision_keys=len(keys),
     repeated_reported_decision_keys=len(decisions)-len(keys),stagnation_handoffs=sum(bool(x.get('handoff')) for x in p['pending']),
     scientific_yield=None,notice='Descriptive workflow counts. Named evidence-linked adjudications and complete usage denominator are separately required for scientific efficiency.')
