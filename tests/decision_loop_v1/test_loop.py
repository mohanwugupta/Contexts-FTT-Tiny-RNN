import json
from pathlib import Path
from experiments.cloud_open_research_v1 import decision_loop as d, analysis_owner as o
from research_search.common import write


def ready(root):
 path=root/'definition.json'
 definition=json.loads(path.read_text()) if path.exists() else {}
 write(path,dict(definition,decision_loop_version=d.VERSION))
 q=o.assign(root,dict(program='p',parent=None,request={'question':'Which explanation?','competing_explanations':['x','y'],'discriminating_evidence':'matched control'},reason='choose followup'),{'observation':-1})
 eid='initial-'+q['evidence_identity'][:12]
 reply=dict(status='concluded',verdict='unsupported',assessment='Negative result',next_test='control',uncertainties='mechanism',claims=[dict(claim='negative effect',evidence_ids=[eid])],missing_evidence=['matched control'],commands=[],observations='negative effect',interpretation='x weakened',coverage='one fixture',competing_explanations=['y remains'],adverse_findings=['negative result'])
 o.run_question(root,q['id'],1,lambda *a:reply)
 return q,d.packet(root)['pending'][0]


def test_actual_report_critic_disposition_memory(tmp_path):
 q,p=ready(tmp_path)
 check=dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='limited',controls='missing matched control',alternatives='y survives',coverage='one fixture',conclusion_follows='partly')
 decision=dict(question_id=q['id'],report_sha256=p['report']['sha256'],disposition='request_analysis',reason='distinguish y',claim_change='x weakened',next_action='matched comparison',remaining_uncertainty='y',decision_key='mechanism',outcome='uncertainty_narrowed')
 r=d.record(tmp_path,2,{'analysis_checks':[check]},{'analysis_dispositions':[decision]})
 assert not r['issues'] and not d.packet(tmp_path)['pending']
 assert d.packet(tmp_path)['decisions'][0]['pi']['claim_change']=='x weakened'
 assert d.packet(tmp_path)['scientific_yield']=='unreviewed'
 assert o.read_question(tmp_path,q['id'])['question_record']['competing_explanations']==['x','y']


def test_stale_or_omitted_review_never_closes_handoff(tmp_path):
 q,p=ready(tmp_path)
 bad=dict(question_id=q['id'],report_sha256='stale',disposition='accept',reason='ok')
 r=d.record(tmp_path,2,{'analysis_checks':[]},{'analysis_dispositions':[bad]})
 assert r['issues'] and d.packet(tmp_path)['pending']
 assert not r['accepted']


def test_repeated_unchanged_synthesis_pauses_without_turn_cap(tmp_path):
 write(tmp_path/'definition.json',{'decision_loop_version':d.VERSION})
 q=o.assign(tmp_path,dict(program='p',parent=None,request={'question':'Missing?'},reason='interpret'),{})
 reply=dict(status='working',verdict='unresolved',assessment='No controls',next_test='controls',uncertainties='unknown',claims=[],missing_evidence=['controls'],commands=[],observations='',interpretation='unresolved',coverage='none',competing_explanations=['unknown'],adverse_findings=[])
 o.run_question(tmp_path,q['id'],1,lambda *a:reply)
 r=o.run_question(tmp_path,q['id'],2,lambda *a:reply)
 assert r['handoff']['reason']=='unchanged_synthesis'
 assert r['status']=='working' and d.packet(tmp_path)['pending']


def test_new_schema_is_opt_in():
 from experiments.cloud_open_research_v1.planning import schema_for
 assert 'analysis_checks' not in schema_for('open_critic')['properties']
 assert 'analysis_checks' in schema_for('open_critic',decision_loop=True)['required']
 assert 'analysis_dispositions' in schema_for('open_pi',decision_loop=True)['required']


def test_manager_routes_actual_report_through_existing_roles(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from research_search.common import read
 from experiments.cloud_open_research_v1 import manager,records
 from experiments.cloud_open_research_v1.fixture import SOURCE
 out,_=prepared(tmp_path);q,p=ready(out)
 seen=[]
 def call(role,context,number):
  seen.append(role)
  if role in manager.PROPOSERS:return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
  assert context['decision_loop']['pending'][0]['report']==p['report']
  if role=='open_critic':return dict(assessment='negative evidence, limited scope',next_test='matched control',uncertainties='mechanism',experiment_assessments=[],analysis_checks=[dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='scope limited',controls='missing',alternatives='y survives',coverage='one fixture',conclusion_follows='partly')])
  assert context['critique']['analysis_checks']
  return dict(plans=[],reason='defer until controls',stop=True,addressed_message_ids=[],experiment_assessments=[],analysis_dispositions=[dict(question_id=q['id'],report_sha256=p['report']['sha256'],disposition='defer',reason='missing control',claim_change='x remains tentative',next_action='retain unresolved',remaining_uncertainty='y',decision_key='mechanism-choice',outcome='no_demonstrated_progress')])
 manager.run(out,None,call=call,execute=lambda *a: (_ for _ in ()).throw(AssertionError('No numerical work')))
 assert seen[-2:]==['open_critic','open_pi']
 value=records.unseal(out/'research_records/decision_loop_v1/rounds/1.json')
 assert value['accepted'][0]['pi']['disposition']=='defer'
 assert not d.packet(out)['pending']
 assert d.workflow(out)['scientific_yield'] is None


def test_valid_critic_without_pi_disposition_remains_pending(tmp_path):
 q,p=ready(tmp_path)
 check=dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='tentative',controls='missing',alternatives='survive',coverage='one',conclusion_follows='unknown')
 r=d.record(tmp_path,2,{'analysis_checks':[check]},{'analysis_dispositions':[]})
 assert len(r['issues'])==1 and d.packet(tmp_path)['pending']
 assert not d.packet(tmp_path)['decisions']


def test_report_tampering_is_not_interpreted_as_new_evidence(tmp_path):
 import pytest
 _,p=ready(tmp_path)
 path=tmp_path/p['report']['source'];path.chmod(0o644);path.write_text('{}')
 with pytest.raises(ValueError,match='identity changed'):d.packet(tmp_path)


def test_legacy_efficiency_does_not_invent_handoff_failures(tmp_path):
 from tests.analysis_efficiency_v1.test_efficiency import fixture
 from experiments.lab_tools_v1.efficiency import report
 fixture(tmp_path);r=report(tmp_path)
 assert not r['decision_loop_workflow']['enabled']
 assert r['decision_loop_workflow']['pending_reports'] is None
 assert r['scientific_efficiency']['reviewed_progress_units'] is None


def test_repeated_decision_keys_are_workflow_not_scientific_yield(tmp_path):
 q,p=ready(tmp_path)
 c=dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='limited',controls='missing',alternatives='y',coverage='fixture',conclusion_follows='partly')
 pi=dict(question_id=q['id'],report_sha256=p['report']['sha256'],disposition='revise_claim',reason='limited evidence',claim_change='tentative',next_action='control',remaining_uncertainty='y',decision_key='same-decision',outcome='uncertainty_narrowed')
 d.record(tmp_path,2,{'analysis_checks':[c]},{'analysis_dispositions':[pi]})
 # No actual new report: a later disposition cannot recount it from an empty packet.
 r=d.record(tmp_path,3,{'analysis_checks':[c]},{'analysis_dispositions':[pi]})
 assert not r['accepted'] and r['issues']
 assert d.workflow(tmp_path)['distinct_reported_decision_keys']==1
 assert d.workflow(tmp_path)['scientific_yield'] is None


def test_unchanged_report_reuses_actual_prior_critic_check(tmp_path):
 q,p=ready(tmp_path)
 check=dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='limited',controls='missing',alternatives='y',coverage='fixture',conclusion_follows='partly')
 d.record(tmp_path,2,{'analysis_checks':[check]},{'analysis_dispositions':[]})
 assert d.packet(tmp_path)['pending'][0]['prior_critic_check']==check
 pi=dict(question_id=q['id'],report_sha256=p['report']['sha256'],disposition='defer',reason='missing control',claim_change='tentative',next_action='save question',remaining_uncertainty='y',decision_key='mechanism',outcome='no_demonstrated_progress')
 r=d.record(tmp_path,3,{'analysis_checks':[]},{'analysis_dispositions':[pi]})
 assert r['accepted'][0]['critic']==check and not r['issues']
 assert not d.packet(tmp_path)['pending']
