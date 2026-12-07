import copy,json,math,sqlite3
from pathlib import Path
import pytest
from experiments.lab_tools_v1 import saved_analysis as s
BUNDLE=Path(__file__).resolve().parents[2]/'benchmarks/question_fidelity_v1'

def data(name):return json.loads((BUNDLE/name).read_text())
def spec(kind='fixed_probe',expected=240):
 return dict(version='comparison-v1',metric=kind,varies='update_context' if kind=='fixed_probe' else 'probe_context',held_fixed='probe_context' if kind=='fixed_probe' else 'update_context',match_keys=['record','requested_updates'],filters={},windows={},expected_cells=expected)

def test_frozen_reciprocal_benchmark():
 from experiments.lab_tools_v1.comparisons import cloned_pairs
 totals=[0,0,0]
 for name,expected in [('assay80.json',80),('assay240.json',240)]:
  r=s.summarize_cloned(data(name),spec(expected=expected))
  assert r['coverage']['answer_complete']
  assert r['comparison']['metric']=='fixed_probe'
  totals[0]+=len(r['pairs'])
  for pair in r['pairs']:
   assert pair['starting_probabilities_equal']
   totals[1]+=sum(v>0 for v in pair['fixed_probe'].values())
   totals[2]+=sum(v>0 for v in pair['fixed_update'].values())
 assert totals==[160,320,316]


def test_missing_branch_is_not_complete_even_when_scanned(monkeypatch):
 d=data('assay80.json');d['records']=d['records'][:1];d['records'][0]['branches']=d['records'][0]['branches'][:1]
 monkeypatch.setattr(s.api,'source_identity',lambda *a:(None,{'cloned_update_assay.json':'hash'}))
 monkeypatch.setattr(s,'load',lambda *a:(d,{'artifact':'cloned_update_assay.json'}))
 r=s.assay_summary(None,'job',spec(expected=2));assert not r['coverage']['complete']
 assert r['coverage']['discovery_complete'] and not r['coverage']['answer_complete']
 assert s.compact(r)['coverage']['matched_cells']==0


def test_unequal_start_or_reported_only_is_not_a_matched_answer():
 d=data('assay80.json');d['records']=d['records'][:1]
 d['records'][0]['branches'][0]['before_probes']['A']['probabilities'][0]=[.25]*4
 r=s.summarize_cloned(d,spec(expected=4));assert not r['coverage']['answer_complete']
 assert any(p['starting_probabilities_equal'] is False for p in r['pairs'])
 d=data('assay80.json');d['records']=d['records'][:1]
 for b in d['records'][0]['branches']:b.pop('after_probes')
 r=s.summarize_cloned(d,spec(expected=4));assert not r['coverage']['answer_complete']
 assert r['coverage']['reported_only_rows']==4


def test_duplicate_branch_and_swapped_comparison():
 d=data('assay80.json');d['records']=d['records'][:1];d['records'][0]['branches'].append(copy.deepcopy(d['records'][0]['branches'][0]))
 assert not s.summarize_cloned(d,spec(expected=4))['coverage']['answer_complete']
 wrong=spec();wrong['held_fixed']='update_context'
 with pytest.raises(ValueError,match='held_fixed'):s.summarize_cloned(data('assay240.json'),wrong)


def test_boundary_benchmark_corrects_count_without_rejecting_attenuation():
 from experiments.srn_human_matched_v1.protocol import score_trace
 from experiments.lab_tools_v1.comparisons import boundary_comparison
 a=score_trace(data('trace.json'),data('protocol.json'))
 c=dict(version='comparison-v1',metric='absolute_boundary_controls',varies='condition',held_fixed='seed_configuration_block',match_keys=['seed','configuration','block'],filters={},windows={'early':[2,5],'late':[6,10]},expected_cells=162)
 meta={t['trial_id']:t for t in data('trace.json')['trials']}
 r=boundary_comparison(a['trials'],meta,c)
 assert r['complete'] and r['reversals']==24 and r['comparisons']==162 and r['ties']==0
 assert r['reversals_by_control']=={'A_only':9,'B_only':8,'NoContext':7}
 assert r['signed_positive']==43 and r['signed_negative']==11
 assert r['window_means']['early']==pytest.approx(.13085379028505392,abs=1e-12)
 assert r['window_means']['late']==pytest.approx(.042214879977708814,abs=1e-12)


def test_truncated_relay_keeps_known_host_receipt(tmp_path):
 from experiments.cloud_role_runner_v1.docker import harvest_relay
 p=tmp_path/'PROXY_USAGE.json';p.write_text('{')
 r={'CPU_seconds':.5,'resources_removed':True,'passed':True,'timed_out':True}
 harvest_relay(p,r)
 assert r['CPU_seconds']==.5 and r['resources_removed'] and r['timed_out']
 assert r['relay_CPU_seconds'] is None and not r['passed']
 assert r['relay_receipt_status']=='invalid'


def test_duplicate_offset_by_omission_invalidates_efficiency(tmp_path):
 from experiments.lab_tools_v1.efficiency import report
 (tmp_path/'replies').mkdir();(tmp_path/'data').mkdir()
 for name in ['one','duplicate']:(tmp_path/'replies'/(name+'.json')).write_text(json.dumps({'call_id':'c1','usage':{'input_tokens':2,'output_tokens':1},'reply':{}}))
 with sqlite3.connect(tmp_path/'data/campaign.sqlite') as db:
  db.execute('create table calls(id text,status text,total integer,cached integer,raw text)')
  for cid in ['c1','c2']:db.execute('insert into calls values (?,?,?,?,?)',(cid,'reconciled',3,0,json.dumps({'input_tokens':2,'output_tokens':1})))
 r=report(tmp_path);assert not r['cost_denominator_complete']
 assert r['call_identity_coverage']['duplicate_call_ids']==['c1']
 assert r['call_identity_coverage']['missing_call_ids']==['c2']


def fidelity_question(root,status='concluded'):
 from experiments.cloud_open_research_v1 import analysis_owner as o
 from research_search.common import write
 path=root/'definition.json';definition=json.loads(path.read_text()) if path.exists() else {}
 write(path,dict(definition,decision_loop_version='decision-loop-v1',question_fidelity_version='question-fidelity-v1'))
 plan=dict(program='p',parent=None,request={'question':'fixed probe?','comparison':spec(expected=2),'related_job_ids':['old-comparator']},reason='discriminate')
 q=o.assign(root,plan,{'measurement':1});h=q['question_record']['comparison_sha256']
 reply=dict(status=status,verdict='unresolved',assessment='Missing comparator',next_test='compare',uncertainties='missing',claims=[],missing_evidence=['comparator'],commands=[],observations='one branch',interpretation='unresolved',coverage='partial',competing_explanations=['other'],adverse_findings=[],answered_comparison_sha256=h)
 o.run_question(root,q['id'],1,lambda *a:reply)
 if status=='working':
  q=o.read_question(root,q['id']);q['handoff']={'reason':'test_missing_control'};o.save(root,q)
 return q,plan,reply


def reviewed(root,q,kind='request_analysis',indices=None,resolves=None):
 from experiments.cloud_open_research_v1 import decision_loop as d
 p=next(p for p in d.packet(root)['pending'] if p['question_id']==q['id']);h=p['comparison_sha256']
 c=dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='partial',controls='missing',alternatives='survive',coverage='partial',conclusion_follows='unknown',comparison_sha256=h)
 pi=dict(question_id=q['id'],report_sha256=p['report']['sha256'],disposition=kind,reason='missing control',claim_change='unresolved',next_action='retrieve comparator',remaining_uncertainty='alternative',decision_key='fixed-probe',outcome='no_demonstrated_progress',comparison_sha256=h,followup_plan_indices=indices or [],resolves_action_ids=resolves or [])
 return c,pi


def test_action_survives_bad_plan_and_reassignment_refreshes_comparator(tmp_path):
 from experiments.cloud_open_research_v1 import decision_loop as d,analysis_owner as o,followup_actions as f
 q,plan,reply=fidelity_question(tmp_path,status='working');c,pi=reviewed(tmp_path,q,indices=[0])
 r=d.record(tmp_path,2,{'analysis_checks':[c]},{'plans':[{'action':'analyze'}],'analysis_dispositions':[pi]})
 assert r['accepted'] and not d.packet(tmp_path)['pending']
 aid=d.packet(tmp_path)['outstanding_actions'][0]['action_id']
 f.plan_result(tmp_path,2,0,'exp-r000002-p00',{'status':'invalid_plan','error':'bad comparator'})
 assert d.packet(tmp_path)['outstanding_actions'][0]['status']=='failed_pending'
 new=copy.deepcopy(plan);new['request'].update(reanalysis_reason='Read newly supplied adverse comparator',related_job_ids=['new-adverse-comparator'])
 fresh=o.assign(tmp_path,new,{'adverse_measurement':-1},evidence_identity='adverse-version')
 assert fresh['related_job_ids']==['new-adverse-comparator'] and fresh['initial_context']=={'adverse_measurement':-1}
 assert not fresh['handoff'] and fresh['evidence_identity']=='adverse-version'
 seen=[]
 o.run_question(tmp_path,q['id'],3,lambda role,ctx,n:(seen.append(ctx) or dict(reply,status='concluded',assessment='Adverse comparator leaves mechanism unresolved')))
 assert seen[0]['analysis_owner']['related_job_ids']==['new-adverse-comparator']
 c,pi=reviewed(tmp_path,fresh,kind='revise_claim',resolves=[aid])
 d.record(tmp_path,4,{'analysis_checks':[c]},{'plans':[],'analysis_dispositions':[pi]})
 assert not d.packet(tmp_path)['outstanding_actions']


def test_wrong_comparison_cannot_conclude_question(tmp_path):
 from experiments.cloud_open_research_v1 import analysis_owner as o
 q,plan,reply=fidelity_question(tmp_path,status='working')
 state=o.read_question(tmp_path,q['id']);state['handoff']=None;o.save(tmp_path,state)
 out=o.run_question(tmp_path,q['id'],2,lambda *a:dict(reply,status='concluded',answered_comparison_sha256='different-question'))
 assert out['status']=='working' and 'Comparison feedback' in out['working_notes']


def test_host_finalizer_publishes_and_releases_lock_on_truncated_relay(tmp_path):
 from experiments.cloud_role_runner_v1.docker import finalize_host
 (tmp_path/'stage/relay').mkdir(parents=True);(tmp_path/'stage/relay/PROXY_USAGE.json').write_text('{')
 lock=(tmp_path/'lock').open('w');r={'CPU_seconds':.5,'resources_removed':True,'passed':True,'timed_out':True}
 finalize_host(tmp_path,r,[],lock)
 saved=json.loads((tmp_path/'RECEIPT.json').read_text())
 assert lock.closed and saved['CPU_seconds']==.5 and saved['resources_removed']
 assert saved['relay_CPU_seconds'] is None and saved['timed_out']


def test_manager_keeps_failed_followup_visible_to_next_pi(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1 import manager,decision_loop as d
 from experiments.cloud_open_research_v1.fixture import SOURCE
 out,_=prepared(tmp_path);q,plan,reply=fidelity_question(out,status='working');check,pi=reviewed(out,q,indices=[0]);seen=[]
 def call(role,ctx,number):
  if role in manager.PROPOSERS:return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
  if role=='open_critic':return dict(assessment='check',next_test='compare',uncertainties='unknown',experiment_assessments=[],analysis_checks=[check] if number==1 else [])
  if number==2:
   assert ctx['decision_loop']['outstanding_actions'][0]['status']=='failed_pending';seen.append('failed visible')
  bad=dict(action='analyze',program='p',parent=None,cpu_seconds=1,wall_seconds=2,request_json='{',reason='retrieve missing evidence',outcomes='resolve comparison')
  return dict(plans=[bad] if number==1 else [],reason='fixture',stop=number==2,addressed_message_ids=[],experiment_assessments=[],analysis_dispositions=[pi] if number==1 else [])
 manager.run(out,None,call=call,execute=lambda *a:pytest.fail('No numerical work'))
 assert seen==['failed visible'] and d.packet(out)['outstanding_actions'][0]['status']=='failed_pending'


def test_usage_identity_checks_usage_and_legacy_evidence(tmp_path):
 from experiments.lab_tools_v1.usage_identity import coverage
 (tmp_path/'data').mkdir();(tmp_path/'requests').mkdir();(tmp_path/'calls/c1-exec').mkdir(parents=True)
 u={'input_tokens':2,'output_tokens':1,'cached_input_tokens':0}
 with sqlite3.connect(tmp_path/'data/campaign.sqlite') as db:
  db.execute('create table calls(id,status,total,cached,raw)');db.execute('insert into calls values(?,?,?,?,?)',('c1','reconciled',3,0,json.dumps(u)))
 p=tmp_path/'replies/c1.json';data={'usage':u,'receipt':'calls/c1-exec/RECEIPT.json'}
 assert not coverage(tmp_path,[(p,data)])['complete']
 (tmp_path/'requests/c1.json').write_text(json.dumps({'label':'c1'}));(tmp_path/'calls/c1-exec/RECEIPT.json').write_text('{}')
 assert coverage(tmp_path,[(p,data)])['complete']
 data['usage']=dict(u,output_tokens=2)
 assert not coverage(tmp_path,[(p,data)])['complete']


def test_portable_replay_and_frozen_hashes(tmp_path):
 from experiments.lab_tools_v1.question_benchmark import replay
 r=replay(BUNDLE,tmp_path/'out')
 assert r['assay']['fixed_probe_positive']==320 and r['boundary']['reversals']==24
 assert r['provider_calls']==0 and r['numerical_jobs']==0
 copy_bundle=tmp_path/'bundle';import shutil;shutil.copytree(BUNDLE,copy_bundle)
 (copy_bundle/'assay80.json').write_text('{}')
 with pytest.raises(ValueError,match='frozen input changed'):replay(copy_bundle,tmp_path/'tampered')


def test_unrelated_or_same_report_cannot_resolve_action(tmp_path):
 from experiments.cloud_open_research_v1 import decision_loop as d,analysis_owner as o
 q,plan,reply=fidelity_question(tmp_path);check,pi=reviewed(tmp_path,q,indices=[])
 d.record(tmp_path,2,{'analysis_checks':[check]},{'plans':[],'analysis_dispositions':[pi]})
 aid=d.packet(tmp_path)['outstanding_actions'][0]['action_id']
 other=dict(plan,request=dict(plan['request'],question='different question?'))
 q2=o.assign(tmp_path,other,{'other_evidence':2});o.run_question(tmp_path,q2['id'],3,lambda *a:reply)
 check,pi=reviewed(tmp_path,q2,kind='accept',resolves=[aid])
 r=d.record(tmp_path,4,{'analysis_checks':[check]},{'plans':[],'analysis_dispositions':[pi]})
 assert not r['accepted'] and d.packet(tmp_path)['outstanding_actions']


def test_coverage_expected_cells_missing_controls_and_report_fallback(tmp_path):
 from experiments.srn_human_matched_v1.protocol import score_trace
 from experiments.lab_tools_v1.comparisons import boundary_comparison
 trace=data('trace.json');audit=score_trace(trace,data('protocol.json'));metadata={t['trial_id']:t for t in trace['trials']}
 c=dict(version='comparison-v1',metric='absolute_boundary_controls',varies='condition',held_fixed='seed_configuration_block',match_keys=['seed','configuration','block'],filters={},windows={'early':[2,5],'late':[6,10]},expected_cells=162)
 r=boundary_comparison([t for t in audit['trials'] if t['condition']!='B_only'],metadata,c)
 assert not r['complete'] and r['issues'] and r['matched_cells']==108
 # Both fixed-probe contexts have to be measured; reported-only rows remain explicit.
 d=data('assay80.json');d['records']=d['records'][:1]
 for b in d['records'][0]['branches']:b.pop('after_probes')
 r=s.summarize_cloned(d,spec(expected=4))
 assert not r['coverage']['answer_complete'] and r['coverage']['reported_only_rows']==4
 assert all(p['fixed_probe']['A'] is None and p['fixed_update_basis']['A']=='reported_unverified' for p in r['pairs'])


def test_requested_window_restricts_comparison_not_just_label():
 from experiments.srn_human_matched_v1.protocol import score_trace
 from experiments.lab_tools_v1.comparisons import boundary_comparison
 trace=data('trace.json');a=score_trace(trace,data('protocol.json'));meta={t['trial_id']:t for t in trace['trials']}
 c=dict(version='comparison-v1',metric='absolute_boundary_controls',varies='condition',held_fixed='seed_configuration_block',match_keys=['seed','configuration','block'],filters={},windows={'early':[2,5]},expected_cells=72)
 r=boundary_comparison(a['trials'],meta,c)
 assert r['complete'] and r['comparisons']==72 and all(2<=row['block']<=5 for row in r['rows'])
 assert r['window_counts']['early']==24


def test_custom_question_contract_retained_without_inventing_computation():
 from experiments.lab_tools_v1.comparisons import specification
 c=dict(version='comparison-v1',metric='custom_exploratory_metric',varies='declared factor',held_fixed='declared control',match_keys=['trial_id'],filters={},windows={},expected_cells=1)
 assert specification(c)==c
 with pytest.raises(ValueError,match='Assay comparison'):s.summarize_cloned(data('assay80.json'),c)


def test_critic_cannot_substitute_comparison_hash(tmp_path):
 from experiments.cloud_open_research_v1 import decision_loop as d
 q,plan,reply=fidelity_question(tmp_path);check,pi=reviewed(tmp_path,q,kind='accept')
 check['comparison_sha256']='different-comparison'
 r=d.record(tmp_path,2,{'analysis_checks':[check]},{'plans':[],'analysis_dispositions':[pi]})
 assert not r['accepted'] and d.packet(tmp_path)['pending']


def test_relay_invalid_numbers_never_become_zero(tmp_path):
 from experiments.cloud_role_runner_v1.docker import harvest_relay
 p=tmp_path/'relay.json'
 for v in [-1,float('nan'),True,'0']:
  p.write_text(json.dumps({'CPU_seconds':v}));r={'CPU_seconds':.25,'passed':True,'resources_removed':True}
  harvest_relay(p,r);assert r['relay_CPU_seconds'] is None and r['CPU_seconds']==.25 and not r['passed']
 p.write_text('{"CPU_seconds":0}');r={'passed':True};harvest_relay(p,r)
 assert r['passed'] and r['relay_CPU_seconds']==0
