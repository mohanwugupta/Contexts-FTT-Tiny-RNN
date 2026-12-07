import copy
import pytest
from experiments.cloud_open_research_v1 import records, decision_loop
from experiments.lab_tools_v1 import saved_analysis


def test_repeated_json_equivalent_help_is_idempotent_and_changes_rejected(tmp_path):
 p=tmp_path/'help.json';value={'task':{'roles':(('PI','decide'),)}}
 records.seal(p,value);original=p.read_bytes()
 records.seal(p,value)
 assert p.read_bytes()==original
 with pytest.raises(ValueError,match='Immutable'):
  records.seal(p,{'task':{'roles':(('PI','changed'),)}})
 assert p.read_bytes()==original


def test_pending_report_supplies_exact_copyable_citation(tmp_path):
 from tests.decision_loop_v1.test_loop import ready
 q,p=ready(tmp_path)
 assert p['citation']==dict(question_id=q['id'],report_sha256=p['report']['sha256'],comparison_sha256='unspecified')


def test_complete_behavior_overview_includes_late_adverse_and_missing_cells():
 from tests.question_fidelity_v1.test_fidelity import data
 from experiments.srn_human_matched_v1.protocol import score_trace
 trace=data('trace.json');audit=score_trace(trace,data('protocol.json'))
 full=dict(operation='behavior-summary',**saved_analysis.summarize_behavior(audit['trials'],{t['trial_id']:t for t in trace['trials']}))
 # An adverse observation beyond the four-trial preview must reach the overview.
 full['trials'][-1]['phases'][-1].update(active_gain=-2,active_deterioration_count=3,boundary_complete=False,mean_absolute_boundary=None)
 compact=saved_analysis.compact(full)
 groups=compact['summary']['all_groups']
 assert sum(g['trials'] for g in groups)==len(full['trials'])
 last=full['trials'][-1]
 g=next(g for g in groups if g['configuration']==last['configuration'] and g['condition']==last['condition'])
 late=next(dict(zip(compact['summary']['phase_columns'],p)) for p in g['phases'] if p[0]=='late')
 assert dict(zip(compact['summary']['stat_columns'],late['active_gain']))['min']==-2
 assert late['incomplete_boundary_trials']>=1 and late['active_deterioration_count']>=3
 assert compact['summary']['overview_complete']
 assert full['trials'][-1]['phases'][-1]['active_gain']==-2


def test_comparison_help_contains_callable_explicit_examples():
 from experiments.cloud_open_research_v1.tool_registry import help_for
 from experiments.lab_tools_v1.comparisons import specification
 help=help_for('comparisons')
 for example in help['examples']:
  assert specification(example['comparison'])
 assert help['examples'][0]['comparison']['expected_cells']==0
 assert 'replace' in help['notice'].lower()


def test_idempotency_does_not_accept_type_changes_or_corrupt_records(tmp_path):
 p=tmp_path/'value.json';records.seal(p,{'enabled':True})
 with pytest.raises(ValueError,match='Immutable'):
  records.seal(p,{'enabled':1})
 p.chmod(0o644);p.write_text(p.read_text().replace('true','false'))
 with pytest.raises(ValueError,match='hash mismatch'):
  records.seal(p,{'enabled':False})
