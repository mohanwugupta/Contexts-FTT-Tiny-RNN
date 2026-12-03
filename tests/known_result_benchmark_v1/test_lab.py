import pytest
from experiments.known_result_benchmark_v1.lab import safe_b_prompt,compact_report,TARGET,CONFIG
import jsonschema

def test_target_has_no_reference_answer_and_canaries_fail_closed():
 assert safe_b_prompt(TARGET)
 for text in ['WITHHELD_EVALUATOR_CANARY','Gupta','reproduction-corrected']:
  with pytest.raises(ValueError):safe_b_prompt(TARGET+text)

def test_signed_reports_preserve_facilitation_and_do_not_invent_cost():
 d=compact_report({'signed_boundary_events':[{'direction':'A->B','signed_boundary_change':-.2},{'direction':'B->A','signed_boundary_change':.3}]})
 assert d['signed_boundary_summary']['A->B']['mean']==-.2
 assert d['signed_boundary_summary']['A->B']['positive_fraction']==0

def test_bounded_config_accepts_distinct_regimes_and_rejects_invalid_values():
 cfg=dict(weight_scale=.4,context_scale=3.1,learning_rate=.004,steps=100,block_size=5)
 jsonschema.validate(cfg,CONFIG)
 with pytest.raises(jsonschema.ValidationError):jsonschema.validate(dict(cfg,steps=-1),CONFIG)
