import pytest
from experiments.cloud_open_research_v1.contract import validate_program,validate_plan,score_predictions

PROGRAM="def run(request, output_dir):\n    return {'checkpoint': '.'}\ndef predict(request, checkpoint_dir):\n    return {'probabilities': [[0.25]*4 for _ in request['inputs']]}\n"

def test_program_is_code_not_fixed_parameter_menu():
    p=validate_program(dict(id='new-curriculum',hypothesis='selective learning',alternative='shared expression',source=PROGRAM))
    assert p['source']==PROGRAM
    with pytest.raises(ValueError):validate_program(dict(p,source='x'*100001))


def test_pilot_full_and_extend_have_explicit_bounded_requests():
    for mode in ['pilot','full','extend']:
        assert validate_plan(dict(action=mode,program='idea',parent='previous' if mode=='extend' else None,cpu_seconds=10,wall_seconds=30,request={},reason='cheap discriminating check',outcomes='different outcomes change next action'))['action']==mode
    with pytest.raises(ValueError):validate_plan(dict(action='pilot',program='idea',parent=None,cpu_seconds=100000,wall_seconds=30,request={},reason='x',outcomes='x'))


def test_evaluation_scores_are_host_computed_and_invalid_predictions_fail():
    result=score_predictions([[.7,.1,.1,.1],[.1,.1,.7,.1]],[0,2])
    assert result['accuracy']==1 and 0<result['ce']<1
    with pytest.raises(ValueError):score_predictions([[float('nan')]*4],[0])
    with pytest.raises(ValueError):score_predictions([[1,1,1,1]],[0])
