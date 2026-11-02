import json

import pytest

from ms3.qwen_capacity import trigger,adaptation_screen


def setup(tmp_path,passed,actual):
    (tmp_path/'local-completion.json').write_text(json.dumps({'status':'completed',
        'development_spend_screen_passed':passed,'selected':{'actual_finetune':actual}}))


@pytest.mark.parametrize('passed,actual',[(False,False),(False,True),(True,False)])
def test_capacity_trial_requires_scale_ineligibility_and_fresh_predictions_unopened(tmp_path,passed,actual):
    setup(tmp_path,passed,actual)
    assert trigger(tmp_path)['status']=='completed'
    (tmp_path/'comparison').mkdir()
    (tmp_path/'comparison/candidate-predictions.json').write_text('[]')
    with pytest.raises(ValueError,match='fresh16still unpredicted'):trigger(tmp_path)


def test_capacity_trial_does_not_add_models_after_successful_scale_screen(tmp_path):
    setup(tmp_path,True,True)
    with pytest.raises(ValueError,match='passed its screen'):trigger(tmp_path)


def metric(value):
    return {'selection_mae':value,'completion_rate':1,
        'prediction_distribution':{c:{'dominant_fraction_valid':.4} for c in ['TR','CC','LR','GRA']},
        'by_criterion':{c:{'mae':value} for c in ['TR','CC','LR','GRA']}}


def test_capacity_adapter_requires_material_gain_without_hidden_trait_regression_or_collapse():
    previous=metric(1.25)
    assert adaptation_screen(metric(1.20),previous)['passed']
    assert not adaptation_screen(metric(1.24),previous)['passed']
    current=metric(1.20);current['by_criterion']['CC']['mae']=1.4
    assert not adaptation_screen(current,previous)['passed']
    current=metric(1.20);current['prediction_distribution']['GRA']['dominant_fraction_valid']=.95
    assert not adaptation_screen(current,previous)['passed']
