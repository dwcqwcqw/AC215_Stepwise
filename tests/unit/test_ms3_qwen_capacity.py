import json

import pytest

from ms3.qwen_capacity import trigger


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
