import pytest
from shared.evaluation import criterion_band, flatten, mean_baseline, metrics, overall_band


def test_rounding_matches_official_scale():
    assert criterion_band(6.5) == 7 and criterion_band(6.49) == 6 and criterion_band(-1) == 0 and criterion_band(12) == 9
    assert overall_band([7, 7, 6, 6]) == 6.5 and overall_band([7, 6, 6, 6]) == 6.5 and overall_band([7, 7, 7, 6]) == 7.0


def test_perfect_predictions():
    t = [{'TR': 7, 'CC': 6, 'LR': 7, 'GRA': 6}, {'TR': 5, 'CC': 5, 'LR': 6, 'GRA': 5}]
    m = metrics(t, t)
    assert m['criterion_mae_mean'] == 0 and m['overall']['exact'] == 1 and m['overall']['within_0_5'] == 1


def test_errors_and_within_half_band():
    targets = [{'TR': 7, 'CC': 7, 'LR': 7, 'GRA': 7}]
    m = metrics([{'TR': 7.6, 'CC': 7, 'LR': 7, 'GRA': 7}], targets)     # TR rounds to 8: overall 7.25 -> 7.5
    assert m['TR']['mae'] == pytest.approx(0.6) and m['TR']['exact'] == 0 and m['TR']['within_1'] == 1
    assert m['overall']['mae'] == 0.5 and m['overall']['within_0_5'] == 1 and m['overall']['exact'] == 0


def test_mean_baseline_and_flatten():
    preds = mean_baseline([{'TR': 6, 'CC': 6, 'LR': 6, 'GRA': 6}, {'TR': 8, 'CC': 8, 'LR': 8, 'GRA': 8}], 3)
    assert len(preds) == 3 and preds[0]['TR'] == 7
    assert flatten({'TR': {'mae': 0.5}, 'n': 3}, 'test/') == {'test/TR/mae': 0.5, 'test/n': 3}


def test_misaligned_inputs_rejected():
    with pytest.raises(ValueError): metrics([], [])
