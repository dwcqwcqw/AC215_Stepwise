from ms3.data import CRITERIA
from ms3.score_stack import paired_family_interval


def test_paired_interval_preserves_direction_and_exact_equal_improvement():
    rows = [{'family': family, 'labels': dict.fromkeys(CRITERIA, 6.)}
            for family in ['a', 'b', 'b', 'b']]
    candidate = [dict.fromkeys(CRITERIA, 6.) for _ in rows]
    baseline = [dict.fromkeys(CRITERIA, 6.5) for _ in rows]
    result = paired_family_interval(rows, candidate, baseline)
    assert result['families'] == 2
    assert result['mae_improvement_95_percent_interval'] == [.5, .5]
    reverse = paired_family_interval(rows, baseline, candidate)
    assert reverse['mae_improvement_95_percent_interval'] == [-.5, -.5]


def test_identical_models_do_not_create_a_positive_comparison_interval():
    rows = [{'family': str(i), 'labels': dict.fromkeys(CRITERIA, 6.)} for i in range(3)]
    predictions = [dict.fromkeys(CRITERIA, 7.) for _ in rows]
    assert paired_family_interval(rows, predictions, predictions)['mae_improvement_95_percent_interval'] == [0., 0.]
