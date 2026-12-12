from ms3.validation import baseline_screen, summarize


def test_cost_screen_accepts_variable_valid_scores_and_rejects_invalid_outputs():
    rows = [{'family': str(i), 'labels': dict(TR=i, CC=i, LR=i, GRA=i)} for i in (4, 7)]
    good = summarize(rows, [r['labels'] for r in rows])
    median = summarize(rows, [dict(TR=5.5, CC=5.5, LR=5.5, GRA=5.5)] * 2)
    assert baseline_screen(good, median, .1) == []
    invalid = summarize(rows, [None, rows[1]['labels']])
    assert 'invalid_baseline_outputs' in baseline_screen(invalid, median, .1)


def test_cost_screen_rejects_constant_predictions_even_with_low_average_error():
    rows = [{'family': 'a', 'labels': dict(TR=6, CC=6, LR=6, GRA=6)}] * 20
    constant = summarize(rows, [r['labels'] for r in rows])
    assert baseline_screen(constant, constant, .1) == ['nearly_constant_baseline']


def test_cost_screen_checks_error_margin_separately_from_distribution():
    rows = [{'family': str(i), 'labels': dict(TR=i, CC=i, LR=i, GRA=i)} for i in (4, 7)]
    poor = summarize(rows, [dict(TR=0, CC=0, LR=0, GRA=0), dict(TR=1, CC=1, LR=1, GRA=1)])
    median = summarize(rows, [dict(TR=5.5, CC=5.5, LR=5.5, GRA=5.5)] * 2)
    assert baseline_screen(poor, median, .1) == ['baseline_exceeds_median_screen']
