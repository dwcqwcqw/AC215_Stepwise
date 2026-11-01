from ms3.validation import CollapseMonitor, gate, summarize


def examples():
    return [dict(id=str(i), family=str(i // 2), labels=dict(TR=i+4, CC=i+4, LR=i+4, GRA=i+4))
            for i in range(6)]


def test_invalid_predictions_are_penalized_and_not_hidden_by_valid_mae():
    rows = examples()
    predictions = [r['labels'] for r in rows]
    predictions[-1] = None
    metrics = summarize(rows, predictions)
    assert metrics['macro_mae_valid'] == 0
    assert metrics['selection_mae'] == 1.5
    assert metrics['by_reference_band']['LR']['9']['mae_with_invalid_penalty'] == 9
    assert metrics['completion_rate'] == 5/6


def test_collapse_needs_consecutive_checks_and_recovers():
    rows = examples()
    collapsed = summarize(rows, [dict(TR=6, CC=6, LR=4, GRA=4)]*6)
    good = summarize(rows, [r['labels'] for r in rows])
    monitor = CollapseMonitor()
    assert monitor.observe(collapsed) == []
    assert set(monitor.observe(collapsed)) == {'TR', 'CC', 'LR', 'GRA'}
    assert monitor.observe(good) == []
    assert monitor.observe(collapsed) == []


def test_gate_rejects_collapse_even_if_it_beats_bad_baselines():
    rows = examples()
    collapsed = summarize(rows, [dict(TR=6, CC=6, LR=4, GRA=4)]*6)
    bad = summarize(rows, [dict(TR=0, CC=0, LR=0, GRA=0)]*6)
    assert 'nearly_constant_dimension' in gate(collapsed, bad, bad)['reasons']
    good = summarize(rows, [r['labels'] for r in rows])
    assert gate(good, bad, bad)['passed']


def test_four_dimensions_and_family_weights_remain_visible():
    rows = examples()
    predictions = [dict(r['labels']) for r in rows]
    predictions[0]['LR'] = 8
    metrics = summarize(rows, predictions)
    assert metrics['by_criterion']['LR']['mae'] == 4/6
    assert metrics['by_criterion']['GRA']['mae'] == 0
    assert metrics['prediction_distribution']['GRA']['unique'] == 6
    assert metrics['equal_family_mae'] == metrics['selection_mae']
