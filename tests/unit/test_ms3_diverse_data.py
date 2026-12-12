import json
import pytest
from ms3.writing9_diverse import diverse_sample, label_values, load_rows, TASK1, is_task2
from ms3.data import CRITERIA


def test_source_four_labels_are_not_imputed_from_overall():
    with pytest.raises(ValueError):
        label_values({'band_overall': 9.})
    r = dict(zip(('band_task','band_coherence','band_lexical','band_grammar'), (5,6,7,8)))
    assert label_values(r) == dict(zip(CRITERIA, (5.,6.,7.,8.)))


def test_jsonl_unicode_line_separator_stays_inside_essay(tmp_path):
    p = tmp_path/'data.jsonl'
    p.write_text(json.dumps({'essay':'First\u2028second'}, ensure_ascii=False)+'\n')
    assert len(load_rows(p)) == 1
    assert '\u2028' in load_rows(p)[0]['essay']


def test_visual_and_letter_prompts_are_excluded():
    assert TASK1.search('The plans below show a museum. Summarise the information.')
    assert TASK1.search('Write a letter to your landlord.')
    assert not TASK1.search('Some people think education should be free. To what extent do you agree?')
    assert not is_task2('Percentage change in total crime arrests for persons under 18 by locality, 1995-1998', 'A response')
    assert not is_task2('The following plans show recent archaeological findings at a historic site in the year 2004 and 2014.', 'A response')
    assert not is_task2('owned and rented accommodations describe overall changes', 'A response')
    assert not is_task2('The pictures illustrate the way how plastic bottles are being recycled.', 'A response')
    assert not is_task2('Surveys conducted in 1982 and 2002 show different pictuers of what motivates students.', 'A response')
    assert not is_task2('Describe a change you have made to improve your health and that you would recommend to others.', 'A response')
    assert not is_task2('What films have you watched that tell a specific story of a country?', 'A response')
    assert is_task2('Some people believe university education should be free. Discuss both views.', 'A response')


def test_family_cap_and_diversity_do_not_depend_on_input_order_or_predictions():
    rows = [{'id':str(i),'family':str(i//4),'labels':dict.fromkeys(CRITERIA,4.+i%6),
             'question_kind':'opinion','topic':'education','length_bucket':'200-299'} for i in range(24)]
    chosen = diverse_sample(rows, 6, 1)
    assert len({r['family'] for r in chosen}) == 6
    assert chosen == diverse_sample(list(reversed(rows)), 6, 1)
    with pytest.raises(ValueError):
        diverse_sample(rows, 7, 1)
