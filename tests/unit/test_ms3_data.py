import hashlib
import pytest
from shared.ms3_data import (alignment_review, apply_merge_groups, audit, check_schema, check_split, clean,
                             family_representatives, frozen_differences, half_up, merge_families, normalize,
                             question_families, similar_family_pairs, split, split_ids)


def row(i, question='Q', essay=None, tr=7, cc=6, lr=7, gra=6, overall=6.5):
    return {'essay_id': str(i), 'topic': 'T', 'question': question, 'essay_text': essay or f'Essay number {i} text.',
            'overall_band': overall, 'task_achievement_band': tr, 'coherence_cohesion_band': cc,
            'lexical_resource_band': lr, 'grammatical_range_band': gra}


def test_schema_requires_score_columns():
    check_schema(list(row(1)))
    with pytest.raises(ValueError, match='missing columns'): check_schema(['essay_id', 'essay_text'])


def test_normalize_and_half_up():
    assert normalize('  Hello, World!\n') == 'hello world'
    assert half_up(6.25) == 6.5 and half_up(6.75) == 7.0 and half_up(6.5) == 6.5


def test_clean_drops_half_bands_duplicates_and_invalid():
    rows = [row(1), row(2, tr=6.5), row(3, essay='Essay number 1 text!'), row(4, gra=10), row(5, essay=' ')]
    kept, removed = clean(rows)
    assert [r['essay_id'] for r in kept] == ['1']
    assert removed == {'half_band_criterion': 1, 'duplicate_essay': 1, 'invalid_scores': 1, 'missing_text': 1}
    assert kept[0]['scores'] == {'TR': 7.0, 'CC': 6.0, 'LR': 7.0, 'GRA': 6.0} and kept[0]['overall'] == 6.5


def test_clean_can_keep_half_bands():
    kept, removed = clean([row(1, tr=6.5)], drop_half_bands=False)
    assert len(kept) == 1 and not removed


def test_audit_counts_without_removing():
    facts = audit([row(1), row(2, tr=6.5, overall=6.5), row(3, essay='essay number 1 TEXT')])
    assert facts['rows'] == 3 and facts['half_band_criterion_rows'] == 1 and facts['duplicate_essays_normalized'] == 1
    assert facts['half_band_by_criterion']['TR'] == 1


def test_split_keeps_question_groups_together_and_is_deterministic():
    # 40 unrelated question texts (hex strings share almost no character 4-grams).
    records, _ = clean([row(i, question=hashlib.sha256(str(i % 40).encode()).hexdigest()) for i in range(400)])
    # 40 groups of 10 essays; a 5% cap (20 essays) lets them enter validation and test.
    first, second = split(records, seed=7, max_eval_group_share=0.05), split(records, seed=7, max_eval_group_share=0.05)
    assert first == second
    check_split(first)
    assert sum(len(v) for v in first.values()) == 400
    assert 0 < len(first['test']) <= 40 and 0 < len(first['val']) <= 40


def test_large_question_groups_stay_in_training():
    records, _ = clean([row(i, question='Huge' if i < 100 else f'Q{i}') for i in range(300)])
    result = split(records, max_eval_group_share=0.02)
    huge = records[0]['group']
    assert all(r['group'] == huge for r in result['train'] if r['question'] == 'Huge')
    assert not any(r['question'] == 'Huge' for r in result['test'] + result['val'])


def test_check_split_rejects_shared_group():
    a = {'essay_id': '1', 'group': 'g'}; b = {'essay_id': '2', 'group': 'g'}
    with pytest.raises(ValueError, match='question group'): check_split({'train': [a], 'val': [], 'test': [b]})


HISTORY = 'Some people say history is one of the most important school subjects. Other people think science is more important. Discuss both views.'
HISTORY_TYPOS = 'some people say histroy is one of the most importnat school subjects other people think sience is more important discuss both views'
ECONOMY = 'Many governments think that economic progress is their most important goal. To what extent do you agree or disagree?'


def test_question_families_merge_typed_variants_only():
    family = question_families([HISTORY, HISTORY_TYPOS, ECONOMY])
    assert family[normalize(HISTORY)] == family[normalize(HISTORY_TYPOS)]
    assert family[normalize(HISTORY)] != family[normalize(ECONOMY)]


def test_clean_groups_variants_of_one_prompt():
    kept, _ = clean([row(1, question=HISTORY), row(2, question=HISTORY_TYPOS), row(3, question=ECONOMY)])
    groups = {r['essay_id']: r['group'] for r in kept}
    assert groups['1'] == groups['2'] != groups['3']
    exact, _ = clean([row(1, question=HISTORY), row(2, question=HISTORY_TYPOS)], question_similarity=None)
    assert exact[0]['group'] != exact[1]['group']          # exact-text grouping keeps them apart


REWORDED = 'Some think history is the most vital subject at school, while others believe science matters more. Discuss.'


def test_merge_families_is_transitive_and_order_independent():
    family = question_families([HISTORY, REWORDED, ECONOMY])
    h, r, e = (family[normalize(q)] for q in (HISTORY, REWORDED, ECONOMY))
    assert len({h, r, e}) == 3
    merged = merge_families(family, [(h, r)])
    assert merged[normalize(HISTORY)] == merged[normalize(REWORDED)] != merged[normalize(ECONOMY)]
    assert merged == merge_families(family, [(r, h)])
    assert len(set(merge_families(family, [(h, r), (r, e)]).values())) == 1


def test_similar_family_pairs_uses_cosine():
    vectors = {'a': [1.0, 0.0], 'b': [2.0, 0.1], 'c': [0.0, 1.0]}
    assert [(a, b) for a, b, _ in similar_family_pairs(vectors, 0.99)] == [('a', 'b')]
    assert similar_family_pairs(vectors, 0.0)[0][2] == pytest.approx(0.9988, abs=1e-4)


def test_family_representatives_picks_most_common_wording():
    family = question_families([HISTORY, HISTORY, HISTORY_TYPOS])
    assert family_representatives([HISTORY, HISTORY, HISTORY_TYPOS], family) == {family[normalize(HISTORY)]: HISTORY}


def test_apply_merge_groups_and_clean_with_given_families():
    family = apply_merge_groups(question_families([HISTORY, REWORDED, ECONOMY]), [[HISTORY, REWORDED]])
    kept, _ = clean([row(1, question=HISTORY), row(2, question=REWORDED), row(3, question=ECONOMY)], family=family)
    groups = {r['essay_id']: r['group'] for r in kept}
    assert groups['1'] == groups['2'] != groups['3']
    assert audit([row(1, question=HISTORY), row(2, question=REWORDED)], family=family)['question_families'] == 1
    with pytest.raises(ValueError, match='not in the data'): apply_merge_groups(family, [[HISTORY, 'An unseen prompt']])


def test_clean_quarantines_removed_rows_and_reviewed_exclusions():
    quarantine = []
    kept, removed = clean([row(1), row(2), row(3, tr=6.5), row(4, essay='Essay number 1 text!')],
                          exclude={'2': 'answers a different question'}, quarantine=quarantine)
    assert [r['essay_id'] for r in kept] == ['1']
    assert removed == {'reviewed_exclusion': 1, 'half_band_criterion': 1, 'duplicate_essay': 1}
    assert [(q['essay_id'], q['quarantine_reason']) for q in quarantine] == [
        ('2', 'reviewed_exclusion'), ('3', 'half_band_criterion'), ('4', 'duplicate_essay')]
    assert quarantine[0]['note'] == 'answers a different question'


def test_alignment_review_flags_essays_closer_to_another_prompt():
    records = [{'essay_id': 'a'}, {'essay_id': 'b'}, {'essay_id': 'c'}]
    own = {'a': 0.80, 'b': 0.50, 'c': 0.60}
    other = {'a': ('f2', 0.60), 'b': ('f3', 0.70), 'c': ('f2', 0.62)}
    assert [f['essay_id'] for f in alignment_review(records, own, other)] == ['b', 'c']
    flagged = alignment_review(records, own, other, margin=0.1)
    assert [(f['essay_id'], f['gap'], f['closest_other_family']) for f in flagged] == [('b', 0.2, 'f3')]


def test_frozen_split_ids_detect_changes():
    splits = {'train': [{'essay_id': '2'}, {'essay_id': '1'}], 'val': [{'essay_id': '3'}], 'test': [{'essay_id': '4'}]}
    ids = split_ids(splits)
    assert ids == {'train': ['1', '2'], 'val': ['3'], 'test': ['4']}
    assert frozen_differences(ids, ids) == {}
    moved = {'train': ['1'], 'val': ['3', '2'], 'test': ['4']}
    assert frozen_differences(moved, ids) == {'train': {'added': 0, 'missing': 1}, 'val': {'added': 1, 'missing': 0}}
