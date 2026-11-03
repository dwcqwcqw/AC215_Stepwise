"""MS3 essay data: schema checks, audit, cleaning and prompt-grouped splits.

Pure Python (no pandas), so the rules are unit-tested with the existing suite.
The dataset is a training candidate only; it never enters the official rubric index.
"""
import hashlib
import re
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP

# Dataset column -> Stepwise criterion. The source names the first criterion
# "task_achievement" (the Task 1 name); every essay answers a Task 2 question,
# so it is mapped to Task Response. The audit records this assumption.
SCORE_COLUMNS = {
    'TR': 'task_achievement_band',
    'CC': 'coherence_cohesion_band',
    'LR': 'lexical_resource_band',
    'GRA': 'grammatical_range_band',
}
REQUIRED_COLUMNS = ['essay_id', 'topic', 'question', 'essay_text', 'overall_band', *SCORE_COLUMNS.values()]
SPLITS = ('train', 'val', 'test')


def normalize(text) -> str:
    """Lower-case letters and digits only: catches copies that differ in spacing or punctuation."""
    return re.sub(r'[^a-z0-9]+', ' ', str(text or '').lower()).strip()


def half_up(value: float) -> float:
    """Nearest half band, .25 and .75 rounding up (as the app's score_summary)."""
    return float((Decimal(str(value)) * 2).quantize(Decimal('1'), rounding=ROUND_HALF_UP) / 2)


def _char_ngrams(text: str, n: int = 4) -> set:
    joined = text.replace(' ', '')
    return {joined[i:i + n] for i in range(len(joined) - n + 1)} or {joined}


def question_families(questions, threshold=0.5) -> dict:
    """Group question texts that are the same prompt typed differently (typos, small rewordings).

    Question texts were typed by users, so one prompt appears in hundreds of variants.
    Similarity is the Jaccard overlap of character 4-grams (spaces removed), which tolerates
    typos; texts at or above `threshold` are linked, and linked texts form one family
    (single linkage). 0.5 was chosen on this dataset: it gives about 140 families (the card
    lists 128 prompts); at 0.45 different prompts start to chain together.
    Returns {normalised question: family ID}.
    """
    texts = sorted({normalize(q) for q in questions})
    grams = [_char_ngrams(t) for t in texts]
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = grams[i], grams[j]
            if min(len(a), len(b)) < threshold * max(len(a), len(b)): continue   # cannot reach the threshold
            if len(a & b) >= threshold * len(a | b): parent[root(i)] = root(j)
    members = {}
    for i, text in enumerate(texts): members.setdefault(root(i), []).append(text)
    # The family ID is a hash of its alphabetically first text, so it does not depend on processing order.
    return {text: hashlib.sha256(group[0].encode()).hexdigest()[:16] for group in members.values() for text in group}


def merge_families(family: dict, pairs) -> dict:
    """Merge families given as pairs of family IDs (transitively); returns a new {text: family ID}.

    A merged family's ID is again the hash of its alphabetically first text, so it is order-independent.
    """
    parent = {f: f for f in set(family.values())}

    def root(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]; f = parent[f]
        return f

    for a, b in pairs: parent[root(a)] = root(b)
    members = {}
    for text in sorted(family): members.setdefault(root(family[text]), []).append(text)
    return {text: hashlib.sha256(group[0].encode()).hexdigest()[:16] for group in members.values() for text in group}


def family_representatives(questions, family: dict) -> dict:
    """{family ID: its most common wording} (whitespace collapsed, original case), e.g. for embedding."""
    wordings = {}
    for q in questions:
        wordings.setdefault(family[normalize(q)], Counter())[' '.join(str(q).split())] += 1
    return {f: c.most_common(1)[0][0] for f, c in sorted(wordings.items())}


def similar_family_pairs(vectors: dict, threshold: float) -> list:
    """Pairs of families whose embedding vectors have cosine similarity >= threshold: [(id_a, id_b, cosine)].

    Catches rewordings of one prompt that share too few characters for question_families.
    """
    ids = sorted(vectors)
    unit = {}
    for f in ids:
        length = sum(x * x for x in vectors[f]) ** 0.5 or 1.0
        unit[f] = [x / length for x in vectors[f]]
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            cosine = sum(x * y for x, y in zip(unit[a], unit[b]))
            if cosine >= threshold: pairs.append((a, b, round(cosine, 4)))
    return pairs


def apply_merge_groups(family: dict, groups) -> dict:
    """Apply reviewed merges: each group is a list of question texts that must form one family.

    Stops if a listed text is not in the data, so the reviewed list cannot silently go stale.
    """
    pairs = []
    for group in groups:
        ids = []
        for text in group:
            key = normalize(text)
            if key not in family: raise ValueError(f'Prompt merge list names a question not in the data: {text[:80]}')
            ids.append(family[key])
        pairs += [(ids[0], other) for other in ids[1:]]
    return merge_families(family, pairs)


def check_schema(columns) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing: raise ValueError(f'Essay dataset is missing columns: {missing}')


def _scores(row):
    return {code: row.get(column) for code, column in SCORE_COLUMNS.items()}


def _valid_band(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 9


def audit(rows, *, question_similarity=0.5, family=None) -> dict:
    """Facts about the raw data; nothing is removed here. `family` ({text: family ID}) overrides the grouping."""
    scores = [_scores(r) for r in rows]
    families = Counter()
    if family is None and question_similarity:
        family = question_families([r.get('question') for r in rows], question_similarity)   # computed once
    if family is not None:
        families = Counter(family[normalize(r.get('question'))] for r in rows)
    complete = [s for s in scores if all(_valid_band(v) for v in s.values())]
    half = [s for s in complete if any(float(v) % 1 for v in s.values())]
    consistent = sum(1 for r, s in zip(rows, scores) if all(_valid_band(v) for v in s.values())
                     and half_up(sum(float(v) for v in s.values()) / 4) == float(r.get('overall_band')))
    essays = Counter(normalize(r.get('essay_text')) for r in rows)
    questions = Counter(normalize(r.get('question')) for r in rows)
    words = sorted(len(str(r.get('essay_text') or '').split()) for r in rows)
    return {
        'rows': len(rows),
        'missing_text': sum(1 for r in rows if not str(r.get('essay_text') or '').strip() or not str(r.get('question') or '').strip()),
        'invalid_scores': len(rows) - len(complete),
        'half_band_criterion_rows': len(half),
        'half_band_by_criterion': {c: sum(1 for s in complete if float(s[c]) % 1) for c in SCORE_COLUMNS},
        'overall_matches_criteria_mean': consistent,
        'overall_mismatch': len(complete) - consistent,
        'duplicate_essays_normalized': sum(n - 1 for n in essays.values() if n > 1),
        'distinct_questions_normalized': len(questions),
        'largest_question_groups': [n for _, n in questions.most_common(5)],
        'question_families': len(families),
        'largest_question_families': [n for _, n in families.most_common(5)],
        'topics': len({r.get('topic') for r in rows}),
        'word_count': {'min': words[0], 'median': words[len(words) // 2], 'max': words[-1]} if words else {},
        'score_values': {c: sorted({float(s[c]) for s in complete}) for c in SCORE_COLUMNS},
        'criterion_mapping': 'task_achievement_band -> TR (Task 2 essays; the column uses the Task 1 name)',
    }


def clean(rows, *, drop_half_bands=True, question_similarity=0.5, family=None, exclude=None,
          quarantine=None) -> tuple[list[dict], dict]:
    """Return training records and the count removed by each rule, in order.

    Each record's `group` identifies its question family, so the split keeps every variant of a prompt
    in one split. `family` ({text: family ID}, e.g. after meaning-based and reviewed merges) is used if
    given; otherwise question_families(question_similarity); question_similarity=None groups identical
    texts only. `exclude` ({essay ID: reason}) removes reviewed essays, e.g. confirmed question-essay
    mismatches. If `quarantine` is a list, every removed row is appended to it with its reason.
    """
    removed = Counter(); kept = []; seen = set(); exclude = exclude or {}
    for r in rows:
        essay = str(r.get('essay_text') or '').strip(); question = str(r.get('question') or '').strip()
        scores = _scores(r); key = normalize(essay)
        if not essay or not question: reason = 'missing_text'
        elif str(r.get('essay_id')) in exclude: reason = 'reviewed_exclusion'
        elif not all(_valid_band(v) for v in scores.values()): reason = 'invalid_scores'
        # Official criterion scores are whole bands; half-band criterion labels are not
        # IELTS-shaped and are excluded by default (decision recorded in the manifest).
        elif drop_half_bands and any(float(v) % 1 for v in scores.values()): reason = 'half_band_criterion'
        elif key in seen: reason = 'duplicate_essay'
        else: reason = None
        if reason:
            removed[reason] += 1
            if quarantine is not None:
                quarantine.append({**r, 'quarantine_reason': reason, 'note': exclude.get(str(r.get('essay_id')), '')})
            continue
        seen.add(key)
        labels = {c: float(v) for c, v in scores.items()}
        kept.append({
            'essay_id': str(r['essay_id']), 'topic': str(r.get('topic') or ''), 'question': question, 'essay': essay,
            'group': hashlib.sha256(normalize(question).encode()).hexdigest()[:16],
            'scores': labels, 'overall': half_up(sum(labels.values()) / 4),
            'overall_listed': float(r['overall_band']), 'word_count': len(essay.split()),
        })
    if family is None and question_similarity:
        family = question_families([r['question'] for r in kept], question_similarity)
    if family is not None:
        for record in kept: record['group'] = family[normalize(record['question'])]
    return kept, dict(removed)


def split(records, *, seed=215, fractions=(0.8, 0.1, 0.1), max_eval_group_share=0.02) -> dict:
    """Assign whole question groups to train/val/test, so no question is in two splits.

    Groups are ordered by a seeded hash (deterministic on any machine). Test and
    validation are filled first up to their target size; groups larger than
    max_eval_group_share of the data always go to train, so one prompt cannot
    dominate evaluation.
    """
    if abs(sum(fractions) - 1) > 1e-9: raise ValueError('Split fractions must sum to 1')
    groups = {}
    for record in records: groups.setdefault(record['group'], []).append(record)
    order = sorted(groups, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    total = len(records); cap = max_eval_group_share * total
    target = {'test': fractions[2] * total, 'val': fractions[1] * total}
    result = {name: [] for name in SPLITS}
    for group in order:
        members = groups[group]
        destination = 'train'
        if len(members) <= cap:
            for name in ('test', 'val'):
                if len(result[name]) + len(members) <= target[name]: destination = name; break
        result[destination].extend(members)
    for name in SPLITS: result[name].sort(key=lambda r: (r['group'], r['essay_id']))
    return result


def alignment_review(records, own: dict, best_other: dict, margin=0.0) -> list:
    """Essays that look closer to another prompt than to their own question: possible question-essay mismatches.

    own: {essay ID: cosine of the essay to its own question}; best_other: {essay ID: (family ID, cosine)} for the
    closest other prompt family. An essay is flagged when that prompt is at least `margin` closer. Flags are for
    review only; confirmed mismatches are excluded through a reviewed list. Largest gap first.
    """
    flagged = []
    for r in records:
        family, other = best_other[r['essay_id']]
        gap = other - own[r['essay_id']]
        if gap >= margin:
            flagged.append({'essay_id': r['essay_id'], 'gap': round(gap, 4), 'own_similarity': round(own[r['essay_id']], 4),
                            'closest_other_family': family, 'closest_other_similarity': round(other, 4)})
    return sorted(flagged, key=lambda f: (-f['gap'], f['essay_id']))


def split_ids(splits) -> dict:
    """{split: sorted essay IDs}: the frozen form of a split, small enough to commit (no essay text)."""
    return {name: sorted(r['essay_id'] for r in splits[name]) for name in SPLITS}


def frozen_differences(ids: dict, frozen: dict) -> dict:
    """Essays added to or missing from each split compared with the frozen IDs; empty if identical."""
    differences = {}
    for name in SPLITS:
        now, then = set(ids.get(name, [])), set(frozen.get(name, []))
        if now != then: differences[name] = {'added': len(now - then), 'missing': len(then - now)}
    return differences


def check_split(splits) -> None:
    """No essay or question group may appear in more than one split."""
    seen_groups = {}; seen_ids = set()
    for name, rows in splits.items():
        for r in rows:
            if r['essay_id'] in seen_ids: raise ValueError(f"Essay {r['essay_id']} appears in two splits")
            seen_ids.add(r['essay_id'])
            if seen_groups.setdefault(r['group'], name) != name: raise ValueError('A question group appears in two splits')
