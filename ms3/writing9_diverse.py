"""Auditable Task-2 filtering and diversity sampling before any model evaluation."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import re

from .data import CRITERIA, normalize, digest
from .validation import records_digest
from .writing9_download import REVISION, REPO

FIELDS = ('band_task', 'band_coherence', 'band_lexical', 'band_grammar')
TASK1 = re.compile(r'\b(chart|charts|chats below|graph|graphs|diagram|diagrams|digram|tables?|maps?|plans?|pictures?|pictuers?|layouts?|surveys? conducted|'
                   r'summarise|summarize|write (?:a |an )?(?:letter|email)|write to|your (?:friend|landlord|manager))\b', re.I)
TASK2_CUE = re.compile(r'\b(some people|some experts|others|believe|agree|disagree|opinion|discuss|advantages?|'
                      r'disadvantages?|benefits?|drawbacks?|what|why|how|should|explain|suggest|give reasons|to what extent)\b', re.I)
VISUAL_ESSAY = re.compile(r'\b(chart|graph|diagram|map|table|plans?)\b.{0,60}\b(shows?|illustrates?|depicts?|compares?|provides?)\b', re.I)


def is_task2(prompt, essay):
    return bool(TASK2_CUE.search(prompt)) and question_kind(prompt) != 'other_task2' and not (TASK1.search(prompt)
        or re.match(r'^dear\b', essay, re.I) or VISUAL_ESSAY.search(essay[:180]))
TOPICS = {
    'education': r'\b(school|schools|education|university|universities|students|teachers)\b',
    'technology': r'\b(technology|internet|computers|robots|online|digital)\b',
    'environment': r'\b(environment|pollution|climate|recycling|animals|wildlife)\b',
    'health': r'\b(health|healthy|obesity|hospitals|diet|medical|exercise)\b',
    'work_economy': r'\b(work|jobs|employment|salary|salaries|business|economy|money)\b',
    'society_family': r'\b(family|families|parents|children|elderly|society|gender)\b',
    'government_crime': r'\b(government|governments|crime|criminals|prison|law|taxes)\b',
    'transport_cities': r'\b(cars|transport|traffic|cities|urban|housing|buildings)\b',
    'culture_media': r'\b(culture|art|arts|music|media|advertising|television|news)\b',
    'travel_global': r'\b(tourism|tourists|travel|international|foreign|countries|global)\b',
}


def load_rows(path):
    # JSONL is delimited by LF, not by Unicode line separators inside essay text.
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def question_kind(prompt):
    s = prompt.casefold()
    if 'both views' in s or 'both these views' in s:
        return 'discussion'
    if 'advantages' in s or 'benefits' in s and 'drawbacks' in s:
        return 'advantages_disadvantages'
    if re.search(r'\b(solutions?|solve|measures|causes?|reasons)\b', s) and re.search(r'\b(problems?|why|reasons?|causes?)\b', s):
        return 'causes_solutions_or_two_questions'
    if re.search(r'agree|disagree|opinion|positive|negative|do you think|discuss|\bshould\b', s):
        return 'opinion'
    return 'other_task2'


def topic(prompt):
    matches = [(len(re.findall(pattern, prompt, re.I)), name) for name, pattern in TOPICS.items()]
    n, name = max(matches)
    return name if n else 'other'


def label_values(raw):
    values = [raw.get(k) for k in FIELDS]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or not 0 <= v <= 9 or v*2 != round(v*2) for v in values):
        raise ValueError('Missing or invalid four-criterion label')
    return dict(zip(CRITERIA, map(float, values)))


def profile(rows):
    return {'records': len(rows), 'families': len({r['family'] for r in rows}),
        'largest_family': max(Counter(r['family'] for r in rows).values(), default=0),
        'criterion_bands': {c: dict(sorted(Counter(r['labels'][c] for r in rows).items())) for c in CRITERIA},
        'question_kind': dict(Counter(r['question_kind'] for r in rows)),
        'topic': dict(Counter(r['topic'] for r in rows)),
        'length_bucket': dict(Counter(r['length_bucket'] for r in rows))}


def diverse_sample(rows, size, family_cap):
    """Deterministic diminishing-return coverage; never uses model outputs."""
    def features(r):
        return [(('band', c, r['labels'][c]), 1.) for c in CRITERIA]+[
            (('kind', r['question_kind']), .8), (('topic', r['topic']), .8),
            (('length', r['length_bucket']), .5), (('family', r['family']), 1.)]
    rows = sorted(rows, key=lambda r: digest('215:'+r['id']))
    fs = [features(r) for r in rows]
    counts, families = Counter(), Counter()
    heap = [(-sum(w for _, w in f), i) for i, f in enumerate(fs)]
    heapq.heapify(heap)
    result = []
    while heap and len(result) < size:
        _, i = heapq.heappop(heap)
        r = rows[i]
        if families[r['family']] >= family_cap:
            continue
        score = sum(w/(1+counts[k]) for k, w in fs[i])
        if heap and score < -heap[0][0]-1e-12:
            heapq.heappush(heap, (-score, i))
            continue
        result.append(r)
        families[r['family']] += 1
        counts.update(k for k, _ in fs[i])
    if len(result) != size:
        raise ValueError(f'Insufficient eligible diversity: {len(result)} / {size}')
    return result


def prompt_groups(keys):
    from datasketch import MinHash, MinHashLSH
    keys = sorted(set(keys))
    parent = list(range(len(keys)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    index = MinHashLSH(threshold=.65, num_perm=64)
    tokens = []
    for i, key in enumerate(keys):
        current = set(key.split())
        m = MinHash(num_perm=64, seed=215)
        m.update_batch([t.encode() for t in sorted(current)])
        for j in index.query(m):
            other = tokens[j]
            if len(current & other)/max(1, len(current | other)) >= .8:
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
        index.insert(i, m)
        tokens.append(current)
        if i and i % 10000 == 0:
            print(json.dumps({'event': 'prompt_grouping', 'completed': i, 'unique_prompts': len(keys)}), flush=True)
    return {k: digest(keys[root(i)]) for i, k in enumerate(keys)}


def remove_cross_split_near_essays(splits):
    from datasketch import MinHash, MinHashLSH
    index = MinHashLSH(threshold=.65, num_perm=64)
    seen, assignments, excluded = [], [], Counter()
    result = {k: [] for k in splits}
    # Protect the independent test first, then development; never drop a test
    # because of model error. Remove matching training/development records.
    for split in ('test', 'validation', 'train'):
        for row in splits[split]:
            words = normalize(row['essay']).split()
            shingles = {' '.join(words[i:i+5]) for i in range(len(words)-4)}
            m = MinHash(num_perm=64, seed=215)
            m.update_batch([s.encode() for s in sorted(shingles)])
            overlap = False
            for j in index.query(m):
                if assignments[j] == split:
                    continue
                if len(shingles & seen[j])/max(1, len(shingles | seen[j])) >= .8:
                    overlap = True
                    break
            if overlap:
                excluded[split] += 1
                continue
            index.insert(len(seen), m)
            seen.append(shingles)
            assignments.append(split)
            result[split].append(row)
    return result, dict(excluded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='runtime/ms3/writing9-diverse-20261102')
    args = p.parse_args()
    root = Path(args.root)
    out = root/'data'
    out.mkdir(parents=True, exist_ok=False)
    source_lock = json.loads((root/'source/source-lock.json').read_text())
    historical = []
    for split in ('train', 'validation', 'test'):
        historical += load_rows(Path('runtime/ms3/formal-data')/(split+'.jsonl'))
    historical_keys = {normalize(r['prompt']) for r in historical}
    historical_ids = {r['id'] for r in historical}
    historical_ids.update(r['id'] for r in json.loads(Path('data/ms3/exclusions.json').read_text())['records'])
    historical_essays = {digest(normalize(r['essay'])) for r in historical}
    rejected, loaded, seen, conflicts, duplicate_ids = Counter(), [], {}, set(), set()
    raw_count, ids = 0, set()
    for original_split in ('train', 'test'):
        source = root/'source'/(original_split+'.jsonl')
        expected = source_lock['files']['data/'+original_split+'.jsonl']['sha256']
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError('Pinned source hash mismatch')
        with source.open() as f:
            for line in f:
                raw = json.loads(line)
                raw_count += 1
                essay_id = str(raw.get('id') or '')
                if essay_id in ids:
                    duplicate_ids.add(essay_id)
                ids.add(essay_id)
                prompt, essay = str(raw.get('question') or '').strip(), str(raw.get('essay') or '').strip()
                if not is_task2(prompt, essay):
                    rejected['non_task2_or_ambiguous_prompt'] += 1
                    continue
                if len(normalize(prompt).split()) < 6 or not 100 <= len(essay.split()) <= 650:
                    rejected['text_length_outside_scope'] += 1
                    continue
                try:
                    labels = label_values(raw)
                except ValueError:
                    rejected['invalid_four_scores'] += 1
                    continue
                key, eh = normalize(prompt), digest(normalize(essay))
                if eh in seen:
                    rejected['duplicate_essay'] += 1
                    if labels != seen[eh]['labels']:
                        conflicts.add(eh)
                    continue
                wc = len(essay.split())
                row = {'id': essay_id, 'prompt': prompt, 'essay': essay, 'labels': labels,
                    'essay_hash': eh, 'prompt_key': key, 'question_kind': question_kind(prompt),
                    'topic': topic(prompt), 'length_bucket': '100-199' if wc < 200 else '200-299' if wc < 300 else '300-399' if wc < 400 else '400-650',
                    'source_split': original_split, 'reported_question_type': raw.get('question_type'),
                    'overall_reference': raw.get('band_overall')}
                seen[eh] = row
                loaded.append(row)
    groups = prompt_groups([r['prompt_key'] for r in loaded]+list(historical_keys))
    historical_families = {groups[k] for k in historical_keys}
    clean, pools = [], {k: [] for k in ('train', 'validation', 'test')}
    for row in loaded:
        family = groups[row.pop('prompt_key')]
        if row['essay_hash'] in conflicts or row['id'] in duplicate_ids:
            rejected['conflicting_duplicate_or_nonunique_id'] += 1
            continue
        if family in historical_families or row['id'] in historical_ids or row['essay_hash'] in historical_essays:
            rejected['historical_record_or_prompt_family'] += 1
            continue
        row['family'] = family
        fraction = int(digest('new215:'+family)[:8], 16)/2**32
        split = 'train' if fraction < .8 else 'validation' if fraction < .9 else 'test'
        pools[split].append(row)
        clean.append(row)
    print(json.dumps({'event': 'candidate_pool', 'raw': raw_count,
        'eligible': len(clean), 'pool_sizes': {s: len(v) for s, v in pools.items()},
        'rejected': dict(rejected)}), flush=True)
    # Leave enough reserve to replenish rows removed by cross-split essay checks.
    selected = {s: diverse_sample(pools[s], n, cap) for s, n, cap in
                [('train', 5120, 4), ('validation', 320, 1), ('test', 80, 1)]}
    from transformers import AutoTokenizer
    from .encoder_probe import MODEL, REVISION as ENCODER_REVISION
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=ENCODER_REVISION, local_files_only=True)
    context_excluded = {}
    for split, rows in selected.items():
        encoded = tokenizer([r['prompt'] for r in rows], [r['essay'] for r in rows],
                            padding=False, truncation=False)
        selected[split] = [r for r, ids in zip(rows, encoded['input_ids']) if len(ids) <= 1536]
        context_excluded[split] = len(rows)-len(selected[split])
    selected, near_excluded = remove_cross_split_near_essays(selected)
    target_sizes = {'train': 4096, 'validation': 256, 'test': 64}
    selected = {s: diverse_sample(v, target_sizes[s], 4 if s == 'train' else 1)
                for s, v in selected.items()}
    # Nested training sizes; independent development/test stay fixed.
    selected['train-pilot'] = diverse_sample(selected['train'], 1024, 2)
    split_families = {s: {r['family'] for r in selected[s]} for s in target_sizes}
    if any(split_families[a] & split_families[b] for a, b in
           [('train', 'validation'), ('train', 'test'), ('validation', 'test')]):
        raise ValueError('Family leakage')
    audit = {'source_dataset': REPO, 'revision': REVISION, 'source_lock': source_lock,
        'preparation_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'raw_records': raw_count, 'eligible_records': len(clean), 'rejected': dict(rejected),
        'conflicting_essay_hashes': len(conflicts), 'duplicate_source_ids': len(duplicate_ids),
        'cross_split_near_essay_exclusions': near_excluded,
        'full_context_limit': 1536, 'context_excluded_before_final_sampling': context_excluded,
        'near_duplicate_search': 'Seeded 64-permutation MinHash LSH candidates, exact token/shingle Jaccard >= 0.8; approximate candidate recall is not a proof of zero semantic duplicates',
        'historical_exclusion': 'All prior corpus IDs, normalized essay hashes and exact/LSH-near prompt families',
        'selection': 'Diminishing-return four-band, inferred task-type, keyword-topic, length and family coverage; no model predictions',
        'task_scope': 'Conservative explicit opinion/discussion/advantages-disadvantages/causes-solutions prompts; ambiguous titles and personal anecdote tasks excluded',
        'split': 'Fresh deterministic 80/10/10 prompt-family pools, regrouping original source splits',
        'label_scope': 'Four Writing9 site scores; not certified examiner labels',
        'synthetic_used': False, 'score_based_extreme_exclusion': False,
        'test_scope': 'Diversity challenge, one essay per family; not prevalence-weighted population accuracy',
        'test_sealed': True, 'test_predictions_observed': False,
        'success_target': {'relative_mae_reduction_vs_same_gemini': .10,
            'absolute_mae_reduction': .15, 'paired_family_95_interval_lower_above': 0,
            'maximum_any_criterion_mae_regression': .10}, 'splits': {}}
    for split, rows in selected.items():
        path = out/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r, ensure_ascii=True)+'\n' for r in rows))
        audit['splits'][split] = {**profile(rows), 'records_sha256': records_digest(rows),
            'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (out/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps({'event': 'diverse_data_ready', 'splits': {s: profile(r) for s, r in selected.items()}}), flush=True)


if __name__ == '__main__':
    main()
