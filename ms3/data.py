"""Prepare candidate essay data without leaking labels or prompt families into inputs."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

FIELDS = ('task_achievement_band', 'coherence_cohesion_band',
          'lexical_resource_band', 'grammatical_range_band')
CRITERIA = ('TR', 'CC', 'LR', 'GRA')


def normalize(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', str(text)).casefold()))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(rows, seed=215, threshold=.85, quarantined_ids=()):
    """Group near-identical prompts and essays before deterministic group splitting.

    Candidate labels are third-party scores, not verified examiner ground truth.
    Advice and highlights are excluded entirely from model inputs and targets.
    """
    clean, rejected, seen = [], Counter(), set()
    for row in sorted(rows, key=lambda r: str(r.get('essay_id', ''))):
        prompt, essay = str(row.get('question') or '').strip(), str(row.get('essay_text') or '').strip()
        if len(normalize(prompt).split()) < 5 or len(normalize(essay).split()) < 30:
            rejected['short_or_missing_text'] += 1
            continue
        try:
            labels = [float(row[k]) for k in FIELDS]
            if any(not math.isfinite(v) or not 0 <= v <= 9 or v * 2 != round(v * 2) for v in labels):
                raise ValueError('Invalid band')
        except (KeyError, ValueError, TypeError):
            rejected['invalid_label'] += 1
            continue
        essay_hash = digest(normalize(essay))
        if essay_hash in seen:
            rejected['duplicate_essay'] += 1
            continue
        seen.add(essay_hash)
        clean.append({'id': str(row['essay_id']), 'prompt': prompt, 'essay': essay,
                      'labels': dict(zip(CRITERIA, labels)), 'essay_hash': essay_hash,
                      'prompt_key': normalize(prompt)})
    parent = list(range(len(clean)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    # First group exact normalized prompts. Then merge near-identical prompts.
    prompts = {}
    for i, row in enumerate(clean):
        key = row['prompt_key']
        if key in prompts:
            join(i, prompts[key])
        else:
            prompts[key] = i
    items = [(i, set(k.split())) for k, i in prompts.items()]
    for n, (i, tokens) in enumerate(items):
        for j, other in items[:n]:
            if len(tokens & other) / max(1, len(tokens | other)) >= threshold:
                join(i, j)
    # Near-duplicate essays can cross prompts: connect those groups as well.
    shingles = []
    postings = {}
    for i, row in enumerate(clean):
        words = normalize(row['essay']).split()
        current = {tuple(words[n:n + 5]) for n in range(len(words) - 4)}
        candidates = Counter(j for shingle in current for j in postings.get(shingle, ()))
        for j, intersection in candidates.items():
            if intersection / max(1, len(current) + len(shingles[j]) - intersection) >= threshold:
                join(i, j)
        shingles.append(current)
        for shingle in current:
            postings.setdefault(shingle, []).append(i)
    groups = {}
    for i, row in enumerate(clean):
        groups.setdefault(root(i), []).append(row)
    splits = {k: [] for k in ('train', 'validation', 'test')}
    quarantine = set(quarantined_ids)
    quarantined = []
    for group in groups.values():
        family = digest('|'.join(sorted(r['essay_hash'] for r in group)))
        fraction = int(digest(f'{seed}:{family}')[:8], 16) / 2**32
        split = 'train' if fraction < .8 else 'validation' if fraction < .9 else 'test'
        for row in group:
            row.pop('prompt_key')
            # Apply manual quarantine after group allocation so one reviewed record
            # cannot reshuffle previously reserved test families into training.
            if row['id'] in quarantine:
                quarantined.append(row['id'])
                continue
            splits[split].append({**row, 'family': family})
    return splits, {'seed': seed, 'near_duplicate_threshold': threshold,
                    'kept': len(clean) - len(quarantined), 'unique_before_quarantine': len(clean),
                    'rejected': dict(rejected),
                    'groups': len(groups), 'counts': {k: len(v) for k, v in splits.items()},
                    'quarantined_ids': quarantined,
                    'label_provenance': 'Writing9-derived third-party labels; not examiner-verified',
                    'input_fields': ['prompt', 'essay']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--exclusions', default='data/ms3/exclusions.json')
    args = parser.parse_args()
    import pyarrow.parquet as pq
    source = Path(args.source)
    rows = pq.read_table(source).to_pylist()
    exclusions = Path(args.exclusions)
    quarantine = [r['id'] for r in json.loads(exclusions.read_text())['records']] if exclusions.is_file() else []
    splits, audit = prepare(rows, quarantined_ids=quarantine)
    audit['exclusions_sha256'] = hashlib.sha256(exclusions.read_bytes()).hexdigest() if exclusions.is_file() else None
    if any(not split for split in splits.values()):
        raise ValueError('Empty split; review grouping or data before training')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    audit['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    for name, records in splits.items():
        path = output / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        audit[f'{name}_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
