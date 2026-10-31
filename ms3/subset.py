"""Frozen training-only sample with explicit coverage of every observed criterion band."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

CRITERIA = ('TR', 'CC', 'LR', 'GRA')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(rows, size, seed=215, minimum_per_band=8):
    if len({r['id'] for r in rows}) != len(rows) or not 0 < size <= len(rows):
        raise ValueError('Require unique training IDs and a valid sample size')
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest())
    chosen = set()
    for criterion in CRITERIA:
        strata = defaultdict(list)
        for row in ordered:
            strata[row['labels'][criterion]].append(row)
        for band in sorted(strata):
            chosen.update(r['id'] for r in strata[band][:minimum_per_band])
    if len(chosen) > size:
        raise ValueError('Sample too small to preserve the minimum criterion-band coverage')
    # Preserve the remaining pool's half-band distribution of mean criterion labels.
    groups = defaultdict(list)
    for row in ordered:
        if row['id'] not in chosen:
            band = math.floor(sum(row['labels'][c] for c in CRITERIA) / 2 + .5) / 2
            groups[band].append(row)
    remaining = size - len(chosen)
    total = sum(map(len, groups.values()))
    exact = {k: remaining * len(v) / total for k, v in groups.items()} if total else {}
    allocations = {k: math.floor(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - allocations[k]), k))[:remaining-sum(allocations.values())]:
        allocations[k] += 1
    for k, n in allocations.items():
        chosen.update(r['id'] for r in groups[k][:n])
    result = [r for r in ordered if r['id'] in chosen]
    assert len(result) == size
    counts = lambda records: {c: {str(k): v for k, v in sorted(Counter(r['labels'][c] for r in records).items())} for c in CRITERIA}
    before, after = counts(rows), counts(result)
    assert all(after[c].get(k, 0) >= min(minimum_per_band, n) for c in CRITERIA for k, n in before[c].items())
    return result, {'method': 'Training-only rare-band coverage, then proportional half-band mean-label strata',
        'seed': seed, 'pool_records': len(rows), 'selected_records': len(result),
        'minimum_per_criterion_band': minimum_per_band,
        'coverage_rule': 'At least min(8, available) rows for every numeric band observed in each criterion',
        'pool_criterion_band_counts': before, 'selected_criterion_band_counts': after,
        'selected_id_sha256': hashlib.sha256('\n'.join(r['id'] for r in result).encode()).hexdigest(),
        'limitation': 'Coverage is limited to bands present in the isolated training pool; no synthetic missing labels.'}


def apply(data, config):
    data = Path(data)
    plan = config['training_subset']
    if digest(data / 'train.jsonl') != plan['pool_sha256']:
        raise ValueError('Training pool fingerprint mismatch')
    frozen = {s: digest(data / (s + '.jsonl')) for s in ('validation', 'test')}
    rows = [json.loads(line) for line in (data / 'train.jsonl').read_text().splitlines() if line]
    selected, report = select(rows, config['train_limit'], config['seed'], plan['minimum_per_band'])
    content = ''.join(json.dumps(r) + '\n' for r in selected)
    selected_sha = hashlib.sha256(content.encode()).hexdigest()
    if config.get('expected_training_sha256') and selected_sha != config['expected_training_sha256']:
        raise ValueError('Selected training fingerprint mismatch')
    audit = json.loads((data / 'audit.json').read_text())
    audit.update(training_pool_sha256=plan['pool_sha256'], train_sha256=selected_sha, training_subset=report)
    audit['counts']['train'] = len(selected)
    (data / 'train.jsonl').write_text(content)
    (data / 'audit.json').write_text(json.dumps(audit, indent=2))
    assert frozen == {s: digest(data / (s + '.jsonl')) for s in frozen}
    return {**report, 'pool_sha256': plan['pool_sha256'], 'train_sha256': selected_sha,
            'frozen_validation_sha256': frozen['validation'], 'frozen_test_sha256': frozen['test']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--config', required=True)
    args = p.parse_args()
    print(json.dumps(apply(args.data, json.loads(Path(args.config).read_text()))))


if __name__ == '__main__':
    main()
