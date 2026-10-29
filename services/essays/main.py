"""MS3 essay data: fetch the pinned candidate dataset, audit it, clean it and split it by question.

Never part of `make run`: the official rubric pipeline does not read this data.
"""
import json
import os
import urllib.request
from pathlib import Path
import pyarrow.parquet as pq
from shared.common import DATA, ARTIFACTS, digest, jsonl, log, read_json, write_json
from shared.ms3_data import SPLITS, audit, check_schema, check_split, clean, split

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT/'data/ms3/sources.lock.json'
OUT = DATA/'ms3'


def collect(source):
    path = OUT/'raw'/source['filename']
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        try:
            with urllib.request.urlopen(urllib.request.Request(source['url'], headers={'User-Agent': 'stepwise-ms3'}), timeout=120) as response:
                payload = response.read()
        except OSError as error:
            raise RuntimeError(f"Could not download {source['id']}. Download {source['url']} and place it at "
                               f"runtime/data/ms3/raw/{source['filename']}; its locked SHA-256 will still be checked.") from error
        temporary = path.with_suffix('.part'); temporary.write_bytes(payload); temporary.replace(path)
    if digest(path.read_bytes()) != source['sha256']:
        raise ValueError(f"Source changed: {source['id']}; audit before updating the lock.")
    log('essay_source_verified', source_id=source['id'], sha256=source['sha256'], bytes=path.stat().st_size)
    return path


def main():
    lock = read_json(LOCK)
    if len(lock['sources']) != 1: raise ValueError('Expected exactly one MS3 training candidate source')
    source = lock['sources'][0]
    table = pq.read_table(collect(source))
    check_schema(table.column_names)
    rows = table.select([c for c in table.column_names if c not in ('gpt_advices', 'gpt_positive_highlights')]).to_pylist()
    drop_half = os.getenv('MS3_DROP_HALF_BANDS', '1') != '0'
    seed = int(os.getenv('MS3_SPLIT_SEED', '215'))
    similarity = float(os.getenv('MS3_QUESTION_SIMILARITY', '0.5')) or None   # 0 groups identical texts only
    facts = audit(rows, question_similarity=similarity)
    records, removed = clean(rows, drop_half_bands=drop_half, question_similarity=similarity)
    splits = split(records, seed=seed)
    check_split(splits)
    files = {}
    for name in SPLITS:
        jsonl(OUT/'processed'/f'{name}.jsonl', splits[name])
        files[name] = {'rows': len(splits[name]), 'question_families': len({r['group'] for r in splits[name]}),
                       'sha256': digest((OUT/'processed'/f'{name}.jsonl').read_bytes())}
    receipt = {k: source[k] for k in ('id', 'url', 'sha256', 'revision', 'filename')}
    rules = {'drop_half_band_criterion_labels': drop_half, 'drop_duplicate_essays': 'normalized text',
             'question_grouping': (f'question families: character 4-gram Jaccard >= {similarity}, single linkage'
                                   if similarity else 'identical normalised question text'),
             'split': 'whole question families, seeded hash order, test and val filled first',
             'max_eval_group_share': 0.02, 'fractions': [0.8, 0.1, 0.1], 'seed': seed,
             'labels': 'TR, CC, LR, GRA whole bands; overall = half-up mean of the four'}
    manifest = {
        'source_snapshot': digest(json.dumps(receipt, sort_keys=True).encode())[:16],
        'source': receipt,
        'training_approved': bool(source.get('training_approved', False)),
        'rules': rules, 'removed': removed, 'kept': len(records), 'splits': files,
    }
    manifest['split_snapshot'] = digest(json.dumps({k: v['sha256'] for k, v in files.items()}, sort_keys=True).encode())[:16]
    write_json(OUT/'processed/audit.json', facts)
    write_json(OUT/'processed/manifest.json', manifest)
    write_json(ARTIFACTS/'ms3_data_quality.json', {'audit': facts, 'manifest': manifest})
    log('essays_complete', kept=len(records), removed=removed, splits={k: v['rows'] for k, v in files.items()},
        source_snapshot=manifest['source_snapshot'], split_snapshot=manifest['split_snapshot'],
        training_approved=manifest['training_approved'])


if __name__ == '__main__': main()
