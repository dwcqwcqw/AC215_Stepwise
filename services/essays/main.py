"""MS3 essay data: fetch the pinned candidate dataset, audit it, clean it and split it by question.

Never part of `make run`: the official rubric pipeline does not read this data.
"""
import json
import os
import urllib.request
from functools import lru_cache
from pathlib import Path
import pyarrow.parquet as pq
from shared.common import DATA, ARTIFACTS, digest, jsonl, log, read_json, write_json
from shared.ms3_data import (SPLITS, alignment_review, apply_merge_groups, audit, check_schema, check_split, clean,
                             family_representatives, frozen_differences, merge_families, normalize,
                             question_families, similar_family_pairs, split, split_ids)

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT/'data/ms3/sources.lock.json'
MERGES = ROOT/'data/ms3/prompt_merges.json'
EXCLUSIONS = ROOT/'data/ms3/essay_exclusions.json'
FROZEN = ROOT/'data/ms3/split_ids.json'
OUT = DATA/'ms3'
EMBEDDING_MODEL = 'BAAI/bge-small-en-v1.5'   # the MS2 rubric index model, so its download is shared


@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=EMBEDDING_MODEL, cache_dir=os.getenv('MODEL_CACHE', '/cache'))


def weights_sha256():
    weights = sorted(Path(os.getenv('MODEL_CACHE', '/cache')).rglob('*.onnx'))
    return digest(weights[0].read_bytes()) if weights else None


def prompt_families(questions, typo_threshold, meaning_threshold):
    """Three steps: typed variants (character overlap), rewordings (meaning), reviewed merges (file).

    Returns ({normalised question: family ID}, a record of each step for the manifest).
    """
    if typo_threshold:
        family = question_families(questions, typo_threshold)
    else:
        family = {t: digest(t.encode())[:16] for t in {normalize(q) for q in questions}}
    steps = {'typo': {'method': f'character 4-gram Jaccard >= {typo_threshold}, single linkage' if typo_threshold
                      else 'identical normalised text', 'families': len(set(family.values()))}}
    if meaning_threshold:
        representatives = family_representatives(questions, family)
        ids = list(representatives)
        vectors = {f: v.tolist() for f, v in zip(ids, embedder().embed([representatives[f] for f in ids]))}
        pairs = similar_family_pairs(vectors, meaning_threshold)
        family = merge_families(family, [(a, b) for a, b, _ in pairs])
        steps['meaning'] = {'method': f'cosine of {EMBEDDING_MODEL} embeddings >= {meaning_threshold}',
                            'weights_sha256': weights_sha256(),
                            'merged': [{'cosine': c, 'a': representatives[a][:90], 'b': representatives[b][:90]}
                                       for a, b, c in pairs],
                            'families': len(set(family.values()))}
    groups = read_json(MERGES)['groups'] if MERGES.exists() else []
    family = apply_merge_groups(family, [g['questions'] for g in groups])
    steps['reviewed'] = {'file': 'data/ms3/prompt_merges.json', 'groups': len(groups),
                         'reasons': [g['reason'] for g in groups], 'families': len(set(family.values()))}
    return family, steps


def alignment(records, margin):
    """Compare each essay with its own question and with every other prompt family (embedding cosine).

    Returns (flagged essays for review, summary for the manifest). Nothing is removed here.
    """
    import numpy as np

    def unit(matrix):
        matrix = np.asarray(matrix, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)

    representatives = family_representatives([r['question'] for r in records],
                                             {normalize(r['question']): r['group'] for r in records})
    families = sorted(representatives)
    questions = sorted({' '.join(r['question'].split()) for r in records})
    family_vectors = unit(list(embedder().embed([representatives[f] for f in families])))
    question_vectors = dict(zip(questions, unit(list(embedder().embed(questions)))))
    essay_vectors = unit(list(embedder().embed([r['essay'] for r in records], batch_size=64)))
    similarity = essay_vectors @ family_vectors.T
    column = {f: i for i, f in enumerate(families)}
    own, best_other = {}, {}
    for i, r in enumerate(records):
        own[r['essay_id']] = float(question_vectors[' '.join(r['question'].split())] @ essay_vectors[i])
        similarity[i, column[r['group']]] = -1.0   # the essay's own family is not an "other" prompt
        j = int(similarity[i].argmax())
        best_other[r['essay_id']] = (families[j], float(similarity[i, j]))
    flagged = alignment_review(records, own, best_other, margin)
    by_id = {r['essay_id']: r for r in records}
    for f in flagged:
        r = by_id[f['essay_id']]
        f.update(question=r['question'], essay_start=r['essay'][:400],
                 closest_other_prompt=representatives[f['closest_other_family']])
    values = sorted(own.values())
    summary = {'method': f'cosine of {EMBEDDING_MODEL} embeddings: essay vs its own question and vs the most common '
                         f'wording of every other prompt family; flagged if another prompt is >= {margin} closer',
               'weights_sha256': weights_sha256(), 'flagged': len(flagged),
               'own_similarity': {p: round(values[int(p / 100 * (len(values) - 1))], 4) for p in (1, 5, 25, 50)},
               'review_file': 'runtime/data/ms3/processed/alignment_review.jsonl',
               'confirmed_list': 'data/ms3/essay_exclusions.json'}
    return flagged, summary


def token_lengths(splits, tokenizer_name, max_tokens):
    """Question + essay length in the training model's tokens, per split. Long essays are listed, not removed or cut,
    so the split stays independent of the model; the training step decides how to handle them."""
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_pretrained(tokenizer_name)
    report = {'tokenizer': tokenizer_name, 'max_tokens': max_tokens,
              'counted': 'question + blank line + essay, without the chat template or instructions'}
    for name in SPLITS:
        lengths = {r['essay_id']: len(tokenizer.encode(r['question'] + '\n\n' + r['essay']).ids) for r in splits[name]}
        values = sorted(lengths.values())
        over = sorted(i for i, n in lengths.items() if n > max_tokens)
        report[name] = {'median': values[len(values) // 2], 'max': values[-1], 'over_limit': len(over),
                        'over_limit_ids': over}
    return report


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


def freeze(ids, manifest):
    """Compare the split with the committed frozen IDs; write them on first run or when asked (MS3_UPDATE_FROZEN=1)."""
    if FROZEN.exists() and os.getenv('MS3_UPDATE_FROZEN', '0') != '1':
        frozen = read_json(FROZEN)
        differences = frozen_differences(ids, frozen['ids'])
        if differences or frozen['split_snapshot'] != manifest['split_snapshot']:
            raise ValueError(f"The split differs from the frozen split in data/ms3/split_ids.json "
                             f"(essays added/missing: {differences or 'none'}; split_snapshot {manifest['split_snapshot']} "
                             f"vs frozen {frozen['split_snapshot']}). If the change is intended, rerun with "
                             f"MS3_UPDATE_FROZEN=1, review the difference and commit the file.")
        return 'matches data/ms3/split_ids.json'
    write_json(FROZEN, {'purpose': 'Frozen MS3 split: essay IDs only (no essay text). The essays container stops if '
                                   'its split differs; evaluation uses these IDs.',
                        'source_snapshot': manifest['source_snapshot'], 'split_snapshot': manifest['split_snapshot'],
                        'counts': {name: len(ids[name]) for name in SPLITS}, 'ids': ids})
    return 'written to data/ms3/split_ids.json'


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
    meaning = float(os.getenv('MS3_MEANING_SIMILARITY', '0.91')) or None      # 0 skips the meaning step
    check_alignment = os.getenv('MS3_ALIGNMENT_CHECK', '1') != '0'
    margin = float(os.getenv('MS3_ALIGNMENT_MARGIN', '0.05'))
    tokenizer_name = os.getenv('MS3_TOKENIZER', '')                            # empty skips the token count
    max_tokens = int(os.getenv('MS3_MAX_TOKENS', '1024'))

    family, grouping = prompt_families([r['question'] for r in rows], similarity, meaning)
    log('prompt_families', **{step: info['families'] for step, info in grouping.items()})
    reviewed = read_json(EXCLUSIONS) if EXCLUSIONS.exists() else {}
    exclusions = reviewed.get('essays', [])
    kept = {str(e['essay_id']) for e in reviewed.get('kept_after_review', [])}   # read and kept: not new flags
    known = {str(r['essay_id']) for r in rows}
    stale = [e['essay_id'] for e in exclusions if str(e['essay_id']) not in known]
    if stale: raise ValueError(f'essay_exclusions.json names essays not in the data: {stale[:5]}')
    exclude = {str(e['essay_id']): e['reason'] for e in exclusions}
    facts = audit(rows, family=family)
    quarantine = []
    records, removed = clean(rows, drop_half_bands=drop_half, family=family, exclude=exclude, quarantine=quarantine)
    jsonl(OUT/'processed/quarantine.jsonl', quarantine)
    splits = split(records, seed=seed)
    check_split(splits)
    split_of = {r['essay_id']: name for name in SPLITS for r in splits[name]}

    review = None
    if check_alignment:
        flagged, review = alignment(records, margin)
        for f in flagged: f['split'] = split_of[f['essay_id']]; f['kept_after_review'] = f['essay_id'] in kept
        review['kept_after_review'] = sum(f['kept_after_review'] for f in flagged)
        review['not_yet_reviewed'] = len(flagged) - review['kept_after_review']
        jsonl(OUT/'processed/alignment_review.jsonl', flagged)
        log('alignment_review', flagged=len(flagged), kept_after_review=review['kept_after_review'],
            not_yet_reviewed=review['not_yet_reviewed'], own_similarity=review['own_similarity'])
    tokens = token_lengths(splits, tokenizer_name, max_tokens) if tokenizer_name else None

    files = {}
    for name in SPLITS:   # hashed before writing, so a split that fails the frozen check overwrites nothing
        words = sorted(r['word_count'] for r in splits[name])
        text = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in splits[name])
        files[name] = {'rows': len(splits[name]), 'question_families': len({r['group'] for r in splits[name]}),
                       'words': {'median': words[len(words) // 2], 'max': words[-1]},
                       'sha256': digest(text.encode('utf-8'))}
    receipt = {k: source[k] for k in ('id', 'url', 'sha256', 'revision', 'filename')}
    rules = {'drop_half_band_criterion_labels': drop_half, 'drop_duplicate_essays': 'normalized text',
             'reviewed_exclusions': {'file': 'data/ms3/essay_exclusions.json', 'essays': len(exclude)},
             'question_grouping': grouping,
             'split': 'whole question families, seeded hash order, test and val filled first',
             'max_eval_group_share': 0.02, 'fractions': [0.8, 0.1, 0.1], 'seed': seed,
             'labels': 'TR, CC, LR, GRA whole bands; overall = half-up mean of the four'}
    manifest = {
        'source_snapshot': digest(json.dumps(receipt, sort_keys=True).encode())[:16],
        'source': receipt,
        'training_approved': bool(source.get('training_approved', False)),
        'rules': rules, 'removed': removed, 'quarantine': 'runtime/data/ms3/processed/quarantine.jsonl',
        'kept': len(records), 'splits': files, 'alignment_review': review, 'token_lengths': tokens,
    }
    manifest['split_snapshot'] = digest(json.dumps({k: v['sha256'] for k, v in files.items()}, sort_keys=True).encode())[:16]
    manifest['frozen'] = freeze(split_ids(splits), manifest)
    for name in SPLITS: jsonl(OUT/'processed'/f'{name}.jsonl', splits[name])
    if digest((OUT/'processed/train.jsonl').read_bytes()) != files['train']['sha256']:
        raise RuntimeError('Written split file does not match its hash (text encoding)')
    write_json(OUT/'processed/audit.json', facts)
    write_json(OUT/'processed/manifest.json', manifest)
    write_json(ARTIFACTS/'ms3_data_quality.json', {'audit': facts, 'manifest': manifest})
    log('essays_complete', kept=len(records), removed=removed, splits={k: v['rows'] for k, v in files.items()},
        source_snapshot=manifest['source_snapshot'], split_snapshot=manifest['split_snapshot'],
        frozen=manifest['frozen'], training_approved=manifest['training_approved'])


if __name__ == '__main__': main()
