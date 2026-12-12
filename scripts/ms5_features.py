"""Rebuild the de-identified MoE feature table in the pinned scorer container."""
import json
import sys
from pathlib import Path

from ms3.data import CRITERIA, digest, normalize
from ms3.matched_data import MANIFESTS, read, sha
from ms3.writing9_diverse import is_task2, label_values


def candidates(path):
    if sha(path) != read(MANIFESTS / 'source-lock.json')['files']['data/train.jsonl']['sha256']:
        raise ValueError('Writing9 snapshot hash mismatch')
    excluded = read(MANIFESTS / 'blind-registry.json')
    for split in ('train', 'validation'):
        excluded += read(MANIFESTS / f'{split}.json')['rows']
    ids, families = {r[0] for r in excluded}, {r[-1] for r in excluded}
    essays = set()
    # Writing9 is ordered by band. Traverse a deterministic permutation of byte
    # offsets, retaining no essay bodies between iterations.
    import random
    with path.open('rb') as stream:
        offsets = []
        while True:
            start = stream.tell()
            if not stream.readline():
                break
            offsets.append(start)
        random.Random(215).shuffle(offsets)
        for offset in offsets:
            stream.seek(offset)
            raw = json.loads(stream.readline())
            prompt, essay = raw['question'].strip(), raw['essay'].strip()
            family, fingerprint = digest(normalize(prompt)), digest(normalize(essay))
            if (raw['id'] in ids or family in families or fingerprint in essays
                    or not 180 <= len(essay.split()) <= 380 or not is_task2(prompt, essay)):
                continue
            try:
                labels = label_values(raw)
            except ValueError:
                continue
            ids.add(raw['id'])
            families.add(family)
            essays.add(fingerprint)
            yield prompt, essay, family, fingerprint, [labels[c] for c in CRITERIA]


def main(path, output):
    from shared.research_scorer import moe_score, ResearchInputTooLong

    counts = {'fit': 256, 'eval': 128}
    with output.open('w') as stream:
        for prompt, essay, family, fingerprint, labels in candidates(path):
            split = 'eval' if int(family[:8], 16) % 3 == 0 else 'fit'
            if not counts[split]:
                continue
            try:
                result = moe_score(prompt, essay)
            except ResearchInputTooLong:
                continue
            record = dict(family=family, essay_sha256=fingerprint, labels=labels,
                          scores=[result['scores'][c] for c in CRITERIA])
            print(json.dumps(record), file=stream, flush=True)
            counts[split] -= 1
            if not any(counts.values()):
                return
    raise ValueError('Not enough distinct question families')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
