"""Lock 72 new IELTS Task 2 essays before any new model predictions."""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT.parent
SOURCE = RUNTIME / "writing9-diverse-20261102/source"
helpers = run_path(str(RUNTIME / "self-modernbert-20261107/lock_holdout.py"))
normalize, essay_tokens, related = (helpers[key] for key in ("normalize", "essay_tokens", "related"))
is_task2, label_values, question_kind, topic = (
    helpers[key] for key in ("is_task2", "label_values", "question_kind", "topic")
)

HISTORY = [
    *(p for d in ("data", "formal-data", "subset-data") for p in (RUNTIME / d).glob("*.jsonl")),
    *(p for d in (RUNTIME / "writing9-diverse-20261102").glob("data*") if d.is_dir()
      for p in d.glob("*.jsonl")),
    *(RUNTIME / p for p in (
        "iteration-20261101/prospective-test-29.jsonl",
        "writing9-diverse-20261102/comparison/comparison-rows.jsonl",
        "writing9-scale-20261103/comparison-rows.jsonl",
        "deepseek-diversity-20261107/control.jsonl", "deepseek-diversity-20261107/diverse.jsonl",
        "model-diversity-20261107/control.jsonl", "model-diversity-20261107/diverse.jsonl",
        "blind-model-comparison-20261107/blind-inputs.json",
        "moe-targeted-20261107/blind-inputs.json", "moe-full-20261107/test-inputs.json",
        "self-modernbert-20261107/test-inputs.json",
    )),
]
SEED = "stepwise-expanded-test-72-215"
STRATA = ("low", "mid", "high")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open() as stream:
        if path.suffix == ".json":
            yield from json.load(stream)
        else:
            for line in stream:
                yield json.loads(line)


def record(name, value):
    path = ROOT / name
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == data, f"Lock changed: {name}"
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return sha256(data).hexdigest()


def main():
    snapshot = SOURCE / "test.jsonl"
    source_lock = json.loads((SOURCE / "source-lock.json").read_text())
    source_hash = digest(snapshot)
    assert source_hash == source_lock["files"]["data/test.jsonl"]["sha256"]
    historical_ids, prompts, essay_hashes = set(), set(), set()
    prompt_tokens, essay_grams = [], []
    for path in sorted(HISTORY):
        for row in rows(path):
            historical_ids.add(row["id"])
            prompt, essay = normalize(row["prompt"]), normalize(row["essay"])
            if prompt not in prompts:
                prompts.add(prompt)
                prompt_tokens.append(set(prompt.split()))
            essay_hash = sha256(essay.encode()).digest()
            if essay_hash not in essay_hashes:
                essay_hashes.add(essay_hash)
                essay_grams.append(essay_tokens(essay))

    pools = {band: [] for band in STRATA}
    for row in rows(snapshot):
        if row["id"] in historical_ids:
            continue
        prompt, essay = row["question"].strip(), row["essay"].strip()
        if not (150 <= len(essay.split()) <= 380 and is_task2(prompt, essay)):
            continue
        p, e = normalize(prompt), normalize(essay)
        if p in prompts or sha256(e.encode()).digest() in essay_hashes:
            continue
        try:
            labels = label_values(row)
        except ValueError:
            continue
        band = helpers["gra_band"](labels)
        key = sha256(f'{SEED}:{row["id"]}'.encode()).hexdigest()
        inputs = {"id": row["id"], "family": sha256(p.encode()).hexdigest(),
                  "prompt": prompt, "essay": essay}
        pools[band].append((key, inputs, labels, topic(prompt), question_kind(prompt)))

    selected, types, topics = [], Counter(), Counter()
    band_topics = Counter()
    for _ in range(24):
        for band in STRATA:
            candidates = pools[band]
            candidates.sort(key=lambda r: (types[r[4]], topics[r[3]], band_topics[band, r[3]], r[0]))
            while candidates:
                _, row, labels, theme, kind = candidates.pop(0)
                p = set(normalize(row["prompt"]).split())
                e = essay_tokens(row["essay"])
                if any(related(p, prior) for prior in prompt_tokens) or any(
                    related(e, prior) for prior in essay_grams
                ):
                    continue
                selected.append((row, labels))
                prompt_tokens.append(p)
                essay_grams.append(e)
                types[kind] += 1
                topics[theme] += 1
                band_topics[band, theme] += 1
                break
            else:
                raise RuntimeError(f"Insufficient new essays for {band}")
    inputs = [row for row, _ in selected]
    refs = {row["id"]: labels for row, labels in selected}
    assert len(refs) == len(inputs) == len({row["family"] for row in inputs}) == 72
    lock = {
        "source": source_lock["dataset"], "revision": source_lock["revision"],
        "source_test_sha256": source_hash,
        "reference_scope": "Writing9 site ratings, not independent examiner ratings",
        "rows": len(inputs), "seed": SEED,
        "historical_unique_ids_screened": len(historical_ids),
        "historical_input_hashes": {str(p.relative_to(RUNTIME)): digest(p) for p in sorted(HISTORY)},
        "duplicate_rule": "normalized question token or essay 5-gram Jaccard >= 0.80",
        "grammar_strata": dict(Counter(helpers["gra_band"](v) for v in refs.values())),
        "question_types": dict(types), "topics": dict(topics),
        "inputs_sha256": record("blind-inputs.json", inputs),
        "references_sha256": record("sealed-references.json", refs),
        "metric": "mean absolute error across four criteria with paired question-family bootstrap",
    }
    record("cohort-lock.json", lock)
    print(json.dumps({k: lock[k] for k in ("rows", "historical_unique_ids_screened",
                     "grammar_strata", "question_types", "topics")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
