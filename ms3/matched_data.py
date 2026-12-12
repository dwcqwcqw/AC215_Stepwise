"""Reconstruct the registered Writing9 splits from a pinned source snapshot."""
import argparse
import hashlib
import json
from pathlib import Path

from .data import digest, normalize
from .validation import records_digest
from .writing9_diverse import label_values, question_kind, topic

MANIFESTS = Path(__file__).resolve().parents[1] / "data/ms3/matched"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def restore(registry, source_dir=None, *, blind=False, include_references=False):
    lock = read(MANIFESTS / "source-lock.json")
    needed = {(split, row_id): family for row_id, split, family in registry}
    found = {}
    for split in sorted({split for split, _ in needed}):
        filename = f"data/{split}.jsonl"
        if source_dir is None:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(lock["dataset"], filename, repo_type="dataset",
                                        revision=lock["revision"], token=False))
        else:
            path = source_dir / f"{split}.jsonl"
        if sha(path) != lock["files"][filename]["sha256"]:
            raise ValueError(f"Source hash mismatch: {filename}")
        with path.open() as stream:
            for line in stream:
                raw = json.loads(line)
                key = (split, raw["id"])
                if key not in needed:
                    continue
                prompt, essay = raw["question"].strip(), raw["essay"].strip()
                row = dict(id=raw["id"], family=needed[key], prompt=prompt, essay=essay)
                if not blind:
                    length = len(essay.split())
                    bucket = next(f"{lo}-{hi}" for lo, hi in
                                  ((100, 199), (200, 299), (300, 399), (400, 650))
                                  if lo <= length <= hi)
                    row.update(labels=label_values(raw), essay_hash=digest(normalize(essay)),
                               question_kind=question_kind(prompt), topic=topic(prompt),
                               length_bucket=bucket, source_split=split,
                               reported_question_type=raw.get("question_type"),
                               overall_reference=raw.get("band_overall"))
                elif digest(normalize(prompt)) != row["family"]:
                    raise ValueError("Blind prompt family hash changed")
                if include_references:
                    row["labels"] = label_values(raw)
                found[key] = row
    return [found[(split, row_id)] for row_id, split, _ in registry]


def training_data(source_dir=None):
    manifests = {split: read(MANIFESTS / f"{split}.json") for split in ("train", "validation")}
    registry = manifests["train"]["rows"] + manifests["validation"]["rows"]
    rows = restore(registry, source_dir)
    training, validation = rows[:4096], rows[4096:]
    for split, cohort, count in (("train", training, 4096), ("validation", validation, 256)):
        if len(cohort) != count or len({r["family"] for r in cohort}) != count:
            raise ValueError(f"Unexpected {split} cohort size")
        if records_digest(cohort) != manifests[split]["records_sha256"]:
            raise ValueError(f"Locked {split} records changed")
    blind_registry = read(MANIFESTS / "blind-registry.json")
    groups = [set(r["family"] for r in training), set(r["family"] for r in validation),
              set(family for _, family in blind_registry)]
    ids = [set(r["id"] for r in training), set(r["id"] for r in validation),
           set(row_id for row_id, _ in blind_registry)]
    if any(items[a] & items[b] for items in (groups, ids) for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Training, validation and blind cohorts overlap")
    return training, validation


def blind_data(source_dir=None, *, include_references=False):
    registry = [(row_id, "test", family) for row_id, family in read(MANIFESTS / "blind-registry.json")]
    rows = restore(registry, source_dir, blind=True, include_references=include_references)
    lock = read(MANIFESTS / "blind-lock.json")
    inputs = [{k: v for k, v in row.items() if k != "labels"} for row in rows]
    encoded = (json.dumps(inputs, indent=2, ensure_ascii=False) + "\n").encode()
    if len(rows) != 72 or len({r["family"] for r in rows}) != 72:
        raise ValueError("Unexpected blind cohort size")
    if hashlib.sha256(encoded).hexdigest() != lock["inputs_sha256"]:
        raise ValueError("Blind input content or order changed")
    if include_references:
        references = {r["id"]: r["labels"] for r in rows}
        encoded = (json.dumps(references, indent=2, ensure_ascii=False) + "\n").encode()
        if hashlib.sha256(encoded).hexdigest() != lock["references_sha256"]:
            raise ValueError("Blind labels changed")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train, dev = training_data(args.source_dir)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        audit = {}
        for split, rows in (("train", train), ("validation", dev)):
            (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            audit[split] = {"records_sha256": records_digest(rows)}
        write(args.output / "audit.json", {"splits": audit})
    print(json.dumps({"training": len(train), "validation": len(dev),
                      "train_sha256": records_digest(train), "dev_sha256": records_digest(dev)}))


if __name__ == "__main__":
    main()
