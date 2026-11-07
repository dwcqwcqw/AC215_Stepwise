# @title Load the candidate training samples and shared validation set
import json
from huggingface_hub import hf_hub_download
from ms3 import diversity_benchmark as bench
from ms3.data import digest, normalize
from ms3.validation import records_digest
from ms3.writing9_diverse import label_values, question_kind, topic

plan = json.loads((INPUTS/"plan.json").read_text())
registry = json.loads((INPUTS/"registry.json").read_text())
source_lock = json.loads((INPUTS/"source-lock.json").read_text())
needed = {row[0]:(row[1],row[2]) for arm in registry.values() for row in arm}
assert set(row[0] for row in registry["validation"]).isdisjoint(
    row[0] for name in ("control","diverse") for row in registry[name])
restored = {}
for source_split in ("train","test"):
    filename = f"data/{source_split}.jsonl"
    file = Path(hf_hub_download(source_lock["dataset"],filename,repo_type="dataset",
                                revision=source_lock["revision"],token=False))
    assert bench.sha(file)==source_lock["files"][filename]["sha256"]
    with file.open() as stream:
        for line in stream:
            raw=json.loads(line)
            row_id=raw["id"]
            if row_id not in needed or needed[row_id][0]!=source_split:
                continue
            prompt,essay=raw["question"].strip(),raw["essay"].strip()
            length=len(essay.split())
            restored[row_id]=dict(
                id=row_id,prompt=prompt,essay=essay,labels=label_values(raw),
                essay_hash=digest(normalize(essay)),question_kind=question_kind(prompt),topic=topic(prompt),
                length_bucket="100-199" if length<200 else "200-299" if length<300 else "300-399" if length<400 else "400-650",
                source_split=source_split,reported_question_type=raw.get("question_type"),
                overall_reference=raw.get("band_overall"),family=needed[row_id][1])
    print(f"{source_split} source hash verified; selected records restored: {len(restored)}",flush=True)
assert set(restored)==set(needed)
WORK=ROOT/"experiment"
DATA=WORK/"data"
DATA.mkdir(parents=True,exist_ok=True)
for name, refs in registry.items():
    rows=[restored[row[0]] for row in refs]
    expected=plan["validation_sha256"] if name=="validation" else plan[name]["records_sha256"]
    assert len(rows)==256 and records_digest(rows)==expected
    location=DATA if name=="validation" else WORK
    (location/f"{name}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
bench.write_json(DATA/"audit.json",{"splits":{"validation":{"records_sha256":plan["validation_sha256"]}}})
(WORK/"plan.json").write_bytes((INPUTS/"plan.json").read_bytes())
bench.DATA=DATA
control, diverse, development=bench.locked_data(WORK)
print("Locked data verified: 256 control + 256 diverse + 256 development.")
print(f"Shared rare-band anchors: {plan['shared_rare_anchors']}; independent test records used: 0.")
