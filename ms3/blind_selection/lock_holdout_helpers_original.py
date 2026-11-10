"""Register fresh Writing9 essay families before training the two ModernBERT heads."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path.cwd()))
from ms3.data import normalize
from ms3.writing9_diverse import is_task2, label_values, question_kind, topic

rt=Path("runtime/ms3")
root=Path(__file__).resolve().parent
diverse_root=rt/"writing9-diverse-20261102"


def load_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def frozen(name, obj):
    content=(json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode()
    dest=root/name
    if dest.exists():
        assert dest.read_bytes()==content
    else:
        dest.write_bytes(content)
    return sha256(content).hexdigest()


def essay_tokens(text):
    w=normalize(text).split()
    return set(zip(w,w[1:],w[2:],w[3:],w[4:]))


def related(a,b):
    if min(len(a),len(b)) < .8*max(len(a),len(b)):
        return False
    n=len(a&b)
    return bool(n) and n >= .8*(len(a)+len(b)-n)


def gra_band(labels):
    return "low" if labels["GRA"] < 6 else "mid" if labels["GRA"] < 7.5 else "high"


def main():
    historical_paths=[
        *(diverse_root/"data"/f"{part}.jsonl" for part in ("train","validation","test")),
        *(rt/"data"/f"{part}.jsonl" for part in ("train","validation","test")),
        *(rt/"formal-data"/f"{part}.jsonl" for part in ("train","validation","test")),
        rt/"iteration-20261101/prospective-test-29.jsonl",
    ]
    historical={}
    for p in historical_paths:
        for row in load_jsonl(p):
            historical[row["id"]]=row
    seen_prompts=set()
    seen_essays=set()
    comparison=[]
    for row in historical.values():
        p,e=normalize(row["prompt"]),normalize(row["essay"])
        seen_prompts.add(p)
        seen_essays.add(sha256(e.encode()).digest())
        comparison.append((set(p.split()),essay_tokens(e)))

    raw=diverse_root/"source/test.jsonl"
    source=json.loads((diverse_root/"source/source-lock.json").read_text())
    with raw.open("rb") as f:
        assert __import__("hashlib").file_digest(f,"sha256").hexdigest()==source["files"]["data/test.jsonl"]["sha256"]
    pools={b:[] for b in ("low","mid","high")}
    for row in load_jsonl(raw):
        row_id=row["id"]
        key=sha256(("self-heads-215:"+row_id).encode()).hexdigest()
        if row_id in historical or not key.startswith(("0","1")):
            continue
        prompt,essay=row["question"].strip(),row["essay"].strip()
        n=len(essay.split())
        if not (150<=n<=380 and is_task2(prompt,essay)):
            continue
        norm=normalize(prompt)
        if norm in seen_prompts or sha256(normalize(essay).encode()).digest() in seen_essays:
            continue
        try:
            labels=label_values(row)
        except ValueError:
            continue
        pools[gra_band(labels)].append((key,row_id,prompt,essay,labels))
    selected=[]
    topics=Counter()
    questions=Counter()
    for _ in range(4):
        for band,rows in pools.items():
            rows.sort(key=lambda r:(topics[topic(r[2])],questions[question_kind(r[2])],r[0]))
            while rows:
                _,row_id,prompt,essay,labels=rows.pop(0)
                p=set(normalize(prompt).split())
                e=essay_tokens(essay)
                if any(related(p,p2) or related(e,e2) for p2,e2 in comparison):
                    continue
                family=sha256(normalize(prompt).encode()).hexdigest()
                selected.append(({"id":row_id,"family":family,"prompt":prompt,"essay":essay},labels))
                comparison.append((p,e))
                topics[topic(prompt)]+=1
                questions[question_kind(prompt)]+=1
                break
            else:
                raise RuntimeError("Cannot complete the balanced fresh test cohort")
    assert len(selected)==12 and len({r["family"] for r,_ in selected})==12
    rows=[r for r,_ in selected]
    registry={r["id"]:["test",r["family"]] for r in rows}
    refs={r["id"]:v for r,v in selected}
    frozen("test-registry.json",registry)
    frozen("test-lock.json",{
        "input_sha256":frozen("test-inputs.json",rows),
        "reference_sha256":frozen("test-references.json",refs),
        "test_n":len(rows),
        "source":source["dataset"],"source_revision":source["revision"],
        "excluded_historical_rows":len(historical),
        "near_duplicate_rule":"prompt token or essay five-gram Jaccard at least 0.80",
        "grammar_strata":dict(Counter(gra_band(v) for v in refs.values())),
        "topics":dict(topics),"types":dict(questions),
        "primary_metric":"paired GRA MAE; report mid and low MAE and four-trait macro MAE",
        "bootstrap":20000,"seed":215,
    })
    print("Frozen test",len(rows),"distinct prompt families; GRA strata 4/4/4; excluded historical rows",len(historical))


if __name__=="__main__":
    main()
