"""Compare fixed four-score heads across backbones and training samples."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from . import qwen_numeric as numeric
from .data import CRITERIA
from .encoder_probe import MODEL as MODERN, REVISION as MODERN_REVISION
from .local_baseline import rounded
from .validation import records_digest, summarize
from .writing9_diverse import diverse_sample, load_rows, profile

DATA = Path("runtime/ms3/writing9-diverse-20261102/data")
QWEN_CACHE = Path("runtime/ms3/writing9-scale-20261103/frozen-4096")
DEFAULT_ROOT = "runtime/ms3/model-diversity-20261107"
MODELS = {
    "qwen": (numeric.MODEL, numeric.REVISION),
    "modernbert": (MODERN, MODERN_REVISION),
    "flan": ("google/flan-t5-small", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"),
    "deberta": ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012"),
    "deepseek": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"),
}
WEIGHTS = {
    "deberta": ("deberta-weights/pytorch_model.bin", "d4b0ebcc7799a2c2dde1a39199cb0ed709f2c6b63a48b8c05133b77955f271a9"),
    "deepseek": ("model/model.safetensors", "58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945"),
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def strata(row):
    # Match genre, length and broad rating level; maintain four marginal
    # criterion distributions with the selection penalties below.
    average = sum(row["labels"].values()) / len(CRITERIA)
    return row["question_kind"], row["length_bucket"], min(8, max(5, round(average)))


def near_duplicate_filter(training, development):
    from datasketch import MinHash, MinHashLSH
    index = MinHashLSH(threshold=.65, num_perm=64)
    seen = {}
    for row in development:
        shingles = essay_shingles(row)
        index.insert(row["id"], minhash(shingles))
        seen[row["id"]] = shingles
    result = []
    for row in training:
        shingles = essay_shingles(row)
        if any(len(shingles & seen[key]) >= .8 * len(shingles | seen[key])
               for key in index.query(minhash(shingles))):
            continue
        result.append(row)
    return result


def essay_shingles(row):
    from .data import normalize
    words = normalize(row["essay"]).split()
    return {" ".join(words[i:i+5]).encode() for i in range(len(words)-4)}


def minhash(shingles):
    from datasketch import MinHash
    result = MinHash(num_perm=64, seed=215)
    result.update_batch(sorted(shingles))
    return result


def prepare(root):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    plan = root / "plan.json"
    if plan.exists():
        raise ValueError("Selection is already locked")
    training = numeric.check_rows(DATA, "train")
    validation = numeric.check_rows(DATA, "validation")
    previous = numeric.check_rows(DATA, "train-pilot")
    if {r["family"] for r in training} & {r["family"] for r in validation}:
        raise ValueError("Training and development prompt families overlap")
    clean = near_duplicate_filter(training, validation)
    ids = {r["id"] for r in clean}
    control = diverse_sample([r for r in previous if r["id"] in ids], 256, 1)
    lookup = {r["id"]: i for i, r in enumerate(clean)}
    control_indices = [lookup[r["id"]] for r in control]
    matrices = [
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english",
                        sublinear_tf=True, dtype=np.float32).fit_transform(r[field] for r in clean)
        for field in ("prompt", "essay")
    ]
    pools = defaultdict(list)
    control_ids = {r["id"] for r in control}
    for i, row in enumerate(clean):
        if row["id"] not in control_ids:
            pools[strata(row)].append(i)
    full_quotas = Counter(map(strata, control))
    criterion_support = Counter((c, row["labels"][c]) for row in clean for c in CRITERIA)
    exact_band_counts = Counter((c, row["labels"][c]) for row in control for c in CRITERIA)
    scarce_bands = {key for key, n in criterion_support.items()
                    if n <= max(10, 2*exact_band_counts[key])}
    anchors = [i for i in control_indices
               if any((c, clean[i]["labels"][c]) in scarce_bands for c in CRITERIA)]
    quotas = full_quotas-Counter(strata(clean[i]) for i in anchors)
    if any(len(pools[key]) < count for key, count in quotas.items()):
        raise ValueError("Insufficient disjoint candidates in a matched stratum")

    def dimensions(row):
        return [("topic", row["topic"])] + [(c, row["labels"][c]) for c in CRITERIA]

    targets = Counter(d for row in control for d in dimensions(row))
    selected_counts = Counter()
    nearest = np.zeros(len(clean), dtype=np.float32)
    chosen = list(anchors)

    def update_nearest(i):
        similarity = .55*(matrices[0] @ matrices[0][i].T).toarray().ravel()
        similarity += .45*(matrices[1] @ matrices[1][i].T).toarray().ravel()
        np.maximum(nearest, similarity, out=nearest)

    for i in anchors:
        selected_counts.update(dimensions(clean[i]))
        update_nearest(i)
    # Process the most constrained stratum first and spread choices across
    # strata rather than exhausting one band before selecting another.
    order = sorted(quotas, key=lambda key: (len(pools[key])/quotas[key], key))
    for pass_index in range(max(quotas.values())):
        for key in order:
            if pass_index >= quotas[key]:
                continue
            def score(i):
                ds = dimensions(clean[i])
                balance = sum((selected_counts[d]+1)/(targets[d]+3) for d in ds)/len(ds)
                return float(nearest[i]) + .12*balance, clean[i]["id"]
            i = min(pools[key], key=score)
            pools[key].remove(i)
            chosen.append(i)
            selected_counts.update(dimensions(clean[i]))
            update_nearest(i)

    # Preserve the complete four-dimensional marginal band coverage while
    # changing as few of the farthest-first choices as the constraints allow.
    anchor_set = set(anchors)
    candidates = [i for i, row in enumerate(clean)
                  if row["id"] not in control_ids and strata(row) in quotas]
    anchor_bands = Counter((c, clean[i]["labels"][c]) for i in anchors for c in CRITERIA)
    band_keys = sorted(criterion_support)
    stratum_keys = sorted(quotas)
    stratum_rows = {key: j for j, key in enumerate(stratum_keys)}
    band_rows = {key: j+len(stratum_keys) for j, key in enumerate(band_keys)}
    constraint_rows, columns = [], []
    for j, i in enumerate(candidates):
        row = clean[i]
        constraint_rows.extend([stratum_rows[strata(row)]]+[band_rows[c, row["labels"][c]] for c in CRITERIA])
        columns.extend([j]*5)
    constraints = csr_matrix((np.ones(len(columns)), (constraint_rows, columns)),
                             shape=(len(stratum_keys)+len(band_keys), len(candidates)))
    counts = [quotas[key] for key in stratum_keys]
    bands = np.array([exact_band_counts[key]-anchor_bands[key] for key in band_keys])
    greedy = set(chosen)
    cost = np.array([0.0 if i in greedy else 1.0+.25*nearest[i] for i in candidates])
    for band_tolerance in (0, .15, .30):
        # Rare score levels remain required if exact marginal matching is infeasible.
        allowance = np.maximum(2, np.ceil(bands*band_tolerance)).astype(int) if band_tolerance else np.zeros_like(bands)
        minimum = np.maximum(np.array([int(exact_band_counts[k]>0 and anchor_bands[k]==0) for k in band_keys]), bands-allowance)
        result = milp(cost, integrality=np.ones(len(candidates)), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(constraints, [*counts, *minimum], [*counts, *(bands+allowance)]),
                      options={"time_limit": 25, "mip_rel_gap": .015})
        print("band matching", band_tolerance, result.status, flush=True)
        if result.x is not None:
            mask = np.round(result.x)
            actual = constraints @ mask
            if (np.array_equal(actual[:len(counts)], counts) and
                    np.all(actual[len(counts):]>=minimum) and np.all(actual[len(counts):]<=bands+allowance)):
                chosen = anchors+[i for i, keep in zip(candidates, mask) if keep]
                break
    else:
        raise ValueError("Could not match joint strata and preserve criterion-band coverage")
    diverse = [clean[i] for i in chosen]
    if len(diverse) != 256 or set(control_indices) & set(chosen) != anchor_set:
        raise ValueError("Samples must share only the rare-score anchors")
    if Counter(map(strata, diverse)) != full_quotas or len({r["family"] for r in diverse}) != 256:
        raise ValueError("Matched strata or unique families changed")
    if any(not ({r["labels"][c] for r in control} <= {r["labels"][c] for r in diverse}) for c in CRITERIA):
        raise ValueError("Criterion-band coverage changed")

    def diversity(indices):
        result = {}
        for field, matrix in zip(("prompt", "essay"), matrices):
            part = matrix[indices]
            similarity = (part @ part.T).toarray()
            np.fill_diagonal(similarity, 0)
            result[field+"_mean_nearest_cosine"] = float(similarity.max(axis=1).mean())
        return result

    for name, rows in (("control", control), ("diverse", diverse)):
        (root/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    info = {
        "source_sha256": sha(Path(__file__)),
        "training_pool_records": len(clean),
        "near_duplicate_development_matches_removed": len(training)-len(clean),
        "validation_records": len(validation),
        "validation_sha256": records_digest(validation),
        "match": "exact joint question type, length bucket, and broad mean reference band",
        "match_strata": [{"question_kind": k, "length": l, "broad_band": b, "n": n}
                         for (k, l, b), n in sorted(full_quotas.items())],
        "selection": "minimum nearest TF-IDF similarity, followed by constrained band matching",
        "shared_rare_anchors": len(anchors), "criterion_marginal_tolerance": band_tolerance,
        "control": {"records_sha256": records_digest(control), **profile(control), **diversity(control_indices)},
        "diverse": {"records_sha256": records_digest(diverse), **profile(diverse), **diversity(chosen)},
        "scope": "Writing9 site labels, shared existing development split, no test access",
        "cloud_api_spend_usd": 0,
    }
    write_json(plan, info)
    print(json.dumps({k: diversity(ids) for k, ids in (("control", control_indices), ("diverse", chosen))}), flush=True)


def locked_data(root):
    plan = json.loads((root/"plan.json").read_text())
    controls = [load_rows(root/f"{name}.jsonl") for name in ("control", "diverse")]
    validation = numeric.check_rows(DATA, "validation")
    if plan["source_sha256"] != sha(Path(__file__)) or records_digest(validation) != plan["validation_sha256"]:
        raise ValueError("Registered experiment changed")
    for name, rows in zip(("control", "diverse"), controls):
        if records_digest(rows) != plan[name]["records_sha256"]:
            raise ValueError("Registered sample changed")
    return *controls, validation


def load_backbone(root, name, device):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer, T5EncoderModel
    model_id, revision = MODELS[name]
    locator = model_id
    if name in WEIGHTS:
        filename, expected = WEIGHTS[name]
        file = root/filename
        if sha(file) != expected:
            raise ValueError("Checkpoint differs from official publisher hash")
        locator = str(file.parent)
    options = {"revision": revision, "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(locator, **options)
    tokenizer.padding_side = "right"
    config = AutoConfig.from_pretrained(locator, **options)
    if name == "modernbert":
        config.reference_compile = False
    model_class = T5EncoderModel if name == "flan" else AutoModel
    if name == "deepseek":
        config.use_cache = False
        options["device_map"] = {"": device}
        model = model_class.from_pretrained(locator, config=config, dtype=torch.bfloat16,
                                            attn_implementation="eager", **options)
        return tokenizer, model.requires_grad_(False).eval()
    model = model_class.from_pretrained(locator, config=config, dtype=torch.float32,
                                        attn_implementation="eager", **options)
    return tokenizer, model.requires_grad_(False).to(device).eval()


def pooled(model, batch, essay_mask):
    import torch
    hidden = model(**batch).last_hidden_state.float()
    mean = (hidden*essay_mask[..., None]).sum(1)/essay_mask.sum(1)[:, None]
    last = hidden[torch.arange(len(hidden), device=hidden.device),
                  numeric.torch_last_index(batch["attention_mask"])]
    return torch.cat((mean, last), dim=1)


def features(root, name, rows, device):
    import numpy as np
    import torch
    if name == "qwen":
        original = numeric.check_rows(DATA, "train") + numeric.check_rows(DATA, "validation")
        receipt = json.loads((QWEN_CACHE/"receipt.json").read_text())
        if (receipt["training_records_sha256"] != records_digest(original[:-256])
                or receipt["validation_records_sha256"] != records_digest(original[-256:])
                or (receipt["model"], receipt["revision"]) != MODELS[name]
                or receipt["precision"] != "float32"):
            raise ValueError("Qwen feature cache provenance differs")
        cached = np.load(QWEN_CACHE/"features.npy")
        lookup = {r["id"]: (i, r) for i, r in enumerate(original)}
        if len(cached) != len(original) or any(lookup[r["id"]][1] != r for r in rows):
            raise ValueError("Qwen cached rows differ")
        return cached[[lookup[r["id"]][0] for r in rows]]
    torch.set_num_threads(2)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(.60)
    tokenizer, model = load_backbone(root, name, device)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["essay"]))
    values = None
    started = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(order), 4):
            indices = order[offset:offset+4]
            batch, mask = numeric.batch_inputs(tokenizer, [rows[i] for i in indices], device)
            output = pooled(model, batch, mask).cpu().numpy()
            if values is None:
                values = np.empty((len(rows), output.shape[-1]), dtype=np.float32)
            values[indices] = output
            if (offset+len(indices)) % 128 == 0:
                print(name, offset+len(indices), len(rows), round(time.monotonic()-started, 2), flush=True)
    return values


def fit(root, name, device):
    import joblib
    import numpy as np
    import wandb
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    from .qwen_head_init import combine
    control, diverse, validation = locked_data(root)
    output = root/name
    output.mkdir(exist_ok=False)
    x = features(root, name, control+diverse+validation, device)
    if x.ndim != 2 or len(x) != 768 or not np.isfinite(x).all():
        raise ValueError("Incomplete or invalid features")
    np.save(output/"features.npy", x)
    z = x[512:]
    summary = {}
    for label, sample, train in (("control", control, x[:256]), ("diverse", diverse, x[256:512])):
        y = np.array([[r["labels"][c] for c in CRITERIA] for r in sample])
        alphas = (100, 1000, 10000)
        predictions = {a: np.empty_like(y) for a in alphas}
        def estimator(alpha):
            return make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=500))
        with threadpool_limits(limits=2):
            for training, testing in GroupKFold(3).split(train, groups=[r["family"] for r in sample]):
                for a in alphas:
                    predictions[a][testing] = estimator(a).fit(train[training], y[training]).predict(train[testing])
            errors = np.stack([np.abs(rounded(predictions[a])-y).mean(axis=0) for a in alphas])
            selected = [alphas[i] for i in np.argmin(errors, axis=0)]
            head = combine({a: estimator(a).fit(train, y) for a in set(selected)}, selected)
        joblib.dump(head, output/f"{label}-head.joblib")
        predictions = [dict(zip(CRITERIA, row.tolist())) for row in rounded(head.predict(z))]
        summary[label] = summarize(validation, predictions)
        summary[label]["training_cv_alpha"] = dict(zip(CRITERIA, selected))
        summary[label]["training_records"] = len(sample)
    run = wandb.init(project="stepwise-ms3", entity="bel472-kkr", mode="offline", dir=str(output),
                     name=f"{name}-matched-diversity", group="ms3-backbone-diversity-20261107",
                     config={"model": MODELS[name][0], "revision": MODELS[name][1],
                             "train_per_arm": 256, "development_records": 256, "paid_spend_usd": 0})
    run.log({f"{arm}/{key}": val for arm, m in summary.items()
             for key, val in {"mae": m["selection_mae"],
                              **{f"{c}_mae": m["by_criterion"][c]["mae"] for c in CRITERIA}}.items()})
    summary.update(model=MODELS[name][0], revision=MODELS[name][1], wandb_offline_id=run.id,
                   encoder_frozen=True, test_evaluated=False)
    run.finish()
    write_json(output/"result.json", summary)
    print(json.dumps({"model": name, "control": summary["control"]["selection_mae"],
                      "diverse": summary["diverse"]["selection_mae"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--stage", choices=["prepare", "fit"], required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(root)
    elif args.model:
        fit(root, args.model, args.device)
    else:
        parser.error("--model required to fit")


if __name__ == "__main__":
    main()
