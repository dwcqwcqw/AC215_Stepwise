# @title 23 · Expanded Writing9 blind test · 72 new question families
from hashlib import sha256
from zipfile import ZipFile

import joblib
from IPython.display import Markdown
from peft import PeftModel
from ms3 import qwen_numeric

expanded_ids = [
    '635650c087136300185bfbd9', '624d5177a010f000181b27ea', '65f2bed8ecea9d0011e700fb', '6751f75f7668e20012632a8e',
    '6835759e7bc43500117c5d86', '644d5619bc145000188d1199', '65c3172a39d16a00126cedce', '64af7c13b3c90800188548e5',
    '6547d97df672c3001237e3fb', '6372d665d1146c0019605c07', '64adbb8c7484d100184ecd7a', '63961ae5cc1be400189816eb',
    '669fea0417f00b0011c87156', '66f2f133518ab60011f6791a', '66ffd9f41adb790012981b75', '65372c530e9e480012bee262',
    '68533de82969c00011221ef6', '622e2f1b63df6c0019056cb7', '669e8b5517f00b0011c86d54', '65faef0bd33bac0011fe1446',
    '67a4097cd214450011c8a7c2', '68f325643232880012f1f98e', '6511639ad111ee0018b4ae3e', '6384e6a4d1146c0019608235',
    '662328ebd277db001139af4a', '681c474644ad070011460424', '650d40c1bb095c0018167456', '69f767a67bb8dd0012bc9c9d',
    '62a9e1f1a21aef00182b4e7f', '5fa9c27a2659b800183a49a2', '68813dee57734f0015736529', '68620224bd95e50011e4e79e',
    '62d534098ee1ab00180e3116', '6968f3e57cc2050011504cbe', '63bb144c33b0da0018667947', '64155d6e96e92a00181b3854',
    '63e1ea8496e92a00181acf8e', '62a1d2efb948af001881cadd', '651fd55c621d0f0012df78f7', '65342e286d8343001313e49d',
    '67d264c6283358001107c588', '63f6018e96e92a00181af794', '6745e411057f5c001180d622', '669707216f333f00119bf496',
    '635d5d2fb0db9a0018b6f017', '65e0b72039714a001162b94f', '660bcef4143b1d00115395cd', '6825ccc94e81f000119d688d',
    '63d20df1fdb82600183cf028', '6486844960a1020018939d68', '65f26956ecea9d0011e70015', '636aa3bdcd80950018503ab3',
    '64e61ee8efce1f0018b49ba5', '6a2bbb8dcca8310012b54e44', '66e9060fac434e0014cbe017', '651e2d2c516f0000126bb685',
    '656fd247e6f89f00112e9566', '67975593c604e10011898015', '620fdea4b22a2e0019a87fa0', '64ece498efce1f0018b4aa40',
    '64a94dc965a98e0018b1286a', '68f52d9c3232880012f1fb1c', '6415b1a096e92a00181b3908', '67efa0c5cc0eec001207b137',
    '698f6dfd19075d0011ddc5b7', '6410687f96e92a00181b2dc7', '634640df03beab0018ad0877', '66ea1adcac434e0014cbe285',
    '60bdb915fa75470018286b33', '6318a065aac8660018fa469a', '662710ecd277db001139b90c', '66c34feeecdb6e00120ea87a',
]
expanded_input_sha = "38629004c35841aa45e5e5d4ca89906fa82fa000f8bb5e402b11754af1c77187"
expanded_reference_sha = "043c255dbe6dc27bfd177118412e1438e84582e5bbe6adc081f323ba32cc413c"
expanded_root = ROOT / "expanded-blind-72"
expanded_root.mkdir(exist_ok=True)
assert len(expanded_ids) == len(set(expanded_ids)) == 72

# Derive question family from the pinned dataset. The hash locks text, IDs and order.
from ms3.data import normalize
expanded_source = Path(hf_hub_download(
    source_lock["dataset"], "data/test.jsonl", repo_type="dataset",
    revision=source_lock["revision"], token=False,
))
assert bench.sha(expanded_source) == source_lock["files"]["data/test.jsonl"]["sha256"]
expanded_found = {}
with expanded_source.open() as source_stream:
    for line in source_stream:
        row = json.loads(line)
        if row["id"] in expanded_ids:
            question = row["question"].strip()
            family = sha256(normalize(question).encode()).hexdigest()
            expanded_found[row["id"]] = {"id": row["id"], "family": family,
                                        "prompt": question, "essay": row["essay"].strip()}
            if len(expanded_found) == 72:
                break
expanded_rows = [expanded_found[i] for i in expanded_ids]
assert {r["family"] for r in expanded_rows}.isdisjoint(full_train_families | full_dev_families)
restore_verified_json(expanded_root / "blind-inputs.json", expanded_rows, expanded_input_sha)

expanded_weights = {
    "ModernBERT MLP": "b596a7417e1d00ee39274357cfc2cef00b2428c83b048375e157da2d11db8b8b",
    "ModernBERT MoE": "c0a42e5165116c3b4c8fff45b5677c96c22710e595e6136036080d78998ae9c3",
    "Qwen LoRA": ["87518329c980bdf9a98647d2a5f6330da0b8615cdd51714abfc929c42643fbab",
                  "d339ec00f9a52fc45e33b50c4dd43ad94ef33dde56d2e6bd06b2157277b91a06"],
    "DeepSeek 1.5B": "a838292675a69564b301578cc0496ca39e0729f0314890574a70e1bba8659428",
}


# Restore the frozen Qwen and DeepSeek checkpoints used in this test.
qwen_checkpoint = expanded_root / "qwen-checkpoint"
qwen_checkpoint.mkdir(exist_ok=True)
qwen_bundle = Path("/content/stepwise-qwen-4096.zip")
if not qwen_bundle.is_file():
    raise FileNotFoundError("Upload stepwise-qwen-4096.zip through the Colab Files panel.")
assert bench.sha(qwen_bundle) == "cb62b304459b926da681e4258a5cb23c95047989f5ac15de1b1976128348c063"
qwen_files = {
    "adapter/adapter_config.json":"f01818c8851e7bd2c6984ed0ffd473ce8655f9e8c1e17f14c5b60e24804f4b23",
    "adapter/adapter_model.safetensors":"87518329c980bdf9a98647d2a5f6330da0b8615cdd51714abfc929c42643fbab",
    "head.safetensors":"d339ec00f9a52fc45e33b50c4dd43ad94ef33dde56d2e6bd06b2157277b91a06",
    "receipt.json":"43eeb25bb5cd88a64582e64a2da440dd0d46ee69d0e5c817a53328380807b23d",
}
with ZipFile(qwen_bundle) as archive:
    assert set(archive.namelist()) == set(qwen_files)
    for filename, expected in qwen_files.items():
        payload = archive.read(filename)
        assert sha256(payload).hexdigest() == expected
        target = qwen_checkpoint / filename
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(payload)

qwen_training = json.loads((qwen_checkpoint / "receipt.json").read_text())
assert (qwen_training["model"], qwen_training["revision"]) == (qwen_numeric.MODEL, qwen_numeric.REVISION)
assert qwen_training["actual_encoder_finetune_selected"]
assert qwen_training["validation_records_sha256"] == FULL_DEV_SHA
assert qwen_training["best"]["step"] == 16

deepseek_training = json.loads((WORK / "deepseek/result.json").read_text())
deepseek_arm = min(("control", "diverse"),key=lambda arm:deepseek_training[arm]["selection_mae"])
deepseek_weights = WORK / "deepseek" / f"{deepseek_arm}-head.joblib"
assert deepseek_training["backbone_precision"] == "FP32"
assert deepseek_training[deepseek_arm]["training_records"] == 256


def predict_expanded_bert(arm):
    receipt = self_train_result["arms"][arm]
    path = self_root / receipt["checkpoint"]
    assert bench.sha(path) == receipt["checkpoint_sha256"] == expanded_weights[f"ModernBERT {arm}"]
    encoder, tokenizer = self_base_encoder()
    tensors = load_file(str(path), device="cpu")
    head = initialize_self_head(arm, encoder.config.hidden_size)
    encoder.load_state_dict(tensor_group(tensors, "encoder."))
    head.load_state_dict(tensor_group(tensors, "head."))
    del tensors
    features = moe_frozen_features(encoder, tokenizer, expanded_rows)
    with torch.inference_mode():
        return rounded(head.eval()(features).cpu().numpy())


def predict_expanded_deepseek():
    assert bench.sha(deepseek_weights) == expanded_weights["DeepSeek 1.5B"]
    original_loader = bench.load_backbone
    bench.load_backbone = t4_loader
    try:
        features = bench.features(WORK, "deepseek", expanded_rows, "cuda")
    finally:
        bench.load_backbone = original_loader
    return rounded(joblib.load(deepseek_weights).predict(features))


def predict_expanded_qwen():
    assert [bench.sha(qwen_checkpoint / p) for p in ("adapter/adapter_model.safetensors", "head.safetensors")] == expanded_weights["Qwen LoRA"]
    tokenizer, base = qwen_numeric.load_base("cuda", allow_download=True)
    model = PeftModel.from_pretrained(base, qwen_checkpoint / "adapter", local_files_only=True).eval()
    head = load_file(str(qwen_checkpoint / "head.safetensors"), device="cuda")
    values = []
    with torch.inference_mode():
        for row in expanded_rows:
            batch, mask = qwen_numeric.batch_inputs(tokenizer, [row], "cuda")
            hidden = model.get_base_model().model(**batch, use_cache=False).last_hidden_state.float()
            mean = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            last = hidden[torch.arange(len(hidden), device=hidden.device),
                          qwen_numeric.torch_last_index(batch["attention_mask"])]
            scaled = (torch.cat((mean, last), dim=1) - head["feature_mean"]) / head["feature_scale"]
            values.append(F.linear(scaled, head["head.weight"], head["head.bias"]).cpu().numpy()[0])
    return rounded(np.stack(values))


expanded_predictions = {}
for name, infer in (
    ("ModernBERT MoE", lambda: predict_expanded_bert("MoE")),
    ("ModernBERT MLP", lambda: predict_expanded_bert("MLP")),
    ("DeepSeek 1.5B", predict_expanded_deepseek),
    ("Qwen LoRA", predict_expanded_qwen),
):
    path = expanded_root / (name.lower().replace(" ", "-") + ".json")
    spec = {"input_sha256": expanded_input_sha, "checkpoint": expanded_weights[name]}
    if path.exists():
        saved = json.loads(path.read_text())
        assert saved["spec"] == spec and saved["ids"] == expanded_ids
        scores = np.asarray(saved["scores"])
    else:
        scores = infer()
        assert scores.shape == (72, 4) and np.isfinite(scores).all()
        bench.write_json(path, {"spec": spec, "ids": expanded_ids, "scores": scores.tolist()})
    assert scores.shape == (72, 4) and np.isfinite(scores).all()
    expanded_predictions[name] = scores
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Scored {len(scores)} essays · {name}", flush=True)

# Reference scores are extracted only after the four model predictions are sealed.
expanded_registry = {row["id"]: ("test", row["family"]) for row in expanded_rows}
expanded_refs = restore_holdout_references(expanded_registry, source_lock)
restore_verified_json(expanded_root / "sealed-references.json", expanded_refs, expanded_reference_sha)
expanded_y = np.array([[expanded_refs[i][c] for c in targeted_criteria] for i in expanded_ids])
expanded_metrics = {name: moe_metrics(scores, expanded_y) for name, scores in expanded_predictions.items()}
expanded_draws = np.random.default_rng(215).integers(0, 72, size=(20000, 72))
expanded_pairs = {}
for candidate, baseline in (("ModernBERT MoE", "ModernBERT MLP"), ("Qwen LoRA", "ModernBERT MoE")):
    gain = np.abs(expanded_predictions[baseline] - expanded_y) - np.abs(expanded_predictions[candidate] - expanded_y)
    expanded_pairs[f"{candidate} vs {baseline}"] = {
        "macro_gain": float(gain.mean()),
        "macro_95ci": np.quantile(gain.mean(axis=1)[expanded_draws].mean(axis=1), [.025, .975]).tolist(),
        "GRA_gain": float(gain[:, 3].mean()),
        "GRA_95ci": np.quantile(gain[:, 3][expanded_draws].mean(axis=1), [.025, .975]).tolist(),
    }
expanded_summary = {
    "n": 72, "inputs_sha256": expanded_input_sha, "references_sha256": expanded_reference_sha,
    "reference": "Writing9 site scores", "metrics": expanded_metrics, "paired": expanded_pairs,
    "prediction_files_sha256": {name: bench.sha(expanded_root / (name.lower().replace(" ", "-") + ".json"))
                                for name in expanded_predictions},
}
bench.write_json(expanded_root / "checkpoint-evaluation.json", expanded_summary)
expanded_table = pd.DataFrame.from_dict({
    name: {"Macro MAE": m["macro_mae"], **m["criterion_mae"], **m["band_mae"]}
    for name, m in expanded_metrics.items()
}, orient="index")
display(Markdown("### Frozen checkpoint results · 72 Writing9 essays"))
display(expanded_table.round(3))
display(pd.DataFrame.from_dict(expanded_pairs, orient="index"))
display(Markdown("Reference scores come from Writing9. This table contains the four frozen "
                 "checkpoints. Gemini comparisons require separate matched predictions."))
