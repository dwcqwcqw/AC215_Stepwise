# @title 5 · Evaluate the published IELTS ModernBERT checkpoint as a separate reference
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel
from safetensors.torch import load_file
from ms3.validation import summarize
from ms3.local_baseline import rounded
import numpy as np
from torch import nn

published_id="saugataroy/ielts-task2-modernbert-base-mlp"
published_revision="b6354e80f42831134e5d8c0747b739a42e571eaa"
published_hash="6871a120be79fa3354d545ec8dc030a1a3833e9f26f4340bd66935b4acb5742b"
published_output=WORK/"published-modernbert-result.json"
overlap=json.loads((INPUTS/"published-model-source-overlap.json").read_text())
assert overlap["dev_rows"]==256 and overlap["normalized_essay_overlap"]==0 and overlap["exact_id_overlap"]==0
if not published_output.exists():
    downloaded={}
    for name in ("config.json","provenance.json","tokenizer.json","tokenizer_config.json",
                 "special_tokens_map.json","model.safetensors"):
        downloaded[name]=Path(hf_hub_download(published_id,name,revision=published_revision,token=False))
    provenance=json.loads(downloaded["provenance.json"].read_text())
    assert provenance["training_configuration"]["dataset_revision"]=="fa42fa7a2b02941e002cfbf5146c3176ba21f413"
    assert provenance["weights_sha256"]==published_hash and bench.sha(downloaded["model.safetensors"])==published_hash
    published_config=json.loads(downloaded["config.json"].read_text())
    assert published_config["targets"]==["TR","CC","LR","GRA"]
    config=ModernBertConfig.from_dict(published_config["encoder_config"])
    config.reference_compile=False
    config._attn_implementation="eager"
    encoder=ModernBertModel(config)
    head=nn.Sequential(nn.Linear(config.hidden_size,1376),nn.GELU(),nn.Dropout(.1),nn.Linear(1376,4))
    weights=load_file(str(downloaded["model.safetensors"]),device="cpu")
    encoder.load_state_dict({k.removeprefix("encoder."):v for k,v in weights.items() if k.startswith("encoder.")})
    head.load_state_dict({k.removeprefix("head.network."):v for k,v in weights.items() if k.startswith("head.network.")})
    del weights
    encoder=encoder.to("cuda").eval()
    head=head.to("cuda").eval()
    tokenizer=AutoTokenizer.from_pretrained(downloaded["tokenizer.json"].parent,
                                           config=config,local_files_only=True,trust_remote_code=False)
    values=[]
    with torch.inference_mode():
        for start in range(0,len(development),8):
            rows=development[start:start+8]
            batch=tokenizer([row["prompt"] for row in rows],[row["essay"] for row in rows],
                            padding=True,truncation=False,return_tensors="pt")
            assert batch["input_ids"].shape[1]<=published_config["max_length"]
            mask=torch.tensor([[part==1 for part in batch.sequence_ids(i)] for i in range(len(rows))],device="cuda")
            batch.pop("token_type_ids",None)
            hidden=encoder(**batch.to("cuda")).last_hidden_state
            essay_mean=(hidden*mask[...,None]).sum(1)/mask.sum(1)[:,None]
            scores=(head(essay_mean)+4.5).cpu().numpy()
            assert np.isfinite(scores).all()
            values.extend(scores)
    metrics=summarize(development,[dict(zip(("TR","CC","LR","GRA"),row.tolist())) for row in rounded(np.array(values))])
    bench.write_json(published_output,{"model":published_id,"revision":published_revision,"validation":metrics,
                                       "declared_ielts_source_exact_overlap":overlap,
                                       "local_supervised_training":False,"test_evaluated":False})
    del encoder,head
    gc.collect()
    torch.cuda.empty_cache()
published=json.loads(published_output.read_text())
print("Published ModernBERT IELTS reference | same 256 development essays | MAE:",published["validation"]["selection_mae"])
