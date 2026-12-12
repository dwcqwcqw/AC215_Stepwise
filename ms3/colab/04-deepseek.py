# @title 4 · Train DeepSeek scoring heads on the same GPU and two sample arms
from transformers import AutoConfig, AutoModel, AutoTokenizer

ready_model("deepseek", ["config.json","tokenizer.json","tokenizer_config.json","model.safetensors"], "model")
original_loader = bench.load_backbone
def t4_loader(root,name,device):
    if name != "deepseek":
        return original_loader(root,name,device)
    # The FP16 attempt failed the finite-feature check after all 768 rows.
    # Use full precision for the rerun and retain that attempt in the runtime folder.
    locator=root/"model"
    options=dict(local_files_only=True,trust_remote_code=False)
    tokenizer=AutoTokenizer.from_pretrained(locator,**options)
    tokenizer.padding_side="right"
    config=AutoConfig.from_pretrained(locator,**options)
    config.use_cache=False
    model=AutoModel.from_pretrained(locator,config=config,dtype=torch.float32,
                                   attn_implementation="eager",device_map={"":device},**options)
    return tokenizer,model.requires_grad_(False).eval()

if not (WORK/"deepseek/result.json").exists():
    keep_incomplete("deepseek")
    bench.load_backbone=t4_loader
    try:
        bench.fit(WORK,"deepseek","cuda")
    finally:
        bench.load_backbone=original_loader
    result=json.loads((WORK/"deepseek/result.json").read_text())
    result["backbone_precision"]="FP32"
    result["discarded_fp16_attempt"]="Incomplete or invalid features"
    result["gpu"]=torch.cuda.get_device_name(0)
    bench.write_json(WORK/"deepseek/result.json",result)
gc.collect()
torch.cuda.empty_cache()
print("DeepSeek scoring-head training complete on",torch.cuda.get_device_name(0))
