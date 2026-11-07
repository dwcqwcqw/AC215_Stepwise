# @title 3 · Train DeBERTa scoring heads and a 16-step LoRA adapter on the T4
from ms3 import diversity_adapter as adapter
import gc, shutil, torch

assert torch.cuda.is_available()
def ready_model(name, filenames, folder):
    model, revision = bench.MODELS[name]
    target = WORK/folder
    target.mkdir(exist_ok=True)
    for filename in filenames:
        stored = Path(hf_hub_download(model,filename,revision=revision,token=False))
        link=target/filename
        if not link.exists():
            link.symlink_to(stored)
    expected_path,expected_hash=bench.WEIGHTS[name]
    assert bench.sha(WORK/expected_path)==expected_hash

def keep_incomplete(name):
    path=WORK/name
    if path.is_dir() and not (path/"result.json").exists():
        import time
        path.rename(WORK/f"{name}-interrupted-{time.time_ns()}")

ready_model("deberta", ["config.json","tokenizer_config.json","spm.model","pytorch_model.bin"], "deberta-weights")
if not (WORK/"deberta/result.json").exists():
    keep_incomplete("deberta")
    bench.fit(WORK,"deberta","cuda")
gc.collect()
torch.cuda.empty_cache()
if not (WORK/"deberta-lora/result.json").exists():
    keep_incomplete("deberta-lora")
    adapter.run(WORK,"deberta","cuda")
gc.collect()
torch.cuda.empty_cache()
deberta_fit=json.loads((WORK/"deberta/result.json").read_text())
deberta_lora=json.loads((WORK/"deberta-lora/result.json").read_text())
assert deberta_lora["adapter_proof"]["selected_encoder_update_present"]
print("DeBERTa GPU training complete:", {
    "diverse_head_mae":deberta_fit["diverse"]["selection_mae"],
    "lora_step16_mae":deberta_lora["step16"]["selection_mae"],
    "selected":deberta_lora["adapter_selected"],"gpu":torch.cuda.get_device_name(0)})
