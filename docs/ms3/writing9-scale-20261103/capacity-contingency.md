# Conditional local model-capacity pilot

This is prepared code, not a completed experiment. It must not run until the registered 4,096-family scale pipeline finishes. It is allowed only if that round fails its development spending screen or retains a candidate without a selected encoder update, and only while the fresh 16-family predictions remain unopened. A successful scale screen with an actual selected fine-tune stops this contingency.

The alternative is the official [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), pinned to `15852e8c16360a2fea060d615a32b45270f8a8fc`. The public model API reports a 4,548,221,488-byte safetensors weight file. Its official model card does not establish IELTS scoring accuracy. A model download retains at least 8 GiB of local disk headroom; it neither starts a cloud GPU job nor calls Gemini. Credentials are not downloaded or written by this helper.

The initial experiment retains the existing 1,024-family training pilot and 256-family development set. It uses prompt and essay inputs only, full text, FP32/eager MPS, batch one and the existing memory protection. There is no feature reuse across model versions. Eight short/long **training** cases must yield finite 4,096-wide features within the bounded local resource probe before supervised training. The previous model uses 2,048-wide features.

The heads use the same training-family cross-validation and regularization candidates. At most one selected-head warm-start rank-8 last-attention q/v adaptation control is prepared, with the same 32-step, effective-batch-8 limit and learning rates. Complete development metrics, each criterion's MAE and score distribution are recorded offline at every validation event. Model size and head dimension both change, so any practical candidate comparison is not a clean causal estimate of the effect of parameter count alone.

Before that additional adapter control, the 2B frozen-head candidate must lower development MAE by at least 0.03 relative to the final selected 0.8B scale candidate, retain complete noncollapsed outputs, and avoid any criterion regression above 0.10. Failing this local screen ends the capacity pilot without an adapter run, held-out prediction or paid call. The model download, eight-row probe and feature stage have separate bounded runtimes; failures retain evidence and do not trigger paid GPU replacement.

`ms3.qwen_capacity` changes model constants only inside its fresh process. It leaves the previously frozen `qwen_numeric.py` and `qwen_evaluate.py` source files untouched. The plan records exact model/data/source hashes before the first new-model probe, and stages retain receipts and failures. It contains no held-out inference, paid comparison or deployment command. Those steps require separate frozen selection and the unchanged cumulative budget and quality gates.

Only after the trigger is verified and the previous accelerator process exits:

```sh
.ms3-local-test/bin/python -m ms3.qwen_capacity --stage download
.ms3-local-test/bin/python -m ms3.qwen_capacity --stage probe
.ms3-local-test/bin/python -m ms3.qwen_capacity --stage features
.ms3-local-test/bin/python -m ms3.qwen_capacity --stage head-init
.ms3-local-test/bin/python -m ms3.qwen_capacity --stage finetune
```

Run model stages sequentially with offline model loading after the download. A failed memory/speed probe does not authorize an automatic paid GPU replacement. Website-label agreement remains distinct from examiner accuracy.
