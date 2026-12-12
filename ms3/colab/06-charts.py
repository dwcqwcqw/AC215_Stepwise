# @title 6 · Visualize the matched development evaluation
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

names={"qwen":"Qwen3.5-0.8B","modernbert":"ModernBERT-base",
       "flan":"FLAN-T5-small encoder","deberta":"DeBERTa-v3-small","deepseek":"DeepSeek-R1-Distill-Qwen-1.5B"}
results=json.loads((INPUTS/"previous-head-results.json").read_text())
for name in ("deberta","deepseek"):
    path=WORK/name/"result.json"
    if path.exists():
        results[name]=json.loads(path.read_text())
        results[name]["source"]="Colab T4 " + results[name].get("backbone_precision","FP32")
criteria=("TR","CC","LR","GRA")
summary=[]
for name, record in results.items():
    for arm in ("control","diverse"):
        row=record[arm]
        assert row["valid"]==256
        summary.append({"Model":names[name],"Training arm":arm,"Source":record["source"],
                        "MAE":row["selection_mae"],**{c:row["by_criterion"][c]["mae"] for c in criteria}})
metrics=pd.DataFrame(summary)
wide=metrics.pivot(index="Model",columns="Training arm",values="MAE").sort_values("diverse")
wide["diverse − control"]=wide["diverse"]-wide["control"]
wide["Run source"]=metrics.drop_duplicates("Model").set_index("Model")["Source"]
display(Markdown("### Same 256 development essays · mean absolute error (band points)\nLower is better. References are Writing9 site scores. Each training arm contains 256 essays."))
display(wide.round(4))
colors=("#5475A5","#18876C")
fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained")
pos=np.arange(len(wide))
for offset,key,color,label in [(-.18,"control",colors[0],"Control"),(.18,"diverse",colors[1],"Diverse")]:
    bars=ax.barh(pos+offset,wide[key],.32,color=color,label=label)
    ax.bar_label(bars,fmt="%.3f",padding=4,fontsize=9)
ax.set(yticks=pos,yticklabels=wide.index,xlabel="Development MAE (band points)",
       title="Training sample strategy by backbone",xlim=(0,max(wide.control.max(),wide.diverse.max())*1.15))
ax.invert_yaxis()
ax.grid(axis="x",alpha=.20)
ax.set_axisbelow(True)
ax.legend(loc="center left", bbox_to_anchor=(1.015,.5), frameon=False)
plt.show()

trait=metrics[metrics["Training arm"]=="diverse"].set_index("Model").loc[wide.index,list(criteria)]
fig,ax=plt.subplots(figsize=(8.8,3.7),layout="constrained")
heat=ax.imshow(trait,cmap="Blues",vmin=0,vmax=max(1.6,trait.to_numpy().max()),aspect="auto")
ax.set(xticks=np.arange(4),xticklabels=criteria,yticks=np.arange(len(trait)),yticklabels=trait.index,
       title="Four criterion errors · diverse training arm")
for i in range(len(trait)):
    for j,value in enumerate(trait.iloc[i]):
        ax.text(j,i,f"{value:.3f}",ha="center",va="center",color="white" if value>1.1 else "#16212E")
fig.colorbar(heat,ax=ax,label="MAE (band points)")
plt.show()

adapter_path=WORK/"deberta-lora/result.json"
if adapter_path.exists():
    history=json.loads(adapter_path.read_text())
    loss=pd.DataFrame(history["training_loss"])
    assert len(loss)==16 and loss.step.tolist()==list(range(1,17))
    fig,(ax,ev)=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    ax.plot(loss.step,loss.smooth_l1,"o-",color=colors[0],markersize=3)
    ax.set(xlabel="Optimizer step",ylabel="Smooth L1 training loss",title="DeBERTa LoRA training")
    ax.grid(alpha=.2)
    points=[history["initial"]["selection_mae"],history["step16"]["selection_mae"]]
    bars=ev.bar(["Frozen head","LoRA step 16"],points,color=colors)
    ev.bar_label(bars,fmt="%.4f",padding=3)
    ev.set(ylabel="Development MAE (band points)",title="Same 256 essays",ylim=(0,max(points)*1.18))
    plt.show()
    print("LoRA selection gate passed:",history["adapter_selected"],
          "| effective parameter update verified:",history["adapter_proof"]["selected_encoder_update_present"])
published_path=WORK/"published-modernbert-result.json"
if published_path.exists():
    reference=json.loads(published_path.read_text())
    m=reference["validation"]
    display(Markdown("### Published IELTS checkpoint · separate reference\nThe author trained the ModernBERT MLP with ELLIPSE transfer and 7,069 IELTS essays. We verified zero exact essay or ID matches between the current development rows and the declared 8,049-row IELTS source."))
    display(pd.DataFrame([{"Model":"IELTS ModernBERT MLP","MAE":m["selection_mae"],
                           **{c:m["by_criterion"][c]["mae"] for c in criteria},
                           "Valid":m["valid"]}]).round(4))

display(Markdown("TR = Task Response · CC = Coherence and Cohesion · LR = Lexical Resource · GRA = Grammatical Range and Accuracy."))
