"""Export report figures from verified formal receipts and paired metrics only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

root=Path(__file__).resolve().parents[1]
font_path=Path('/System/Library/Fonts/Supplemental/Arial.ttf')
if font_path.exists():font_manager.fontManager.addfont(str(font_path))
plt.rcParams.update({'font.family':'Arial' if font_path.exists() else 'DejaVu Sans','font.size':12,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':'#202041','text.color':'#202041',
    'xtick.color':'#51516b','ytick.color':'#51516b','svg.fonttype':'none',
    'savefig.facecolor':'white','axes.titleweight':'bold'})
receipt=json.loads((root/'docs/ms3/qwen-formal-receipt.json').read_text())
history=json.loads((root/'docs/ms3/learning-curves.json').read_text())
comparison=json.loads((root/'docs/ms3/comparison.json').read_text())
assert receipt['status']=='completed' and comparison['records']==96
fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
for key,label,color,marker in [('loss','Training','#6550dd',None),('eval_loss','Validation','#147d80','o')]:
    rows=[r for r in history if isinstance(r.get(key),(int,float)) and 'step' in r]
    assert rows,label
    ax.plot([r['step'] for r in rows],[r[key] for r in rows],label=label,
        color=color,linewidth=1.7,marker=marker,markersize=4)
ax.set(xlabel='Reported training step',ylabel='Completion-token cross entropy',
       title='Stepwise: actual training and validation loss',xlim=(0,None),ylim=(0,None))
ax.legend(frameon=False);ax.grid(axis='y',alpha=.18)
fig.supxlabel(f"Qwen3.5-0.8B LoRA | W&B {receipt['wandb_run_id']} | Loss is not band-score accuracy.",fontsize=9,color='#71718b')
for ext in ['png','svg']:fig.savefig(root/f'docs/ms3/learning-curves.{ext}',dpi=180)
plt.close(fig)
names=['training_median','gemini_rag','unadapted_qwen','adapted_qwen']
labels=['Training median','Gemini / RAG','Unadapted Qwen','Adapted Qwen']
values=[comparison['models'][n]['macro_mae_valid'] for n in names]
fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
bars=ax.barh(labels,[float('nan') if v is None else v for v in values],
             color=['#b5b2c5','#147d80','#a79be9','#6550dd'],height=.56)
ax.invert_yaxis()
for bar,v,n in zip(bars,values,names):
    label='No valid outputs' if v is None else f'{v:.3f} ({comparison["models"][n]["valid"]}/96 valid)'
    ax.text(.03 if v is None else v+.025,bar.get_y()+bar.get_height()/2,label,va='center',fontsize=11)
ax.set(xlabel='Macro criterion MAE, band points (lower is better)',
       title='Agreement with third-party labels on the same 96 essays',
       xlim=(0,max([v for v in values if v is not None],default=0)+.55))
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.supxlabel('12 prompt/essay families; 68 of 96 essays in the largest. Not examiner accuracy.',fontsize=9,color='#71718b')
for ext in ['png','svg']:fig.savefig(root/f'docs/ms3/comparison.{ext}',dpi=180)
plt.close(fig)
print('Exported actual-data charts with Matplotlib '+matplotlib.__version__)
