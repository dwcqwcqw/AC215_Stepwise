"""Regenerate the GitHub report charts from the frozen evaluation receipt."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORT = Path(__file__).resolve().parents[1] / 'docs/ms3/matched-cloud'
RECEIPT = json.loads((REPORT / 'final-matched-comparison.json').read_text())
RESULTS = RECEIPT['results']
WINNER = 'ModernBERT MoE 4096'
ORDER = [WINNER, 'Qwen3.5 0.8B LoRA', 'Gemini + RAG', 'Gemini no RAG']
LABELS = ['ModernBERT MoE', 'Qwen3.5 0.8B LoRA',
          'Gemini 3.8 Flash + RAG', 'Gemini 3.8 Flash, no RAG']
COLORS = ['#126b64', '#5673a3', '#ae5432', '#bf8655']
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': '#334155', 'text.color': '#172536'})


def save(fig, name):
    fig.savefig(REPORT / name, dpi=170, bbox_inches='tight', facecolor='white', pad_inches=.18)
    plt.close(fig)


def overall():
    fig, ax = plt.subplots(figsize=(8.4, 3.4), layout='constrained')
    values = [RESULTS[k]['macro_mae'] for k in ORDER]
    bars = ax.barh(LABELS, values, color=COLORS, height=.57)
    ax.bar_label(bars, fmt='%.3f', padding=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.66)
    ax.set_xlabel('Mean absolute error (IELTS band points) · lower is better')
    ax.set_title('Overall scoring error on the same 70 essays', loc='left', weight='bold')
    ax.xaxis.grid(alpha=.16)
    ax.set_axisbelow(True)
    save(fig, 'matched-blind-overall.png')


def criteria():
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), sharey=True)
    fig.subplots_adjust(bottom=.20, top=.86, hspace=.43, wspace=.18)
    titles = ('TR · Task Response', 'CC · Coherence and Cohesion',
              'LR · Lexical Resource', 'GRA · Grammatical Range and Accuracy')
    for ax, code, title in zip(axes.flat, ('TR', 'CC', 'LR', 'GRA'), titles):
        values = [RESULTS[k]['criterion_mae'][code] for k in ORDER]
        bars = ax.bar(range(len(ORDER)), values, color=COLORS, width=.7)
        ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.yaxis.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 2.08)
    for ax in axes[:, 0]:
        ax.set_ylabel('MAE (band points)')
    fig.suptitle('Four IELTS criteria on the same 70 essays', weight='bold', x=.08, ha='left')
    fig.legend(axes[0, 0].containers[0], LABELS, loc='lower center', ncol=2, frameon=False, fontsize=9)
    save(fig, 'matched-blind-criteria.png')


def bands():
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), sharey=True)
    fig.subplots_adjust(bottom=.25, top=.81, wspace=.18)
    for ax, key, name in zip(axes, ('low', 'mid', 'high'), ('Low (≤5.5)', 'Middle (6–7)', 'High (≥7.5)')):
        values = [RESULTS[k]['band_mae'][key] for k in ORDER]
        bars = ax.bar(range(len(ORDER)), values, color=COLORS, width=.75)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
        ax.set_title(f"{name}\nn = {RESULTS[WINNER]['band_n'][key]} criterion ratings", fontsize=11)
        ax.set_xticks([])
        ax.yaxis.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 3.27)
    axes[0].set_ylabel('MAE (band points)')
    fig.suptitle('Error by Writing9 reference score', weight='bold', x=.08, ha='left')
    fig.legend(axes[0].containers[0], LABELS, loc='lower center', ncol=2, frameon=False, fontsize=9)
    save(fig, 'matched-blind-bands.png')


def intervals():
    fig, ax = plt.subplots(figsize=(8.7, 3.7), layout='constrained')
    comparisons = RECEIPT['paired_bootstrap']
    for y, k, flip in [(0, f'Qwen3.5 0.8B LoRA vs {WINNER}', True),
                       (1, f'{WINNER} vs Gemini + RAG', False),
                       (2, f'{WINNER} vs Gemini no RAG', False)]:
        for metric, label, offset, color in [('macro', 'Four criteria', -.11, '#126b64'),
                                               ('grammar', 'Grammar', .11, '#935018')]:
            effect = comparisons[k][f'{metric}_gain']
            lo, hi = comparisons[k][f'{metric}_gain_95ci']
            if flip:
                effect, lo, hi = -effect, -hi, -lo
            ax.errorbar(effect, y + offset, xerr=[[effect - lo], [hi - effect]],
                        fmt='o', capsize=4, color=color, label=label if y == 0 else None)
    ax.set_yticks(range(3), [LABELS[i] for i in (1, 2, 3)])
    ax.set_ylim(2.45, -.5)
    ax.axvline(0, color='#475569', ls='--', lw=1)
    ax.xaxis.grid(alpha=.16)
    ax.set_xlim(-.05, 1.05)
    ax.set_xlabel('Baseline MAE − ModernBERT MoE MAE (band points)')
    ax.set_title('Paired error reductions for ModernBERT MoE', loc='left', weight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    save(fig, 'matched-blind-intervals.png')


def validation_focus():
    history = json.loads((REPORT / 'moe-4096-validation-history.json').read_text())
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.5),
                             gridspec_kw={'width_ratios': [3, 1]}, layout='constrained')
    for ax, phase, title, selected in zip(
        axes, ('head', 'joint'), ('Frozen encoder', 'Encoder and head'), (12, 2)
    ):
        rows = [row for row in history if row['stage'] == phase]
        epochs = [row['epoch'] for row in rows]
        for group, key, label, color in (
            ('criterion_mae', 'GRA', 'Grammar', '#126b64'),
            ('band_mae', 'low', 'Low band', '#ae5432'),
            ('band_mae', 'mid', 'Middle band', '#5673a3'),
        ):
            ax.plot(epochs, [row[group][key] for row in rows], 'o-', label=label, color=color)
        ax.axvline(selected, color='#64748b', ls='--', lw=1)
        ax.set_title(title)
        ax.set_xticks(epochs)
        ax.set_xlabel('Epoch within phase')
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Validation MAE (band points)')
    axes[0].legend(loc='best', frameon=False)
    fig.suptitle('ModernBERT MoE validation by grammar and reference band', weight='bold')
    save(fig, 'moe-validation-focus.png')


def joint_training():
    history = json.loads((REPORT / 'moe-4096-validation-history.json').read_text())
    rows = [row for row in history if row['stage'] == 'joint']
    epochs = [row['epoch'] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout='constrained')
    for ax, key, title, ylabel, color in (
        (axes[0], 'training_loss', 'Training loss', 'Weighted Smooth L1 loss', '#5673a3'),
        (axes[1], 'objective', 'Validation selection metric', 'Mean MAE (band points)', '#126b64'),
    ):
        values = [row[key] for row in rows]
        ax.plot(epochs, values, 'o-', color=color, linewidth=2)
        ax.axvline(2, color='#64748b', ls='--', lw=1, label='Selected epoch')
        for epoch, value in zip(epochs, values):
            ax.annotate(f'{value:.3f}', (epoch, value), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=9)
        ax.set_xticks(epochs)
        ax.set_xlabel('Joint training epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=.15)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle('ModernBERT MoE joint fine-tuning', weight='bold')
    save(fig, 'moe-joint-training.png')


if __name__ == '__main__':
    overall()
    criteria()
    bands()
    intervals()
    validation_focus()
    joint_training()
