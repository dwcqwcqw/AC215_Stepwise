"""Plot registered validation metrics from recalculated A/B/C results."""
import argparse
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = json.loads(Path(args.results).read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout='constrained')
    colors = {'a': '#2767ad', 'b': '#c54d43', 'c': '#dc981e'}
    names = {'a': 'A: q/v, ordinary CE', 'b': 'B: all-linear, ordinary CE',
             'c': 'C: all-linear, score weight 5'}
    for name, variant in report['variants'].items():
        history = variant['history']
        steps = [e['step'] for e in history]
        axes[0].plot(steps, [e['metrics']['selection_mae'] for e in history],
                     'o-', color=colors[name], label=names[name])
        for ax, criterion in zip(axes[1:], ['LR', 'GRA']):
            ax.plot(steps, [e['metrics']['prediction_distribution'][criterion]['dominant_fraction_valid']
                           for e in history], 'o-', color=colors[name])
    for key, style, color, label in [('baselines_by_variant', ':', '#53606c', 'Unadapted 0.8B'),
                                    ('median_baselines_by_variant', '--', '#268064', 'Training median')]:
        value = report[key]['a']['selection_mae']
        axes[0].axhline(value, linestyle=style, color=color, label=f'{label}: {value:.3f}')
    axes[0].set(title='Generated validation MAE (lower is better)', ylabel='Band-point MAE')
    for ax, criterion in zip(axes[1:], ['LR', 'GRA']):
        ax.axhline(.95, color='#53606c', linestyle='--')
        ax.set(title=f'{criterion}: fraction at most common score', ylim=(.5, 1.025))
        ax.text(33, .955, '95% rejection threshold', color='#53606c', fontsize=8)
    for ax in axes:
        ax.set(xlabel='Attempted optimizer step', xticks=[32, 64], xlim=(30, 66))
        ax.grid(alpha=.16)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8, loc='upper right')
    fig.suptitle('Qwen3.5-0.8B: no candidate passed the registered gates', fontsize=14)
    fig.savefig(args.output, dpi=170)


if __name__ == '__main__':
    main()
