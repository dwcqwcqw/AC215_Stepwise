"""Shared W&B calls exercised offline before GPU submission."""
from .data import CRITERIA
from .validation import wandb_metrics


def record_probe(run, config, probe):
    run.summary.update({'generation_batch_size': config['generation_batch_size'],
                        'generation_probe_identical_scores': probe['identical_score_objects']})


def record_validation(run, step, metrics, quality, collapse):
    import wandb
    run.log({'train/global_step': step, **wandb_metrics(metrics),
             'generated_validation/gate_passed': int(quality['passed']),
             'generated_validation/collapse_alarm': int(bool(collapse))})
    for c in CRITERIA:
        run.log({'train/global_step': step,
            f'generated_validation/{c}/reference_band_errors': wandb.Table(
                columns=['reference_band', 'n', 'mae'], data=[
                    [float(b), v['n'], v['mae_with_invalid_penalty']]
                    for b, v in metrics['by_reference_band'][c].items()])})


def record_final(run, best, stopping, blocks):
    run.summary.update({'best_validation_mae': best['selection_mae'] if best['step'] is not None else None,
        'quality_gate_passed': best.get('quality_gate', {}).get('passed', False),
        'best_step': best['step'], 'stop_reason': stopping['reason'], 'adapted_decoder_layers': len(blocks)})
