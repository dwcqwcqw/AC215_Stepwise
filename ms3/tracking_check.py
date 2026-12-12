"""Exercise real pinned W&B summaries, metrics and Tables offline without credentials."""
import json
import tempfile


def check():
    import wandb
    from .experiment_tracking import record_probe, record_validation, record_final
    from .validation import gate, summarize
    rows = [dict(id=str(i), family=str(i // 2), labels=dict(TR=i+4, CC=i+4, LR=i+4, GRA=i+4))
            for i in range(6)]
    metrics = summarize(rows, [r['labels'] for r in rows])
    baseline = summarize(rows, [dict(TR=0, CC=0, LR=0, GRA=0)] * len(rows))
    quality = gate(metrics, baseline, baseline)
    with tempfile.TemporaryDirectory() as folder:
        run = wandb.init(project='stepwise-ms3-offline-check', mode='offline', dir=folder,
                         config={'check_only': True}, job_type='tracking-smoke')
        try:
            assert run.settings.mode == 'offline'
            run.define_metric('generated_validation/*', step_metric='train/global_step')
            record_probe(run, {'generation_batch_size': 8}, {'identical_score_objects': 8})
            record_validation(run, 32, metrics, quality, [])
            record_final(run, {'step': 32, 'selection_mae': 0., 'quality_gate': quality},
                         {'reason': None}, list(range(24)))
            assert run.summary['generation_batch_size'] == 8
            assert run.summary['quality_gate_passed'] is True
            assert run.summary['adapted_decoder_layers'] == 24
        finally:
            run.finish()
    return {'real_wandb_offline_summaries_metrics_and_tables': 'passed', 'wandb_version': wandb.__version__}


if __name__ == '__main__':
    print(json.dumps(check()))
