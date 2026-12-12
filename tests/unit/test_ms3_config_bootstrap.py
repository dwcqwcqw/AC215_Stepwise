import json
import sys
from pathlib import Path
from unittest.mock import patch

from ms3.launch_optimization import config_bootstrap


def test_embedded_config_reaches_the_existing_worker_without_baseline_screen():
    config = json.loads(Path('ms3/finetune-4b.json').read_text())
    original_argv = sys.argv
    captured = {}

    def worker(module, run_name):
        captured.update(module=module, run_name=run_name,
                        argv=list(sys.argv), config=json.loads(Path(sys.argv[-1]).read_text()))

    try:
        with patch('runpy.run_module', side_effect=worker):
            exec(config_bootstrap(config, 'gs://example/authorized-run'), {})
    finally:
        sys.argv = original_argv
    assert captured['module'] == 'ms3.optimize_job' and captured['run_name'] == '__main__'
    assert captured['argv'][1:4] == ['--output-uri', 'gs://example/authorized-run', '--config']
    assert captured['config'] == config
    assert config['baseline_screen_margin'] is None
    assert config['microbatch_size'] * config['gradient_accumulation_steps'] == 8
    assert config['train_limit'] == 512 and config['validation_limit'] == 128
    assert config['variant_timeout_seconds'] <= 2400 and config['total_worker_timeout_seconds'] <= 2700
