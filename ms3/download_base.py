"""Download only the immutable public base checkpoint during image construction."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

config = json.loads(Path('ms3/config.json').read_text())
snapshot_download(config['model'], revision=config['revision'], local_dir='/opt/stepwise-ms3-model/base',
                  allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model'])
