"""Create-only recovery checkpoints in the already-authorized MS3 bucket."""
import hashlib
import json
from pathlib import Path
import re

BUCKET = 'stepwise-ms3-output-238092527041'
REQUIRED = {'adapter_model.safetensors', 'adapter_config.json', 'optimizer.pt',
            'scheduler.pt', 'rng_state.pth', 'trainer_state.json'}
FIELDS = ('model', 'revision', 'seed', 'max_length', 'train_limit', 'validation_limit',
          'test_limit', 'epochs', 'learning_rate', 'batch_size',
          'gradient_accumulation_steps', 'lora_r', 'lora_alpha',
          'gradient_checkpointing', 'pad_to_max_length')


def fingerprint(config, audit, precision, image=None):
    value = {'config': {k: config.get(k) for k in FIELDS}, 'precision': precision, 'image': image,
             'data': {k: audit[k] for k in ('source_sha256', 'train_sha256',
                                           'validation_sha256', 'test_sha256')}}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def location(uri, bucket=None):
    match = re.fullmatch(r'gs://' + BUCKET + r'/([a-z][a-z0-9-]+/(?:training/)?attempt-[a-f0-9]{32})(/recovery/checkpoint-\d+)?', uri)
    if not match:
        raise ValueError('Recovery must stay in a unique MS3 training attempt')
    if bucket is None:
        from google.cloud import storage
        bucket = storage.Client().bucket(BUCKET)
    return bucket, match[1] + (match[2] or '')


def validate_manifest(value, expected, precision):
    if (value.get('schema') != 1 or value.get('training_fingerprint') != expected
            or value.get('precision') != precision or not isinstance(value.get('step'), int)
            or value['step'] <= 0):
        raise ValueError('Checkpoint training configuration/data does not match')
    files = value.get('files', {})
    required = REQUIRED | ({'scaler.pt'} if precision == 'fp16' else set())
    if not required <= set(files):
        raise ValueError('Recovery checkpoint lacks training state')
    for name, metadata in files.items():
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name) or
                Path(name).suffix not in {'.json', '.safetensors', '.pt', '.pth', '.bin', '.md'}
                or not re.fullmatch(r'[a-f0-9]{64}', metadata.get('sha256', ''))
                or not isinstance(metadata.get('bytes'), int) or metadata['bytes'] < 0):
            raise ValueError('Invalid checkpoint file manifest')


def publish(folder, artifact_uri, signature, step, precision, bucket=None):
    if '/recovery/' in artifact_uri:
        raise ValueError('Publish under an attempt, not another checkpoint')
    folder = Path(folder)
    files = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.is_symlink():
            raise ValueError('Expected a flat checkpoint of regular files')
        data = path.read_bytes()
        files[path.name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    manifest = {'schema': 1, 'step': step, 'precision': precision,
                'training_fingerprint': signature, 'files': files}
    validate_manifest(manifest, signature, precision)
    bucket, prefix = location(artifact_uri, bucket)
    prefix += '/recovery/checkpoint-' + str(step)
    for name in files:
        bucket.blob(prefix + '/' + name).upload_from_filename(str(folder / name), if_generation_match=0)
    # Only a final manifest marks a checkpoint complete. No listing/delete right is needed.
    bucket.blob(prefix + '/manifest.json').upload_from_string(
        json.dumps(manifest), content_type='application/json', if_generation_match=0)
    uri = 'gs://' + BUCKET + '/' + prefix
    print(json.dumps({'event': 'recovery_checkpoint_uploaded', 'step': step, 'uri': uri}), flush=True)
    return uri


def restore(uri, destination, signature, precision, bucket=None):
    if '/recovery/checkpoint-' not in uri:
        raise ValueError('An explicit completed recovery checkpoint URI is required')
    bucket, prefix = location(uri, bucket)
    manifest = json.loads(bucket.blob(prefix + '/manifest.json').download_as_bytes())
    validate_manifest(manifest, signature, precision)
    if uri.rsplit('checkpoint-', 1)[1] != str(manifest['step']):
        raise ValueError('Recovery URI and checkpoint step differ')
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Restore into a new empty local directory')
    destination.mkdir(parents=True, exist_ok=True)
    for name, metadata in manifest['files'].items():
        data = bucket.blob(prefix + '/' + name).download_as_bytes()
        if len(data) != metadata['bytes'] or hashlib.sha256(data).hexdigest() != metadata['sha256']:
            raise ValueError('Checkpoint object checksum mismatch')
        (destination / name).write_bytes(data)
    state = json.loads((destination / 'trainer_state.json').read_text())
    if state['global_step'] != manifest['step']:
        raise ValueError('Checkpoint step does not match its manifest')
    return manifest


def callback(artifact_uri, signature, precision):
    from transformers import TrainerCallback

    class RecoveryUpload(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            publish(Path(args.output_dir) / f'checkpoint-{state.global_step}',
                    artifact_uri, signature, state.global_step, precision)
    return RecoveryUpload()
