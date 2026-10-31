import hashlib
import json
from pathlib import Path
import pytest
from ms3 import recovery

URI = 'gs://stepwise-ms3-output-238092527041/stepwise-ms3-recovery-test/training/attempt-' + 'a' * 32
SIGNATURE = hashlib.sha256(b'fixed-training-plan').hexdigest()


def test_fingerprint_binds_plan_data_precision_and_immutable_image():
    audit = {k:'a'*64 for k in ('source_sha256','train_sha256','validation_sha256','test_sha256')}
    config = {'model':'pinned-model','revision':'pinned-revision','learning_rate':.0002}
    first = recovery.fingerprint(config,audit,'fp16','image@sha256:one')
    assert recovery.fingerprint(dict(reversed(list(config.items()))),audit,'fp16','image@sha256:one') == first
    assert recovery.fingerprint({**config,'learning_rate':.001},audit,'fp16','image@sha256:one') != first
    assert recovery.fingerprint(config,{**audit,'train_sha256':'b'*64},'fp16','image@sha256:one') != first
    assert recovery.fingerprint(config,audit,'fp32','image@sha256:one') != first
    assert recovery.fingerprint(config,audit,'fp16','image@sha256:two') != first


class Bucket:
    def __init__(self):
        self.objects = {}
        self.order = []

    def blob(self, name):
        parent = self
        class Blob:
            def upload_from_filename(self, path, if_generation_match):
                self.upload_from_string(Path(path).read_bytes(), if_generation_match)

            def upload_from_string(self, data, if_generation_match, content_type=None):
                assert if_generation_match == 0 and name not in parent.objects
                parent.objects[name] = data.encode() if isinstance(data, str) else data
                parent.order.append(name)

            def download_as_bytes(self):
                return parent.objects[name]
        return Blob()


def checkpoint(folder):
    folder.mkdir()
    for name in recovery.REQUIRED:
        (folder / name).write_bytes(b'owned training state')
    (folder / 'trainer_state.json').write_text(json.dumps({'global_step': 64}))
    return folder


def test_complete_checkpoint_manifest_is_last_and_all_objects_are_create_only(tmp_path):
    bucket = Bucket()
    uri = recovery.publish(checkpoint(tmp_path/'checkpoint'), URI, SIGNATURE, 64, 'fp32', bucket)
    assert bucket.order[-1].endswith('/manifest.json')
    assert all('/recovery/checkpoint-64/' in name for name in bucket.order)
    restored = recovery.restore(uri, tmp_path/'restored', SIGNATURE, 'fp32', bucket)
    assert restored['step'] == 64
    assert (tmp_path/'restored'/'optimizer.pt').read_bytes() == b'owned training state'
    # The final ordinary artifact upload uses /result/checkpoints, a distinct prefix.
    assert all('/result/' not in name for name in bucket.order)


def test_incomplete_checkpoint_is_never_published(tmp_path):
    folder = checkpoint(tmp_path/'checkpoint')
    (folder/'optimizer.pt').unlink()
    bucket = Bucket()
    with pytest.raises(ValueError, match='lacks training state'):
        recovery.publish(folder, URI, SIGNATURE, 64, 'fp32', bucket)
    assert not bucket.objects


def test_resume_refuses_changed_training_plan_and_corrupted_objects(tmp_path):
    bucket = Bucket()
    uri = recovery.publish(checkpoint(tmp_path/'checkpoint'), URI, SIGNATURE, 64, 'fp32', bucket)
    with pytest.raises(ValueError, match='does not match'):
        recovery.restore(uri, tmp_path/'wrong-plan', 'b'*64, 'fp32', bucket)
    name = next(k for k in bucket.objects if k.endswith('/optimizer.pt'))
    bucket.objects[name] = b'changed'
    with pytest.raises(ValueError, match='checksum mismatch'):
        recovery.restore(uri, tmp_path/'corrupted', SIGNATURE, 'fp32', bucket)


def test_recovery_cannot_write_outside_destination_or_use_another_bucket(tmp_path):
    with pytest.raises(ValueError, match='MS3 training attempt'):
        recovery.location(URI.replace(recovery.BUCKET, 'another-bucket'), Bucket())
    manifest = {'schema':1,'step':64,'precision':'fp32','training_fingerprint':SIGNATURE,
                'files': {n:{'bytes':1,'sha256':'a'*64} for n in recovery.REQUIRED}}
    manifest['files']['../outside.json'] = {'bytes':1,'sha256':'a'*64}
    with pytest.raises(ValueError, match='Invalid checkpoint file'):
        recovery.validate_manifest(manifest, SIGNATURE, 'fp32')


def test_fp16_recovery_requires_loss_scaler_state(tmp_path):
    with pytest.raises(ValueError, match='lacks training state'):
        recovery.publish(checkpoint(tmp_path/'checkpoint'), URI, SIGNATURE, 64, 'fp16', Bucket())
