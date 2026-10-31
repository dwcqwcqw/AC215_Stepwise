"""Compile a Vertex AI Pipeline that launches the containerized ML workflow.

The custom job executes verified preprocessing, LoRA training and held-out evaluation.
Compile with kfp and google-cloud-pipeline-components installed. Compilation is free;
submission must follow the quota/cost review in ms3/README.md.
"""
import argparse
import json
from pathlib import Path
from .launch_pilot import GPU_ENV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runtime/ms3/pipeline.json')
    args = parser.parse_args()
    from kfp import compiler, dsl
    from google_cloud_pipeline_components.v1.custom_job import CustomTrainingJobOp

    lock = json.loads(Path('data/ms3/sources.lock.json').read_text())['sources'][0]

    @dsl.pipeline(name='stepwise-ms3-training-evaluation')
    def pipeline(project: str, location: str, service_account: str,
                 image: str, output_uri: str, wandb_entity: str, wandb_secret: str,
                 strategy: str = 'SPOT', config: str = 'ms3/config.json', timeout: str = '7200s',
                 training_batch_size: int = 1, machine_type: str = 'n1-standard-4',
                 resume_uri: str = '', accelerator_type: str = 'NVIDIA_TESLA_T4'):
        CustomTrainingJobOp(
            project=project, location=location, display_name='stepwise-ms3-lora',
            service_account=service_account, timeout=timeout, strategy=strategy,
            restart_job_on_worker_restart=False,
            worker_pool_specs=[{
                'machine_spec': {'machine_type': machine_type,
                                 'accelerator_type': accelerator_type, 'accelerator_count': 1},
                'replica_count': 1,
                'container_spec': {'image_uri': image, 'args': [
                    '--source-url', lock['url'], '--source-sha256', lock['sha256'],
                    '--output-uri', output_uri, '--config', config, '--resume-uri', resume_uri], 'env': [
                        {'name': 'WANDB_ENTITY', 'value': wandb_entity},
                        {'name': 'WANDB_SECRET_RESOURCE', 'value': wandb_secret}, *GPU_ENV,
                        {'name': 'MS3_TRAIN_IMAGE', 'value': image},
                        {'name': 'MS3_TRAIN_BATCH_SIZE', 'value': str(training_batch_size)}]},
            }]).set_caching_options(False)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(pipeline_func=pipeline, package_path=args.output)
    # GCPC 2.19 exposes scheduling strategy but not the existing disable_retries field.
    # Add that field to the generated CustomJob payload to bound repeated GPU work.
    spec = json.loads(Path(args.output).read_text())
    container = spec['deploymentSpec']['executors']['exec-custom-training-job']['container']
    payload_index = container['args'].index('--payload') + 1
    payload = container['args'][payload_index]
    if payload.count('"scheduling": {') != 1:
        raise ValueError('Unexpected GCPC payload; review before submitting')
    container['args'][payload_index] = payload.replace('"scheduling": {', '"scheduling": {"disable_retries": true, ', 1)
    Path(args.output).write_text(json.dumps(spec, indent=2))


if __name__ == '__main__':
    main()
