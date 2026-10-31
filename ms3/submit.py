"""Submit only after quota, IAM, image, credentials and cost review."""
import argparse
import json
from pathlib import Path
from .launch_pilot import GPU_ENV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', default='stepwise-ac215-20261010')
    parser.add_argument('--region', required=True)
    parser.add_argument('--image', required=True, help='Built container image pinned by @sha256 digest')
    parser.add_argument('--service-account', required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--wandb-secret', required=True, help='Existing Secret Manager resource version for W&B credential')
    parser.add_argument('--wandb-entity', required=True)
    parser.add_argument('--hourly-estimate-usd', type=float, required=True)
    parser.add_argument('--other-cost-reserve-usd', type=float, default=10)
    parser.add_argument('--hours', type=float, default=2)
    parser.add_argument('--strategy', choices=['ON_DEMAND', 'SPOT'], default='SPOT')
    parser.add_argument('--config', default='ms3/config.json')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not 0 < args.hours <= 4 or args.hourly_estimate_usd <= 0 or args.other_cost_reserve_usd < 0:
        raise ValueError('Invalid cost or duration setting')
    projected = args.hours * args.hourly_estimate_usd + args.other_cost_reserve_usd
    if projected > 50:
        raise ValueError('Planned cost exceeds authorized $50 budget')
    if '@sha256:' not in args.image:
        raise ValueError('Pin the built image by digest')
    lock = json.loads(Path('data/ms3/sources.lock.json').read_text())['sources'][0]
    spec = {'worker_pool_specs': [{
        'machine_spec': {'machine_type': 'n1-standard-4', 'accelerator_type': 'NVIDIA_TESLA_T4', 'accelerator_count': 1},
        'replica_count': 1,
        'container_spec': {'image_uri': args.image, 'args': [
            '--source-url', lock['url'], '--source-sha256', lock['sha256'], '--output-uri', args.output_uri,
            '--config', args.config],
            'env': [{'name': 'WANDB_ENTITY', 'value': args.wandb_entity},
                    {'name': 'WANDB_SECRET_RESOURCE', 'value': args.wandb_secret}, *GPU_ENV]}}],
        'scheduling': {'timeout': f'{int(args.hours * 3600)}s', 'strategy': args.strategy, 'disableRetries': True},
        'service_account': args.service_account}
    # Dry-run output contains resource names only, never credential values.
    print(json.dumps({'planned_cost_usd': projected, 'job_spec': spec}, indent=2))
    if args.execute:
        from google.cloud import aiplatform
        aiplatform.init(project=args.project, location=args.region)
        job = aiplatform.CustomJob(display_name='stepwise-ms3-lora',
              worker_pool_specs=spec['worker_pool_specs'])
        job.run(service_account=args.service_account, timeout=int(args.hours * 3600),
                scheduling_strategy=args.strategy, disable_retries=True, max_wait_duration=1800, sync=False)
        print(job.resource_name)


if __name__ == '__main__':
    main()
