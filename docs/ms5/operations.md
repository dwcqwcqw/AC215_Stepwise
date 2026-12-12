# MS5 operations

## Build the release

Use the repository root and the tools in the README. For GCP operations install gcloud, kubectl and gke-gcloud-auth-plugin, then sign in to the authorized Stepwise project. Keep any kubeconfig and auth files outside version control. The two official PDFs moved to new IELTS URLs. The December refresh changed the PDF hashes but preserved all 95 descriptor records and 26 criteria records. The importer rechecks downloaded bytes before replacing a recognized prior version.

```bash
make run
npm ci && npm run build
python3 -m scripts.ms5_train
bash deploy/k8s/stage.sh
repo=us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise
tag=$repo/ms5:$(git rev-parse --short=12 HEAD)
bash deploy/k8s/build.sh runtime/ms5/image "$tag" Dockerfile
digest=$(gcloud artifacts docker images describe "$tag" --format='value(image_summary.digest)')
```

The private image base contains the MS3 model, tokenizer, isolated CPU inference environment and offline embedding weights. Rebuilding this image requires read access to Stepwise Artifact Registry. The build context contains only tracked app sources, frontend output, evaluated calibration and the two public rubric sources' vector index. Local auth and raw essays are excluded.

## One-time infrastructure setup

Use the existing cluster for normal releases. These steps assume the Stepwise VPC, Artifact Registry repository, Cloud Build service account, runtime identity and IAM-protected Cloud Run service from the prior release. Creating a new cluster and load balancer incurs charges.

```bash
export CLOUDSDK_CORE_PROJECT=stepwise-ac215-20261010
gcloud services enable container.googleapis.com compute.googleapis.com
gcloud container clusters create-auto stepwise-ms5 --region=us-central1 --network=default --subnetwork=default
gcloud container clusters get-credentials stepwise-ms5 --region=us-central1
bash deploy/k8s/identity.sh
kubectl apply -f deploy/k8s/bootstrap.yaml
sed "s|STEPWISE_IMAGE|$repo/ms5@$digest|" deploy/k8s/deployment.yaml | kubectl apply -f -
kubectl -n stepwise rollout status deployment/stepwise --timeout=15m
kubectl -n stepwise get service stepwise
bash deploy/k8s/build.sh deploy/k8s "$repo/ms5-edge:v1" Edge.Dockerfile
bash deploy/k8s/edge.sh
```

The internal service must have an IP in the default regional subnet before staging the proxy. The private Cloud Run revision uses direct VPC egress. Only the existing Vercel identity needs to invoke it. Keep the existing production IAM settings. Obtain the tagged URL and run the private checks before assigning traffic. Do not switch traffic on a failed check.

```bash
python3 -m scripts.ms5_live --candidate "$TAGGED_URL"
gcloud run services update-traffic stepwise-api --region=us-central1 --to-tags=ms5-check=100
python3 -m scripts.ms5_live
```

For later releases use `bash deploy/k8s/rollout.sh "$repo/ms5@$digest"`. GitHub Actions does this after tests pass on main. The private service address must stay stable. If the service is recreated, repeat the tagged edge deployment and test it again. To restore an earlier release, set the deployment's app image to the previously verified digest. To bypass GKE in an emergency, restore the recorded Cloud Run revision with `gcloud run services update-traffic stepwise-api --region=us-central1 --to-revisions=stepwise-api-range-8914089=100`.

## Vercel frontend

Use the existing Stepwise project under Bailey’s projects. Check that the existing Vercel OIDC configuration and private Cloud Run URL are present. From the repository root, run `vercel deploy --prod --skip-domain --scope baileys-projects-7e3a3dc4` after linking to the existing project. Verify the staged HTML, `/api/ready` and a scoring request. Promote the verified deployment with `vercel promote "$DEPLOYMENT_URL" --scope baileys-projects-7e3a3dc4` and repeat the public API check. Retain the preceding deployment for rollback.

## Manual scale exercise

```bash
bash deploy/k8s/scale.sh | tee runtime/ms5/scale.log
```

This runs `kubectl -n stepwise scale deployment/stepwise --replicas=1`, repeats with `--replicas=2` and then `--replicas=1`. It waits for ready replicas at each step. A terminating pod may remain visible while draining requests.

## Refresh the learning data

Download the train JSONL file from the [pinned Writing9 snapshot](../../data/ms3/matched/source-lock.json) into `runtime/ms5/train.jsonl`. With the Compose MoE volume initialized, run the following command on a trusted machine.

```bash
docker compose run --rm -T -v "$PWD/scripts:/app/scripts:ro" \
  -v "$PWD/data/ms3/matched:/app/data/ms3/matched:ro" -v "$PWD/runtime/ms5:/work" \
  api /opt/ms3-env/bin/python -m scripts.ms5_features /work/train.jsonl /work/features.jsonl
```

Review the anonymous rows before replacing the feature table. For a larger cohort, increase the split quotas in the feature builder. Keep the original evaluation families separate from training. Re-run the pipeline with `python3 -m scripts.ms5_train`. Only commit the feature table. Each PR and push retrains from those features, including newly added rows. The worker applies the learned coefficients after scoring and checks the artifact digest and base model identity. Training and the published MAE exclude live student submissions.
