#!/usr/bin/env bash
# Never send runtime auth, training essays, local caches or the working tree to Cloud Build.
set -euo pipefail
out=runtime/ms5/image
if [[ -e "$out" ]]; then mv "$out" "$out-$(date +%s)"; fi
mkdir -p "$out/data" "$out/services/api" "$out/processed"
cp deploy/k8s/Dockerfile "$out"
cp -R public "$out/"
git ls-files -z shared ms3 services/api | tar -cf - --null -T - | tar -xf - -C "$out"
cp data/sources.lock.json "$out/data/"
cp runtime/ms5/calibration.json "$out/"
cp "${INDEX_DIR:-runtime/data/processed}/index.manifest.json" "$out/processed/"
if [[ -n "${POINTS_FILE:-}" ]]; then
  cp "$POINTS_FILE" "$out/processed/points.json"
else
  docker compose exec -T api python - <scripts/ms5_bundle.py >"$out/processed/points.json"
fi
shasum -a 256 "$out/calibration.json" | cut -d' ' -f1 > "$out/checksum"
