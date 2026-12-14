#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" step: retrain -> gate -> containerize -> deploy.
# Credentials come from Jenkins Credentials bindings:
#   KAGGLE_USERNAME / KAGGLE_KEY (kaggle API), DOCKERHUB_USER / DOCKERHUB_TOKEN
# Also needs APP_URL (e.g. http://<vm-ip>:8000) and APP_PORT (e.g. 8000).
set -euo pipefail

ROLL_LC="fa23-bcs026"
DH_REPO="${DOCKERHUB_USER}/fa23-bcs-026-food101"
KUSER="${KAGGLE_USERNAME}"
BATCH_DS="${KUSER}/fa23-bcs026-batches"
CKPT_DS="${KUSER}/fa23-bcs026-checkpoint"
OUT="$WORKSPACE/out"; mkdir -p "$OUT"

# (1) Is there a new/changed batch in the latest commit?
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ || true)
if [ -z "$BATCH" ]; then
  echo "No data batch in latest commit; nothing to do."
  exit 0
fi
echo "Changed batch files: $BATCH"
BATCH_NAME=$(basename "$BATCH" .csv)            # batch_01
BATCH_NUM=${BATCH_NAME#batch_}

# Upload the batch (and split files) as a new version of the private batch dataset.
rm -rf "$OUT/batchds"; mkdir -p "$OUT/batchds"
cp "$WORKSPACE/data/${BATCH_NAME}.csv" "$OUT/batchds/"
cp "$WORKSPACE/train.txt" "$WORKSPACE/test.txt" "$OUT/batchds/"
cat > "$OUT/batchds/dataset-metadata.json" <<EOF
{"title": "fa23-bcs026-batches", "id": "${BATCH_DS}", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p "$OUT/batchds" -m "${BATCH_NAME}" -r zip
# wait until the new version is ready
for i in $(seq 1 60); do
  if kaggle datasets status "$BATCH_DS" | grep -qi "ready"; then break; fi
  sleep 10
done

# (2) Start retraining on Kaggle with T4 x2 (enable_gpu + GPU accelerator set in kernel-metadata.json).
kaggle kernels push -p "$WORKSPACE/kaggle/" --accelerator NvidiaTeslaT4
KERNEL="${KUSER}/fa23-bcs026-train"

# (3) Poll until finished, 40-minute timeout.
DEADLINE=$(( $(date +%s) + 2400 ))
while true; do
  STATUS=$(kaggle kernels status "$KERNEL" | tr -d '"' | grep -oE 'COMPLETE|ERROR|CANCEL|RUNNING|QUEUED' | head -1 || true)
  echo "kernel status: ${STATUS:-unknown}"
  case "$STATUS" in
    COMPLETE) break ;;
    ERROR|CANCEL*) echo "Kaggle run failed"; exit 1 ;;
  esac
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "Timeout after 40 min"; exit 1; fi
  sleep 30
done

# (4) Download model.pt and metrics.json.
rm -rf "$OUT/kernel"; kaggle kernels output "$KERNEL" -p "$OUT/kernel"
NEW_ACC=$(python3 -c "import json;print(json.load(open('$OUT/kernel/metrics.json'))['accuracy'])")

# Gate: compare with the running app.
OLD_ACC=$(curl -sf "${APP_URL}/accuracy" | python3 -c "import json,sys;print(json.load(sys.stdin)['accuracy'])" || echo 0)
echo "new accuracy=${NEW_ACC} running accuracy=${OLD_ACC}"

if python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$OLD_ACC') else 1)"; then
  # Better: publish checkpoint, build, push, redeploy.
  rm -rf "$OUT/ckptds"; mkdir -p "$OUT/ckptds"
  cp "$OUT/kernel/model.pt" "$OUT/kernel/metrics.json" "$OUT/ckptds/"
  cat > "$OUT/ckptds/dataset-metadata.json" <<EOF
{"title": "fa23-bcs026-checkpoint", "id": "${CKPT_DS}", "licenses": [{"name": "CC0-1.0"}]}
EOF
  kaggle datasets version -p "$OUT/ckptds" -m "build-${BUILD_NUMBER}" -r zip

  cp "$OUT/kernel/model.pt" "$OUT/kernel/metrics.json" "$WORKSPACE/app/"
  docker build -t "${DH_REPO}:latest" -t "${DH_REPO}:build-${BUILD_NUMBER}" "$WORKSPACE"
  echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER}" --password-stdin
  docker push "${DH_REPO}:latest"
  docker push "${DH_REPO}:build-${BUILD_NUMBER}"

  docker rm -f food101 2>/dev/null || true
  docker run -d --name food101 --restart always -p "${APP_PORT}:8000" "${DH_REPO}:latest"
  echo "model deployed"
else
  echo "model rejected"
fi
