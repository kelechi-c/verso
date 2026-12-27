#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

STATE="out/runpod_showcase_state.json"
cleanup() {
    echo "=== tearing down pod ==="
    python3 scripts/pod_ctl.py down --state "$STATE" || true
}
trap cleanup EXIT

echo "=== provisioning pod (max \$0.60, 40GB disk) ==="
python3 scripts/pod_ctl.py up --state "$STATE" --max-usd 0.60 --disk-gb 40

echo "=== waiting for ssh ==="
read -r HOST PORT < <(python3 scripts/pod_ctl.py ssh --state "$STATE")
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15"
echo "connected target: root@$HOST:$PORT"

echo "=== uploading samples and eval script ==="
ssh $SSH_OPTS -p "$PORT" "root@$HOST" "mkdir -p /workspace/verso/samples /workspace/verso/scripts /workspace/verso/out"
scp $SSH_OPTS -P "$PORT" scripts/run_showcase_eval.py "root@$HOST:/workspace/verso/scripts/"
scp $SSH_OPTS -P "$PORT" samples/*.mp3 "root@$HOST:/workspace/verso/samples/"

echo "=== installing deps and running showcase eval ==="
ssh $SSH_OPTS -p "$PORT" "root@$HOST" bash -s <<'REMOTE'
set -euo pipefail
cd /workspace/verso
command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null)
python3 -m pip install -q --upgrade "transformers>=5.13.0" peft accelerate soundfile librosa huggingface_hub numpy
python3 scripts/run_showcase_eval.py
REMOTE

echo "=== pulling showcase_transcripts.json ==="
scp $SSH_OPTS -P "$PORT" "root@$HOST:/workspace/verso/out/showcase_transcripts.json" out/showcase_transcripts.json
ls -lh out/showcase_transcripts.json
