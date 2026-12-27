#!/usr/bin/env bash
# transcribe user eval samples with the public weighted v3 adapter pulled from huggingface hub
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p out/samples_v3

python3 - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="tensorkelechi/verso-lyrics-qwen3-asr", local_dir="hf_adapter")
print("pulled adapter to", p)
PY

for f in samples/*.mp3; do
    base="$(basename "$f" .mp3)"
    echo "=== transcribing $base ==="
    python3 transcribe_song.py "$f" \
        --model-name Qwen/Qwen3-ASR-1.7B-hf \
        --adapter hf_adapter \
        --out "out/samples_v3/${base}_v3weighted.lyrics.txt"
done

echo "=== ALL SAMPLES TRANSCRIBED ==="
ls -lh out/samples_v3
