#!/usr/bin/env bash
# full pipeline on victoria: chunk → precache → train. audio: download_muljam.py; labels: refs/LyricWhiz
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${1:-"Qwen/Qwen3-ASR-0.6B-hf"}
META=refs/LyricWhiz/MulJam_v2.0/preconstructed-split

for split in train valid; do
    uv run python build_muljam_chunks.py --meta "$META/$split.meta" --mix-dir data/muljam/mix \
        --lyrics-dir refs/LyricWhiz/MulJam --output-dir "data/muljam-fmt/$split"
    uv run python precache.py --model-name "$MODEL" --data-dir "data/muljam-fmt/$split" --batch-size 8
done
bash train.sh "$MODEL"
