#!/usr/bin/env bash
# full multi-source data curation pipeline on runpod
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1

echo "=== step 1: build eval blocklist ==="
python3 curate_data.py blocklist --out data/curated/eval_blocklist.json

echo "=== step 2: curate music4all (human-formatted 30s + verified instrumentals) ==="
python3 curate_data.py music4all \
    --out-dir data/curated/music4all \
    --blocklist-path data/curated/eval_blocklist.json \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --max-en 5000 --max-inst 1200 --max-wer 0.25 --batch-size 8 --workers 16 --use-roformer

echo "=== step 3: curate muljam (multilingual formatted, tight 1.7b filter) ==="
python3 curate_data.py muljam \
    --out-dir data/curated/muljam \
    --blocklist-path data/curated/eval_blocklist.json \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --max-songs-per-lang 500 --max-wer 0.15 --batch-size 8 --workers 16

echo "=== step 4: synthesize gtsinger + verified instrumental raw mixes ==="
python3 curate_data.py gtsinger \
    --out-dir data/curated/gtsinger \
    --inst-dir data/curated/music4all \
    --max-clips 2500

echo "=== step 5: merge song-disjoint train/valid splits ==="
python3 curate_data.py merge \
    --source-dir data/curated/music4all \
    --source-dir data/curated/muljam \
    --source-dir data/curated/gtsinger \
    --out-dir data/verso-sft-v1 \
    --inst-ratio 0.09 --valid-frac 0.05

echo "=== curation pipeline complete ==="
cat data/verso-sft-v1/dataset_stats.json
du -sh data/verso-sft-v1
