#!/usr/bin/env bash
# run zero-shot readability-aware baselines on jam-alt (v1.4.0) and pt/it jamendolyrics
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1
OUT_DIR="${1:-out/baseline}"
mkdir -p "$OUT_DIR"

echo "=== running qwen3-asr-0.6b-hf baselines ==="
python3 eval_alt.py --dataset jam-alt --mode chunks \
    --model-name Qwen/Qwen3-ASR-0.6B-hf \
    --out "$OUT_DIR/zs-0.6b-jamalt-chunks.parquet"

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 \
    --model-name Qwen/Qwen3-ASR-0.6B-hf \
    --out "$OUT_DIR/zs-0.6b-jamalt-song30s.parquet"

python3 eval_alt.py --dataset jam-alt --mode silence \
    --model-name Qwen/Qwen3-ASR-0.6B-hf \
    --out "$OUT_DIR/zs-0.6b-jamalt-silence.parquet"

echo "=== running qwen3-asr-1.7b-hf baselines ==="
python3 eval_alt.py --dataset jam-alt --mode chunks \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --out "$OUT_DIR/zs-1.7b-jamalt-chunks.parquet"

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --out "$OUT_DIR/zs-1.7b-jamalt-song30s.parquet"

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 0 --max-new-tokens 1536 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --out "$OUT_DIR/zs-1.7b-jamalt-song-native.parquet"

python3 eval_alt.py --dataset jam-alt --mode silence \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --out "$OUT_DIR/zs-1.7b-jamalt-silence.parquet"

python3 eval_alt.py --dataset pt-it --mode chunks \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --out "$OUT_DIR/zs-1.7b-ptit-chunks.parquet"

echo "=== baseline suite complete ==="
ls -lh "$OUT_DIR"
