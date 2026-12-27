#!/usr/bin/env bash
# Verso SFT v4: extra weighted epoch from runs/sft-v3-1.7b/adapter (1.85% silence anchor!)
# on data/verso-sft-v4 (weighted v3 + 475 new chorus-preserving 4-lang MulJam v2 chunks)
# + exact same 28-song Jam-ALT subset eval + bad_guy + get_lucky + despecha!
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SUBSET=data/curated/jam_alt_third_subset.json

echo "=== 1. SFT v4 weighted epoch (init from runs/sft-v3-1.7b/adapter, 1.5 epochs? 1 epoch cosine) ==="
python3 trainer.py \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --data-dir data/verso-sft-v4/train_weighted \
    --valid-dir data/verso-sft-v4/valid \
    --output-dir runs/sft-v4-1.7b \
    --init-adapter runs/sft-v3-1.7b/adapter \
    --train-encoder \
    --lr 5e-5 --num-epochs 1 --batch-size 4 --grad-accum 4 \
    --lora-r 16 --lora-alpha 32 --repetition-penalty 1.05 \
    --eval-steps 60 --save-steps 60 --eval-chunks 120 --warmup-steps 20

echo "=== 2. Evaluate SFT v4 on EXACT same 28-song Jam-ALT subset ==="
mkdir -p out/sft_v4
python3 eval_alt.py --dataset jam-alt --mode chunks --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v4-1.7b/adapter \
    --out out/sft_v4/sft-v4-1.7b-jamalt-third-chunks.parquet

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v4-1.7b/adapter \
    --out out/sft_v4/sft-v4-1.7b-jamalt-third-song30s.parquet

python3 eval_alt.py --dataset jam-alt --mode silence --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v4-1.7b/adapter \
    --out out/sft_v4/sft-v4-1.7b-jamalt-third-silence.parquet

echo "=== 3. Real song smoke evals (bad_guy + get_lucky + despecha if present) ==="
for f in bad_guy.mp3 get_lucky.mp3 despecha.mp3; do
  if [ -f "$f" ]; then
    base="${f%.mp3}"
    python3 transcribe_song.py "$f" \
        --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v4-1.7b/adapter \
        --out "out/sft_v4/${base}_sft_v4_1.7b.lyrics.txt"
  fi
done

echo "=== ALL SFT V4 TRAINING + EVALS COMPLETE ==="
ls -lh out/sft_v4 runs/sft-v4-1.7b/adapter
