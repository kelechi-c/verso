#!/usr/bin/env bash
# sft v3 extra epoch on weighted v3 data (initialized from runs/sft-v3-1.7b/adapter)
# + 1/3 Jam-ALT subset eval + bad_guy
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SUBSET=data/curated/jam_alt_third_subset.json

echo "=== 1. SFT v3 weighted extra epoch (init from runs/sft-v3-1.7b/adapter) ==="
python3 trainer.py \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --data-dir data/verso-sft-v3/train_weighted \
    --valid-dir data/verso-sft-v3/valid \
    --output-dir runs/sft-v3-1.7b-weighted \
    --init-adapter runs/sft-v3-1.7b/adapter \
    --train-encoder \
    --lr 5e-5 --num-epochs 1 --batch-size 4 --grad-accum 4 \
    --lora-r 16 --lora-alpha 32 --repetition-penalty 1.05 \
    --eval-steps 75 --save-steps 75 --eval-chunks 120 --warmup-steps 20

echo "=== 2. Evaluate weighted v3 on stratified 1/3 Jam-ALT subset (28/79 songs) ==="
mkdir -p out/sft_v3_weighted
python3 eval_alt.py --dataset jam-alt --mode chunks --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b-weighted/adapter \
    --out out/sft_v3_weighted/sft-v3w-1.7b-jamalt-third-chunks.parquet

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b-weighted/adapter \
    --out out/sft_v3_weighted/sft-v3w-1.7b-jamalt-third-song30s.parquet

python3 eval_alt.py --dataset jam-alt --mode silence --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b-weighted/adapter \
    --out out/sft_v3_weighted/sft-v3w-1.7b-jamalt-third-silence.parquet

echo "=== 3. bad_guy.mp3 with weighted SFT v3 ==="
python3 transcribe_song.py bad_guy.mp3 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b-weighted/adapter \
    --out out/sft_v3_weighted/bad_guy_sft_v3w_1.7b.lyrics.txt

echo "=== ALL WEIGHTED SFT V3 TRAINING + EVALS COMPLETE ==="
ls -lh out/sft_v3_weighted runs/sft-v3-1.7b-weighted/adapter
