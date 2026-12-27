#!/usr/bin/env bash
# sft v1 on runpod l40s: qwen3-asr-1.7b-hf full encoder+decoder lora + short lfm3-2b probe
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== 1. Qwen3-ASR-1.7B-hf Encoder+Projector+Decoder LoRA SFT ==="
python3 trainer.py \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --data-dir data/verso-sft-v1/train_weighted \
    --valid-dir data/verso-sft-v1/valid \
    --output-dir runs/sft-v1-1.7b \
    --train-encoder \
    --lr 1e-4 --num-epochs 2 --batch-size 4 --grad-accum 4 \
    --lora-r 16 --lora-alpha 32 --repetition-penalty 1.05 \
    --eval-steps 150 --save-steps 150 --eval-chunks 120 --warmup-steps 40

echo "=== 2. Evaluate Qwen3-ASR-1.7B SFT on Jam-ALT (chunks, song30s, silence) ==="
mkdir -p out/sft_v1
python3 eval_alt.py --dataset jam-alt --mode chunks \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --adapter runs/sft-v1-1.7b/adapter \
    --out out/sft_v1/sft-v1-1.7b-jamalt-chunks.parquet

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --adapter runs/sft-v1-1.7b/adapter \
    --out out/sft_v1/sft-v1-1.7b-jamalt-song30s.parquet

python3 eval_alt.py --dataset jam-alt --mode silence \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --adapter runs/sft-v1-1.7b/adapter \
    --out out/sft_v1/sft-v1-1.7b-jamalt-silence.parquet

if [ -f bad_guy.mp3 ]; then
    echo "=== 3. Transcribe bad_guy.mp3 with Qwen3-ASR-1.7B SFT ==="
    python3 transcribe_song.py bad_guy.mp3 \
        --model-name Qwen/Qwen3-ASR-1.7B-hf \
        --adapter runs/sft-v1-1.7b/adapter \
        --out out/sft_v1/bad_guy_sft_1.7b.lyrics.txt
fi

echo "=== 4. Short LiquidAI/LFM3-Audio-2B LoRA SFT probe (200 steps) ==="
PYTHONPATH=. python3 scripts/train_lfm3_lora.py \
    --model-name LiquidAI/LFM3-Audio-2B \
    --data-dir data/verso-sft-v1/train_weighted \
    --output-dir runs/lfm3-2b-short \
    --max-steps 200 --grad-accum 8 --lr 1e-4 --lora-r 16 --lora-alpha 32

echo "=== 5. Evaluate LFM3-Audio-2B SFT on 12-song Jam-ALT + bad_guy.mp3 ==="
PYTHONPATH=. python3 scripts/eval_lfm3_probe.py \
    --lfm-model LiquidAI/LFM3-Audio-2B \
    --adapter runs/lfm3-2b-short/adapter \
    --songs-per-lang 3 \
    --song-file bad_guy.mp3 --skip-qwen \
    --out-dir out/sft_v1/lfm3_short_probe

echo "=== ALL SFT V1 RUNS & EVALS COMPLETE ==="
ls -lh out/sft_v1 out/sft_v1/lfm3_short_probe
