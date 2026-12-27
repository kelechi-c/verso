#!/usr/bin/env bash
# pilot lora finetune on the filtered, formatted muljam chunks (precache both dirs first)
set -euo pipefail
cd "$(dirname "$0")"

uv run python trainer.py \
    --model-name "${1:-Qwen/Qwen3-ASR-0.6B-hf}" \
    --data-dir data/muljam-fmt/train \
    --valid-dir data/muljam-fmt/valid \
    --keep-ids data/muljam-fmt/train/keep_ids.txt \
    --output-dir runs/pilot-0.6b \
    --lr 1e-4 --num-epochs 2 --batch-size 2 --grad-accum 8 \
    --lora-r 16 --lora-alpha 32 --repetition-penalty 1.05 \
    --eval-steps 400 --save-steps 400 --eval-chunks 200 --wandb
