#!/usr/bin/env bash
# eval-only resume for sft v3 (training finished, adapter at runs/sft-v3-1.7b/adapter)
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1

SUBSET=data/curated/jam_alt_third_subset.json

echo "=== 1. Evaluate SFT v3 on stratified 1/3 Jam-ALT subset (28/79 songs, 7/lang) ==="
mkdir -p out/sft_v3/rescore
python3 eval_alt.py --dataset jam-alt --mode chunks --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b/adapter \
    --out out/sft_v3/sft-v3-1.7b-jamalt-third-chunks.parquet

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b/adapter \
    --out out/sft_v3/sft-v3-1.7b-jamalt-third-song30s.parquet

python3 eval_alt.py --dataset jam-alt --mode silence --subset-file "$SUBSET" \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b/adapter \
    --out out/sft_v3/sft-v3-1.7b-jamalt-third-silence.parquet

echo "=== 2. bad_guy.mp3 with SFT v3 ==="
python3 transcribe_song.py bad_guy.mp3 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf --adapter runs/sft-v3-1.7b/adapter \
    --out out/sft_v3/bad_guy_sft_v3_1.7b.lyrics.txt

echo "=== 3. CPU rescore zero-shot / v1 / v2 on the same Jam-ALT subset ==="
for pair in \
    "zs:out/baseline/zs-1.7b-jamalt" \
    "v1:out/sft_v1/sft-v1-1.7b-jamalt" \
    "v2:out/sft_v2/sft-v2-1.7b-jamalt"; do
    tag="${pair%%:*}"
    base="${pair#*:}"
    for mode in chunks song30s silence; do
        src="${base}-${mode}.parquet"
        if [ ! -f "$src" ]; then
            continue
        fi
        if [ "$mode" = "song30s" ]; then
            eval_mode=song
        else
            eval_mode="$mode"
        fi
        python3 eval_alt.py --dataset jam-alt --mode "$eval_mode" --from-parquet "$src" \
            --subset-file "$SUBSET" --out "out/sft_v3/rescore/${tag}-jamalt-third-${mode}.parquet"
    done
done

echo "=== ALL SFT V3 EVALS, RESCORE & BAD_GUY COMPLETE ==="
ls -lh out/sft_v3 out/sft_v3/rescore
