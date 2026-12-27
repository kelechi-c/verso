#!/usr/bin/env bash
# sft v2 on runpod l40s: expanded muljam (5x en) + acestep stanzas + music4all + extra instrumentals -> qwen3-asr-1.7b r=32 sft + full jam-alt eval
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== 0. Reuse verified music4all + instrumentals + stratified 600 gtsinger from verso-sft-v1 ==="
python3 - <<'PY'
import pathlib as pl, shutil, pandas as pd

v1 = pl.Path("data/verso-sft-v1")
out = pl.Path("data/curated/v1_reuse")
(out / "audio").mkdir(parents=True, exist_ok=True)

frames = []
for sp in ("train", "valid"):
    df = pd.read_parquet(v1 / sp / "chunks.parquet")
    df["src_abs"] = df["audio_path"].map(lambda p: str((v1 / sp / p).resolve()))
    frames.append(df)
all_v1 = pd.concat(frames, ignore_index=True)

m4a = all_v1[all_v1["source"].isin(["music4all", "music4all_inst"])].copy()
gt = all_v1[all_v1["source"] == "gtsinger_mix"].copy()
gt_keep = gt.groupby("language", group_keys=False).apply(
    lambda g: g.sample(n=min(len(g), max(80, int(round(600 * len(g) / len(gt))))), random_state=42)
)
kept = pd.concat([m4a, gt_keep], ignore_index=True).drop_duplicates(subset=["chunk_id"])
rel = []
for _, r in kept.iterrows():
    src = pl.Path(r["src_abs"])
    dst = out / "audio" / f"{r['chunk_id']}{src.suffix}"
    if not dst.exists():
        shutil.copy2(src, dst)
    rel.append(f"audio/{dst.name}")
kept["audio_path"] = rel
kept = kept.drop(columns=["src_abs"])
kept.to_parquet(out / "manifest.parquet", index=False)
print("v1_reuse counts:", kept["source"].value_counts().to_dict())
PY

echo "=== 1. Ensure eval blocklist exists ==="
if [ ! -f data/curated/eval_blocklist.json ]; then
    python3 curate_data.py blocklist --out data/curated/eval_blocklist.json
fi

echo "=== 2. Curate extra verified music4all instrumentals (roformer-gated) ==="
python3 curate_data.py music4all \
    --out-dir data/curated/music4all_inst_v2 \
    --blocklist-path data/curated/eval_blocklist.json \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --max-en 0 --max-non-en 0 --max-inst 2500 --batch-size 16 --workers 24 --use-roformer

echo "=== 3. Curate expanded muljam (2500 EN songs + all fr/es/de/it/ru, tight 0.15 WER gate) ==="
python3 curate_data.py muljam \
    --out-dir data/curated/muljam_v2 \
    --blocklist-path data/curated/eval_blocklist.json \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --max-songs-per-lang 2500 --max-wer 0.15 --batch-size 16 --workers 24

echo "=== 4. Stream & curate Yi3852/ACEStep-Songs (2500 stanza-rich punctuated EN clips) ==="
python3 curate_data.py acestep \
    --out-dir data/curated/acestep_v2 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --max-clips 2500 --max-songs 1200 --min-score 8 --max-wer 0.18 --min-coverage 0.78 --batch-size 16

echo "=== 5. Merge into song-disjoint data/verso-sft-v2 + apply hygiene polish ==="
python3 curate_data.py merge \
    --source-dir data/curated/v1_reuse \
    --source-dir data/curated/music4all_inst_v2 \
    --source-dir data/curated/muljam_v2 \
    --source-dir data/curated/acestep_v2 \
    --out-dir data/verso-sft-v2 \
    --inst-ratio 0.09 --valid-frac 0.05

python3 scripts/polish_dataset.py --data-dir data/verso-sft-v2 --apply
cat data/verso-sft-v2/dataset_stats.json
du -sh data/verso-sft-v2

echo "=== 6. Train Qwen3-ASR-1.7B-hf SFT v2 (fresh base, encoder+projector+decoder LoRA r=32) ==="
python3 trainer.py \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --data-dir data/verso-sft-v2/train \
    --valid-dir data/verso-sft-v2/valid \
    --output-dir runs/sft-v2-1.7b \
    --train-encoder \
    --lr 1e-4 --num-epochs 2 --batch-size 4 --grad-accum 4 \
    --lora-r 32 --lora-alpha 64 --repetition-penalty 1.05 \
    --eval-steps 250 --save-steps 250 --eval-chunks 120 --warmup-steps 60

echo "=== 7. Evaluate Qwen3-ASR-1.7B SFT v2 on Jam-ALT v1.4.0 (chunks, song30s, silence) ==="
mkdir -p out/sft_v2
python3 eval_alt.py --dataset jam-alt --mode chunks \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --adapter runs/sft-v2-1.7b/adapter \
    --out out/sft_v2/sft-v2-1.7b-jamalt-chunks.parquet

python3 eval_alt.py --dataset jam-alt --mode song --window-sec 30 \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --adapter runs/sft-v2-1.7b/adapter \
    --out out/sft_v2/sft-v2-1.7b-jamalt-song30s.parquet

python3 eval_alt.py --dataset jam-alt --mode silence \
    --model-name Qwen/Qwen3-ASR-1.7B-hf \
    --adapter runs/sft-v2-1.7b/adapter \
    --out out/sft_v2/sft-v2-1.7b-jamalt-silence.parquet

if [ -f bad_guy.mp3 ]; then
    echo "=== 8. Transcribe bad_guy.mp3 with Qwen3-ASR-1.7B SFT v2 ==="
    python3 transcribe_song.py bad_guy.mp3 \
        --model-name Qwen/Qwen3-ASR-1.7B-hf \
        --adapter runs/sft-v2-1.7b/adapter \
        --out out/sft_v2/bad_guy_sft_v2_1.7b.lyrics.txt
fi

echo "=== ALL SFT V2 DATA CURATION, TRAINING & EVALS COMPLETE ==="
ls -lh out/sft_v2 runs/sft-v2-1.7b/adapter
