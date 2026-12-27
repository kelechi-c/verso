"""minimal baseline probe for LiquidAI/LFM3-Audio-2B vs Qwen3-ASR (0.6B & 1.7B).

runs:
  1. stratified jam-alt v1.4.0 subset (3 songs/lang = 12 songs, chunks + silence) on
     LFM3-Audio-2B, scored with alt-eval alongside apples-to-apples slices of the saved
     Qwen3-ASR 0.6B and 1.7B parquets.
  2. optional full-song side-by-side transcription of a personal eval track (e.g. bad_guy.mp3)
     across all three models (Qwen3-ASR-0.6B-hf, Qwen3-ASR-1.7B-hf, LiquidAI/LFM3-Audio-2B).
"""

from __future__ import annotations

import json
import pathlib as pl
import tempfile
from typing import Any

import click
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from eval_alt import (
    ISO_TO_LANG,
    build_items,
    compression_ratio,
    decode_ffmpeg,
    load_song_audio,
    render_markdown,
    score_frame,
    worst_examples,
)


def load_lfm3(model_id: str, device: str, adapter: pl.Path | None = None) -> tuple[Any, Any]:
    """loads LiquidAI/LFM3-Audio-2B in bf16 with optional peft adapter."""
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype=dtype, device_map=device, trust_remote_code=True
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model = model.eval()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, processor


@torch.no_grad()
def transcribe_lfm3_clip(
    model: Any,
    processor: Any,
    wav_16k: np.ndarray,
    tmp_wav: pl.Path,
    language: str | None,
    device: str,
    max_new_tokens: int = 384,
) -> str:
    """runs one 16k mono clip through LFM3-Audio-2B in text-only ASR mode."""
    sf.write(tmp_wav, wav_16k, 16000)
    sys_prompt = f"Perform ASR in {language}." if language else "Perform ASR."
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": str(tmp_wav)}]},
    ]
    inputs = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        suppress_mixed=True,
        suppress_audio_out=True,
        return_dict_in_generate=True,
    )
    return str(
        processor.decode(out.sequences[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    ).strip()


def transcribe_lfm3_song(
    model: Any,
    processor: Any,
    wav_16k: np.ndarray,
    tmp_wav: pl.Path,
    window_sec: float,
    language: str | None,
    device: str,
) -> str:
    """transcribes a full song in fixed windows using LFM3-Audio-2B."""
    step = int(window_sec * 16000)
    parts: list[str] = []
    for start in range(0, len(wav_16k), step):
        seg = wav_16k[start : start + step]
        if len(seg) < 8000:
            continue
        txt = transcribe_lfm3_clip(model, processor, seg, tmp_wav, language, device)
        if txt:
            parts.append(txt)
    return "\n".join(parts).strip()


@click.command()
@click.option("--lfm-model", default="LiquidAI/LFM3-Audio-2B", show_default=True)
@click.option("--adapter", default=None, type=click.Path(path_type=pl.Path), help="optional peft adapter dir for LFM3")
@click.option("--songs-per-lang", default=3, show_default=True, type=int)
@click.option("--force-language/--detect-language", default=False, show_default=True)
@click.option("--out-dir", default="out/baseline/lfm3_probe", show_default=True, type=pl.Path)
@click.option("--song-file", default=None, type=click.Path(exists=True, path_type=pl.Path), help="optional personal eval track (e.g. bad_guy.mp3)")
@click.option("--skip-qwen/--include-qwen", default=False, show_default=True, help="skip Qwen models on song-file")
@click.option("--device", default="cuda", show_default=True)
def main(
    lfm_model: str,
    adapter: pl.Path | None,
    songs_per_lang: int,
    force_language: bool,
    out_dir: pl.Path,
    song_file: pl.Path | None,
    skip_qwen: bool,
    device: str,
) -> None:
    """runs a minimal Jam-ALT probe on LFM3-Audio-2B + optional 3-model song comparison."""
    from datasets import Audio, load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("jamendolyrics/jam-alt", "all", split="test", revision="v1.4.0").cast_column(
        "audio", Audio(decode=False)
    )

    # Stratified sample: first N songs per language (deterministic)
    picked_indices: list[int] = []
    counts: dict[str, int] = {}
    for idx, row in enumerate(ds):
        lang = str(row["language"])
        if counts.get(lang, 0) < songs_per_lang:
            picked_indices.append(idx)
            counts[lang] = counts.get(lang, 0) + 1
    sub = ds.select(picked_indices)
    picked_songs = {str(r["name"]) for r in sub}
    click.echo(f"selected {len(sub)} jam-alt songs: {counts}")

    model, processor = load_lfm3(lfm_model, device, adapter)
    tmp_wav = pl.Path(tempfile.mkdtemp(prefix="lfm3_")) / "clip.wav"

    chunk_rows: list[dict[str, Any]] = []
    sil_rows: list[dict[str, Any]] = []
    for s_idx, row in enumerate(sub):
        wav = load_song_audio(row["audio"], 16000)
        total_sec = len(wav) / 16000.0
        lang_hint = ISO_TO_LANG.get(str(row["language"])) if force_language else None

        for it in build_items(str(row["name"]), str(row["language"]), str(row["text"]), list(row["lines"]), total_sec, "chunks", 30.0):
            seg = wav[int(it.start_sec * 16000) : int(it.end_sec * 16000)]
            hyp = transcribe_lfm3_clip(model, processor, seg, tmp_wav, lang_hint, device)
            chunk_rows.append(
                {
                    "item_id": it.item_id, "song_name": it.song_name, "language": it.language,
                    "detected": "", "ref": it.ref, "hyp": hyp,
                    "compression_ratio": round(compression_ratio(hyp), 3) if hyp else 0.0,
                }
            )
        for it in build_items(str(row["name"]), str(row["language"]), str(row["text"]), list(row["lines"]), total_sec, "silence", 30.0):
            seg = wav[int(it.start_sec * 16000) : int(it.end_sec * 16000)]
            hyp = transcribe_lfm3_clip(model, processor, seg, tmp_wav, lang_hint, device, max_new_tokens=96)
            sil_rows.append(
                {
                    "item_id": it.item_id, "song_name": it.song_name, "language": it.language,
                    "detected": "", "ref": "", "hyp": hyp,
                }
            )
        click.echo(f"lfm3 song {s_idx + 1}/{len(sub)}: {row['name']} (chunks={len(chunk_rows)}, sil={len(sil_rows)})")

    for mode, rows_list, fname in [("chunks", chunk_rows, "lfm3-jamalt-chunks"), ("silence", sil_rows, "lfm3-jamalt-silence")]:
        df = pd.DataFrame(rows_list)
        pq = out_dir / f"{fname}.parquet"
        df.to_parquet(pq, index=False)
        metrics = score_frame(df, mode, 2.4)
        summary = {
            **metrics, "dataset": "jam-alt-subset", "mode": mode, "model": lfm_model,
            "adapter": None, "window_sec": 30.0, "repetition_penalty": 1.0,
            "loop_ratio": 2.4, "force_language": force_language,
        }
        pq.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        pq.with_suffix(".md").write_text(render_markdown(summary, worst_examples(df, mode)))
        click.echo(render_markdown(summary, worst_examples(df, mode)))

    # Optional 3-way personal eval track (bad_guy.mp3)
    if song_file is not None:
        from eval import load as load_qwen
        from eval_alt import transcribe_audio

        wav = decode_ffmpeg(song_file, 16000)
        click.echo(f"transcribing {song_file.name} ({len(wav)/16000:.1f}s) with LFM3-Audio-2B...")
        lfm_txt = transcribe_lfm3_song(model, processor, wav, tmp_wav, 30.0, "English", device)
        del model
        torch.cuda.empty_cache()

        results = {"LiquidAI/LFM3-Audio-2B": lfm_txt}
        if not skip_qwen:
            for qmodel in ["Qwen/Qwen3-ASR-0.6B-hf", "Qwen/Qwen3-ASR-1.7B-hf"]:
                click.echo(f"transcribing {song_file.name} with {qmodel}...")
                qm, qp = load_qwen(qmodel, None, device, torch.bfloat16)
                _, qtxt = transcribe_audio(qm, qp, wav, None, 30.0, 512, 1.05, 2.4)
                results[qmodel] = qtxt
                del qm
                torch.cuda.empty_cache()

        md_parts = [f"# 3-model comparison: `{song_file.name}`\n"]
        for name, txt in results.items():
            md_parts.append(f"## {name}\n\n```text\n{txt}\n```\n")
        (out_dir / "bad_guy_compare.md").write_text("\n".join(md_parts))
        (out_dir / "bad_guy_compare.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        click.echo(f"saved {out_dir / 'bad_guy_compare.md'}")

    # Save exact song list so apples-to-apples slicing of Qwen parquets is trivial
    (out_dir / "subset_songs.json").write_text(json.dumps(sorted(picked_songs), indent=2))


if __name__ == "__main__":
    main()
