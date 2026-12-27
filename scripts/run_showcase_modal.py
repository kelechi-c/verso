"""Run base Qwen3-ASR-1.7B vs Verso v3-weighted on showcase songs via Modal L4.

Produces out/showcase_transcripts.json with exact per-window timestamps so the
minimal SF Pro video showcase can sync both transcripts directly to the audio.

Usage:
    modal run scripts/run_showcase_modal.py
"""

from __future__ import annotations

import json
import pathlib as pl
import zlib

import modal

APP_NAME = "verso-showcase-eval"
MODEL_NAME = "Qwen/Qwen3-ASR-1.7B-hf"
ADAPTER_REPO = "tensorkelechi/verso-lyrics-qwen3-asr"
SAMPLES_DIR = pl.Path("samples")
OUT_PATH = pl.Path("out/showcase_transcripts.json")

SONGS = [
    ("bad_guy.mp3", "bad guy", "Billie Eilish", "EN"),
    ("ma_meilleure_ennemie.mp3", "Ma Meilleure Ennemie", "Stromae & Pomme", "FR"),
    ("99_luftballons.mp3", "99 Luftballons", "Nena", "DE"),
    ("despecha.mp3", "DESPECHÁ", "ROSALÍA", "ES"),
    ("get_lucky.mp3", "Get Lucky", "Daft Punk ft. Pharrell", "EN"),
    ("time_hans_zimmer.mp3", "Time", "Hans Zimmer", "INST"),
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        "torch>=2.6.0",
        "torchaudio>=2.6.0",
        "transformers>=5.13.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "soundfile>=0.12.0",
        "librosa>=0.10.0",
        "huggingface_hub>=0.28.0",
        "numpy>=1.26.0",
    )
)

app = modal.App(APP_NAME, image=image)


def _compression_ratio(text: str) -> float:
    raw = text.encode()
    return len(raw) / max(1, len(zlib.compress(raw)))


def _decode_audio_16k(audio_bytes: bytes, suffix: str = ".mp3"):
    import subprocess
    import tempfile
    import numpy as np
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as f_in:
        f_in.write(audio_bytes)
        f_in.flush()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f_out:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    f_in.name,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    f_out.name,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wav, sr = sf.read(f_out.name, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32)


def _transcribe_window(
    model,
    processor,
    wav,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.05,
    loop_ratio: float = 2.4,
) -> dict:
    import torch

    def _run(extra_kwargs: dict) -> dict:
        inputs = processor.apply_transcription_request(
            audio=[wav], sampling_rate=16000, language=None
        )
        inputs = inputs.to(model.device, model.dtype)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                **extra_kwargs,
            )
        return processor.decode(
            out[:, inputs["input_ids"].shape[1] :], return_format="parsed"
        )[0]

    hyp = _run({})
    if _compression_ratio(hyp.get("transcription", "")) > loop_ratio:
        hyp = _run({"no_repeat_ngram_size": 6})
    return {
        "language": hyp.get("language") or "",
        "text": (hyp.get("transcription") or "").strip(),
    }


@app.function(gpu="L4", timeout=600)
def transcribe_all(audio_payload: list[dict], window_sec: float = 30.0) -> list[dict]:
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    # Pre-decode all audio once
    decoded = []
    for item in audio_payload:
        wav = _decode_audio_16k(item["bytes"], pl.Path(item["file"]).suffix)
        total_sec = len(wav) / 16000.0
        windows = []
        start = 0.0
        while start < total_sec:
            end = min(start + window_sec, total_sec)
            seg = wav[int(start * 16000) : int(end * 16000)]
            if len(seg) < 1600:  # skip <0.1s tail
                break
            windows.append({"start": round(start, 2), "end": round(end, 2), "wav": seg})
            start += window_sec
        decoded.append({**item, "duration_sec": round(total_sec, 2), "windows": windows})
        print(f"decoded {item['file']}: {total_sec:.1f}s -> {len(windows)} windows")

    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # 1. Base model pass
    print(f"loading base model {MODEL_NAME}...")
    model = (
        Qwen3ASRForConditionalGeneration.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    results = []
    for d in decoded:
        win_out = []
        for w in d["windows"]:
            res = _transcribe_window(model, processor, w["wav"])
            print(f"  [base] {d['file']} {w['start']:5.1f}s: {res['text'][:60]!r}")
            win_out.append(
                {
                    "start": w["start"],
                    "end": w["end"],
                    "base_lang": res["language"],
                    "base_text": res["text"],
                }
            )
        results.append(
            {
                "file": d["file"],
                "title": d["title"],
                "artist": d["artist"],
                "lang": d["lang"],
                "duration_sec": d["duration_sec"],
                "windows": win_out,
            }
        )

    # 2. Attach Verso LoRA adapter to model.model (unmerged, exact training parity)
    print(f"loading adapter {ADAPTER_REPO}...")
    adapter_dir = snapshot_download(ADAPTER_REPO)
    PeftModel.from_pretrained(model.model, adapter_dir)
    model.eval()

    for d, r in zip(decoded, results):
        for w, rw in zip(d["windows"], r["windows"]):
            res = _transcribe_window(model, processor, w["wav"])
            print(f"  [verso] {d['file']} {w['start']:5.1f}s: {res['text'][:60]!r}")
            rw["verso_lang"] = res["language"]
            rw["verso_text"] = res["text"]

    return results


@app.local_entrypoint()
def main(window_sec: float = 30.0) -> None:
    payload = []
    for fname, title, artist, lang in SONGS:
        p = SAMPLES_DIR / fname
        if not p.exists():
            print(f"warning: missing {p}, skipping")
            continue
        payload.append(
            {
                "file": fname,
                "title": title,
                "artist": artist,
                "lang": lang,
                "bytes": p.read_bytes(),
            }
        )
    print(f"sending {len(payload)} songs to modal l4...")
    results = transcribe_all.remote(payload, window_sec=window_sec)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {OUT_PATH} ({len(results)} songs)")
