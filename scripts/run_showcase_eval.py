"""Transcribe showcase songs with both base Qwen3-ASR-1.7B and Verso v3-weighted.

Runs locally inside a GPU pod and writes out/showcase_transcripts.json with exact
per-window timestamps so the SF Pro video showcase syncs directly to the audio.
"""

from __future__ import annotations

import json
import pathlib as pl
import subprocess
import tempfile
import zlib

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

MODEL_NAME = "Qwen/Qwen3-ASR-1.7B-hf"
ADAPTER_REPO = "tensorkelechi/verso-lyrics-qwen3-asr-1.7b"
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


def _compression_ratio(text: str) -> float:
    raw = text.encode()
    return len(raw) / max(1, len(zlib.compress(raw)))


def _decode_audio_16k(path: pl.Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f_out:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "wav", f_out.name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wav, _ = sf.read(f_out.name, dtype="float32")
    return wav.mean(axis=1).astype(np.float32) if wav.ndim > 1 else wav.astype(np.float32)


def _transcribe_window(
    model,
    processor,
    wav: np.ndarray,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.05,
    loop_ratio: float = 2.4,
) -> dict[str, str]:
    def _run(extra: dict) -> dict:
        inputs = processor.apply_transcription_request(audio=[wav], sampling_rate=16000, language=None)
        inputs = inputs.to(model.device, model.dtype)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                **extra,
            )
        return processor.decode(out[:, inputs["input_ids"].shape[1] :], return_format="parsed")[0]

    hyp = _run({})
    if _compression_ratio(hyp.get("transcription", "")) > loop_ratio:
        hyp = _run({"no_repeat_ngram_size": 6})
    return {
        "language": hyp.get("language") or "",
        "text": (hyp.get("transcription") or "").strip(),
    }


def main(window_sec: float = 30.0) -> None:
    decoded = []
    for fname, title, artist, lang in SONGS:
        p = SAMPLES_DIR / fname
        if not p.exists():
            print(f"missing {p}, skipping")
            continue
        wav = _decode_audio_16k(p)
        total_sec = len(wav) / 16000.0
        windows = []
        start = 0.0
        while start < total_sec:
            end = min(start + window_sec, total_sec)
            seg = wav[int(start * 16000) : int(end * 16000)]
            if len(seg) < 1600:
                break
            windows.append({"start": round(start, 2), "end": round(end, 2), "wav": seg})
            start += window_sec
        decoded.append(
            {"file": fname, "title": title, "artist": artist, "lang": lang, "duration_sec": round(total_sec, 2), "windows": windows}
        )
        print(f"decoded {fname}: {total_sec:.1f}s -> {len(windows)} windows")

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    print(f"loading {MODEL_NAME}...")
    model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16).to("cuda").eval()

    results = []
    for d in decoded:
        win_out = []
        for w in d["windows"]:
            res = _transcribe_window(model, processor, w["wav"])
            print(f"  [base]  {d['file']} {w['start']:5.1f}s: {res['text'][:65]!r}")
            win_out.append({"start": w["start"], "end": w["end"], "base_lang": res["language"], "base_text": res["text"]})
        results.append({k: d[k] for k in ("file", "title", "artist", "lang", "duration_sec")} | {"windows": win_out})

    print(f"loading adapter {ADAPTER_REPO}...")
    adapter_dir = snapshot_download(ADAPTER_REPO)
    PeftModel.from_pretrained(model.model, adapter_dir)
    model.eval()

    for d, r in zip(decoded, results):
        for w, rw in zip(d["windows"], r["windows"]):
            res = _transcribe_window(model, processor, w["wav"])
            print(f"  [verso] {d['file']} {w['start']:5.1f}s: {res['text'][:65]!r}")
            rw["verso_lang"] = res["language"]
            rw["verso_text"] = res["text"]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
