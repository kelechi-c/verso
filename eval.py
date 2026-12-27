"""transcribe a chunk dir with qwen3-asr and score WER/CER against its lyrics.

uses the official request path (apply_transcription_request + parsed decode), so the
`language X<asr_text>` prefix never leaks into the hypothesis. every hypothesis is saved
to a parquet (chunk_id, language, detected, ref, hyp) that is flushed as it goes and
skipped on rerun, so the same pass serves three jobs: zero-shot baseline, adapter eval
(--adapter), and label filtering (per-chunk agreement between model and pseudo-label).
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch
from jiwer import cer, wer
from peft import PeftModel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

from model import LANGUAGES
from precache import load_chunk_audio, read_chunks

PUNCT = re.compile(r"[^\w\s']", re.UNICODE)

def normalize(text: str) -> str:
    """lowercase, strip punctuation (apostrophes kept), collapse whitespace."""
    return " ".join(PUNCT.sub(" ", text.lower()).split())


def load(model_name: str, adapter: Path | None, device: str, dtype: torch.dtype):
    """model (adapter active if given) + processor.

    trainer.py wraps the inner `model.model` with peft, so the adapter's keys are relative
    to it; it must be loaded onto `model.model`, not the outer model (there the keys do not
    match and peft silently leaves the adapter at its zero init). the adapter is left
    unmerged, exactly as during training: merging adds the small lora delta into bf16
    weights, where most of it is lost to rounding.
    """
    model = Qwen3ASRForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    if adapter is not None:
        PeftModel.from_pretrained(model.model, adapter)  # injects lora into model.model in place
    return model.to(device).eval(), AutoProcessor.from_pretrained(model_name)


def compression_ratio(text: str) -> float:
    """raw bytes / zlib bytes; normal lyrics sit near 1.3, a repetition loop is far above 2."""
    raw = text.encode()
    return len(raw) / max(1, len(zlib.compress(raw)))


@torch.no_grad()
def generate(model, processor, wavs: list[np.ndarray], languages: list[str | None] | None, **kwargs) -> list[dict]:
    """one greedy generate call; returns [{"language", "transcription"}, ...]."""
    inputs = processor.apply_transcription_request(audio=wavs, sampling_rate=16000, language=languages)
    inputs = inputs.to(model.device, model.dtype)
    output = model.generate(**inputs, do_sample=False, **kwargs)
    return processor.decode(output[:, inputs["input_ids"].shape[1] :], return_format="parsed")


def transcribe(
    model,
    processor,
    wavs: list[np.ndarray],
    languages: list[str | None] | None = None,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.0,
    loop_ratio: float | None = 2.4,
) -> list[dict]:
    """greedy transcription of a batch with a loop guard.

    repetition_penalty > 1 lowers the score of tokens already generated. loop guard
    (whisper-style): a hypothesis whose compression ratio exceeds loop_ratio is a
    repetition loop, so that clip alone is decoded again with 6-gram repeats forbidden.
    genuine choruses stay well under the threshold and are never re-decoded.
    """
    kwargs = {"max_new_tokens": max_new_tokens, "repetition_penalty": repetition_penalty}
    hyps = generate(model, processor, wavs, languages, **kwargs)
    for i, hyp in enumerate(hyps):
        if loop_ratio and compression_ratio(hyp["transcription"]) > loop_ratio:
            language = [languages[i]] if languages else None
            hyps[i] = generate(model, processor, [wavs[i]], language, no_repeat_ngram_size=6, **kwargs)[0]
    return hyps


def score(frame: pd.DataFrame) -> dict:
    """normalized WER/CER overall and per language over non-empty references."""
    frame = frame.assign(ref=frame["ref"].map(normalize), hyp=frame["hyp"].map(normalize))
    frame = frame[frame["ref"] != ""]
    rates = lambda g: {  # noqa: E731
        "n": len(g),
        "wer": round(wer(g["ref"].tolist(), g["hyp"].tolist()) * 100, 2),
        "cer": round(cer(g["ref"].tolist(), g["hyp"].tolist()) * 100, 2),
    }
    return {**rates(frame), "per_language": {lang: rates(g) for lang, g in frame.groupby("language")}}


@click.command()
@click.option("--model-name", default="Qwen/Qwen3-ASR-0.6B-hf", show_default=True)
@click.option("--adapter", default=None, type=click.Path(path_type=Path), help="peft adapter dir (trainer output)")
@click.option("--chunks-dir", required=True, type=click.Path(path_type=Path))
@click.option("--out", required=True, type=click.Path(path_type=Path), help="hypotheses parquet (summary json written next to it)")
@click.option("--force-language/--detect-language", default=False, show_default=True, help="give the model the chunk's language")
@click.option("--limit", default=None, type=int)
@click.option("--batch-size", default=8, show_default=True)
@click.option("--max-new-tokens", default=256, show_default=True)
@click.option("--repetition-penalty", default=1.0, show_default=True)
@click.option("--loop-ratio", default=2.4, show_default=True, help="compression ratio above which a clip is re-decoded (0 = off)")
@click.option("--device", default="cuda", show_default=True)
def main(
    model_name: str,
    adapter: Path | None,
    chunks_dir: Path,
    out: Path,
    force_language: bool,
    limit: int | None,
    batch_size: int,
    max_new_tokens: int,
    repetition_penalty: float,
    loop_ratio: float,
    device: str,
) -> None:
    """transcribe chunks (resumable) and report WER/CER."""
    rows = read_chunks(chunks_dir)
    rows = rows[rows["audio_path"].map(lambda p: (chunks_dir / p).exists())]
    rows = rows.iloc[:limit] if limit else rows
    done = pd.read_parquet(out).to_dict("records") if out.exists() else []
    todo = rows[~rows["chunk_id"].isin({r["chunk_id"] for r in done})]
    click.echo(f"{len(done)} chunks already transcribed, {len(todo)} to go")

    model, processor = load(model_name, adapter, device, torch.bfloat16)
    for step, start in enumerate(range(0, len(todo), batch_size)):
        batch = todo.iloc[start : start + batch_size]
        wavs, kept = [], []
        for _, row in batch.iterrows():
            try:
                wavs.append(load_chunk_audio(row, chunks_dir))
                kept.append(row)
            except Exception:  # truncated/corrupt source file
                click.echo(f"unreadable audio, skipped: {row['chunk_id']}")
        if not wavs:
            continue
        languages = [LANGUAGES.get(r["language"]) for r in kept] if force_language else None
        for row, hyp in zip(kept, transcribe(model, processor, wavs, languages, max_new_tokens, repetition_penalty, loop_ratio)):
            done.append(
                {
                    "chunk_id": row["chunk_id"],
                    "language": row["language"],
                    "detected": hyp["language"],
                    "ref": str(row["lyrics"]),
                    "hyp": hyp["transcription"],
                }
            )
        if step % 50 == 49:
            pd.DataFrame(done).to_parquet(out, index=False)
            click.echo(f"{len(done)}/{len(rows)} chunks done")

    frame = pd.DataFrame(done)
    frame.to_parquet(out, index=False)
    result = {**score(frame), "model": model_name, "adapter": str(adapter) if adapter else None, "chunks_dir": str(chunks_dir)}
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    click.echo(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
