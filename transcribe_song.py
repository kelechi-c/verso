"""transcribe one full song (e.g. bad_guy.mp3) with sliding 30s windows.

manual eval tool: decodes the audio, transcribes each non-overlapping window, and
joins the per-window lyrics with newlines. supports a peft adapter.
"""

from __future__ import annotations

from pathlib import Path

import click
import torch

from eval import load, transcribe
from precache import _decode_song


@click.command()
@click.argument("audio", type=click.Path(exists=True, path_type=Path))
@click.option("--model-name", default="Qwen/Qwen3-ASR-0.6B-hf", show_default=True)
@click.option("--adapter", default=None, type=click.Path(path_type=Path), help="peft adapter dir (trainer output)")
@click.option("--window-sec", default=30.0, show_default=True)
@click.option("--max-new-tokens", default=256, show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--dtype", default="bfloat16", type=click.Choice(["bfloat16", "float16"]), show_default=True)
@click.option("--out", default=None, type=click.Path(path_type=Path), help="output txt (default: <audio>.lyrics.txt)")
def main(
    audio: Path,
    model_name: str,
    adapter: Path | None,
    window_sec: float,
    max_new_tokens: int,
    device: str,
    dtype: str,
    out: Path | None,
) -> None:
    """transcribe a full song's lyrics window by window."""
    model, processor = load(model_name, adapter, device, {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype])

    wav = _decode_song(str(audio), 16000)
    total_sec = len(wav) / 16000
    click.echo(f"{audio.name}: {total_sec:.0f}s -> {int(-(-total_sec // window_sec))} windows")

    lyrics: list[str] = []
    start = 0.0
    while start < total_sec:
        chunk = wav[int(start * 16000) : int((start + window_sec) * 16000)]
        hyp = transcribe(model, processor, [chunk], None, max_new_tokens)[0]["transcription"]
        lyrics.append(hyp.strip())
        click.echo(f"  [{start:6.1f}s] {hyp.strip()[:70]}")
        start += window_sec

    text = "\n".join(part for part in lyrics if part)
    out = out or audio.with_suffix(".lyrics.txt")
    out.write_text(text + "\n")
    click.echo(f"saved {out}")


if __name__ == "__main__":
    main()
