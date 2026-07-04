from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import NamedTuple

import click
import numpy as np
import pandas as pd
from datasets import Audio, load_dataset


# this script builds timestamp-guided audio/lyric chunks from jamendolyrics rows.
# each pure helper returns new values; only the cli layer touches dataset/io state.


class Config(NamedTuple):
    dataset: str
    split: str
    output_dir: Path
    limit: int
    sample_rate: int
    chunk_seconds: float
    overlap_seconds: float
    audio_column: str
    audio_format: str


class Window(NamedTuple):
    index: int
    start: float
    end: float


class LyricLine(NamedTuple):
    start: float
    end: float
    text: str


def as_lines(raw_lines: list[dict]) -> tuple[LyricLine, ...]:
    """normalizes dataset line dictionaries into immutable timestamp records."""
    return tuple(
        LyricLine(float(line["start"]), float(line["end"]), str(line["text"]))
        for line in raw_lines
    )


def make_windows(end_time: float, chunk_seconds: float, overlap_seconds: float) -> tuple[Window, ...]:
    """creates fixed-size windows with hop = chunk length - overlap."""
    hop = chunk_seconds - overlap_seconds
    count = max(1, int(np.ceil(max(end_time - chunk_seconds, 0.0) / hop)) + 1)
    return tuple(Window(i, i * hop, i * hop + chunk_seconds) for i in range(count))


def lines_in_window(lines: tuple[LyricLine, ...], window: Window) -> tuple[LyricLine, ...]:
    """selects lyric lines whose timestamps overlap a chunk window."""
    return tuple(line for line in lines if line.start < window.end and line.end > window.start)


def join_lyrics(lines: tuple[LyricLine, ...]) -> str:
    """joins selected lyric lines while preserving the dataset's line breaks."""
    return "".join(line.text for line in lines).strip()


def slug(text: str) -> str:
    """keeps filenames readable while avoiding path-unfriendly characters."""
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in text)
    return "_".join(part for part in safe.split("_") if part)


def audio_suffix(audio_format: str) -> str:
    """maps the requested storage format to a file extension."""
    return {"txt": "txt", "npy": "npy", "safetensors": "safetensors"}[audio_format]


def decode_audio(path: Path, sample_rate: int) -> np.ndarray:
    """decodes audio with ffmpeg into mono float32 samples at the target rate."""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-",
    ]
    audio = subprocess.check_output(command)
    return np.frombuffer(audio, dtype=np.float32).copy()


def audio_slice(audio: np.ndarray, window: Window, sample_rate: int) -> np.ndarray:
    """extracts a fixed-length chunk and zero-pads the tail when needed."""
    start = round(window.start * sample_rate)
    end = round(window.end * sample_rate)
    chunk = audio[start:end]
    target = end - start
    if len(chunk) == target:
        return chunk
    return np.pad(chunk, (0, target - len(chunk)))


def chunk_rows(row: dict, row_index: int, audio: np.ndarray, config: Config) -> tuple[dict, ...]:
    """builds metadata rows for every timestamp-guided chunk in one song."""
    lines = as_lines(row["lines"])
    end_time = max((line.end for line in lines), default=len(audio) / config.sample_rate)
    song = slug(row["name"])
    rows = []
    for window in make_windows(end_time, config.chunk_seconds, config.overlap_seconds):
        selected = lines_in_window(lines, window)
        if not selected:
            continue
        stem = f"{row_index:03d}_{song}_{window.index:03d}"
        rows.append(
            {
                "chunk_id": stem,
                "sample_index": row_index,
                "source_name": row["name"],
                "artist": row["artist"],
                "title": row["title"],
                "language": row["language"],
                "genre": row["genre"],
                "license_type": row["license_type"],
                "audio_path": f"audio/{stem}.{audio_suffix(config.audio_format)}",
                "sample_rate": config.sample_rate,
                "chunk_start": window.start,
                "chunk_end": window.end,
                "lyrics": join_lyrics(selected),
                "line_count": len(selected),
                "lines_json": json.dumps([line._asdict() for line in selected], ensure_ascii=False),
            }
        )
    return tuple(rows)


def write_metadata(rows: tuple[dict, ...], output_dir: Path) -> None:
    """writes chunk metadata as both csv and parquet for quick inspection/training."""
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "chunks.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    frame.to_parquet(output_dir / "chunks.parquet", index=False)


def save_audio(path: Path, chunk: np.ndarray, audio_format: str) -> None:
    """writes one chunk as text, npy, or safetensors."""
    if audio_format == "txt":
        np.savetxt(path, chunk, fmt="%.8g")
        return
    if audio_format == "npy":
        np.save(path, chunk)
        return
    from safetensors.torch import save_file
    import torch

    save_file({"audio": torch.from_numpy(chunk)}, path)


def save_chunks(row: dict, row_index: int, audio: np.ndarray, rows: tuple[dict, ...], config: Config) -> None:
    """saves one numpy array per metadata row using the row's chunk window."""
    audio_dir = config.output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for meta in rows:
        window = Window(0, float(meta["chunk_start"]), float(meta["chunk_end"]))
        chunk = audio_slice(audio, window, config.sample_rate)
        save_audio(config.output_dir / meta["audio_path"], chunk, config.audio_format)


def prepare(config: Config) -> tuple[dict, ...]:
    """loads a small dataset subset, chunks audio, saves arrays, and returns metadata."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(config.dataset, split=config.split)
    dataset = dataset.cast_column(config.audio_column, Audio(sampling_rate=config.sample_rate, decode=False))
    rows = []
    for row_index, row in enumerate(dataset.select(range(config.limit))):
        audio_path = Path(row[config.audio_column]["path"])
        audio = decode_audio(audio_path, config.sample_rate)
        chunk_meta = chunk_rows(row, row_index, audio, config)
        save_chunks(row, row_index, audio, chunk_meta, config)
        rows.extend(chunk_meta)
        click.echo(f"processed {row['name']} into {len(chunk_meta)} chunks")
    return tuple(rows)


@click.command()
@click.option("--dataset", default="jamendolyrics/jam-alt", show_default=True)
@click.option("--split", default="test", show_default=True)
@click.option("--output-dir", default="hoot/data/chunks", type=click.Path(path_type=Path), show_default=True)
@click.option("--limit", default=10, show_default=True)
@click.option("--sample-rate", default=16000, show_default=True)
@click.option("--chunk-seconds", default=30.0, show_default=True)
@click.option("--overlap-seconds", default=5.0, show_default=True)
@click.option("--audio-column", default="audio", show_default=True)
@click.option("--audio-format", default="txt", type=click.Choice(["txt", "npy", "safetensors"]), show_default=True)
def main(
    dataset: str,
    split: str,
    output_dir: Path,
    limit: int,
    sample_rate: int,
    chunk_seconds: float,
    overlap_seconds: float,
    audio_column: str,
    audio_format: str,
) -> None:
    """creates timestamp-guided jam-alt audio chunks and lyric metadata."""
    config = Config(
        dataset,
        split,
        output_dir,
        limit,
        sample_rate,
        chunk_seconds,
        overlap_seconds,
        audio_column,
        audio_format,
    )
    if overlap_seconds >= chunk_seconds:
        raise click.BadParameter("overlap-seconds must be smaller than chunk-seconds")
    rows = prepare(config)
    write_metadata(rows, output_dir)
    click.echo(f"wrote {len(rows)} chunks to {output_dir}")


if __name__ == "__main__":
    main()
