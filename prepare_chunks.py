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


# this script builds line-packed audio/lyric chunks from jamendolyrics rows (see pack_lines).
# each pure helper returns new values; only the cli layer touches dataset/io state.


class Config(NamedTuple):
    dataset: str
    split: str
    output_dir: Path
    limit: int
    sample_rate: int
    chunk_seconds: float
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


def pack_lines(lines: tuple[LyricLine, ...], chunk_seconds: float) -> tuple[tuple[int, ...], ...]:
    """greedily groups consecutive line indices into windows no longer than chunk_seconds.

    a window always starts and ends on a line boundary, so its audio and its lyrics cover
    the same words; a line longer than chunk_seconds is skipped and breaks the run.
    """
    groups: list[list[int]] = []
    for i, line in enumerate(lines):
        if line.end - line.start > chunk_seconds:
            groups.append([])
        elif groups and groups[-1] and line.end - lines[groups[-1][0]].start <= chunk_seconds:
            groups[-1].append(i)
        else:
            groups.append([i])
    return tuple(tuple(g) for g in groups if g)


def join_lyrics(lines: tuple[LyricLine, ...]) -> str:
    """joins selected lyric lines with newlines so targets carry line-break structure."""
    return "\n".join(line.text for line in lines).strip()


def slug(text: str) -> str:
    """keeps filenames readable while avoiding path-unfriendly characters."""
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in text)
    return "_".join(part for part in safe.split("_") if part)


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
    song = slug(row["name"])
    rows = []
    for index, group in enumerate(pack_lines(lines, config.chunk_seconds)):
        selected = tuple(lines[i] for i in group)
        window = Window(index, selected[0].start, selected[-1].end)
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
                "audio_path": f"audio/{stem}.safetensors",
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
    """writes one chunk as a safetensors float32 blob."""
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
@click.option("--output-dir", default="data/chunks", type=click.Path(path_type=Path), show_default=True)
@click.option("--limit", default=10, show_default=True)
@click.option("--sample-rate", default=16000, show_default=True)
@click.option("--chunk-seconds", default=30.0, show_default=True)
@click.option("--audio-column", default="audio", show_default=True)
@click.option("--audio-format", default="safetensors", type=click.Choice(["safetensors"]), show_default=True)
def main(
    dataset: str,
    split: str,
    output_dir: Path,
    limit: int,
    sample_rate: int,
    chunk_seconds: float,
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
        audio_column,
        audio_format,
    )
    rows = prepare(config)
    write_metadata(rows, output_dir)
    click.echo(f"wrote {len(rows)} chunks to {output_dir}")


if __name__ == "__main__":
    main()
