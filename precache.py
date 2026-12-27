"""asr encoder caching: run audio chunks through the frozen encoder and save to safetensors.

audio can come from per-chunk blobs (prepare_chunks) or windows sliced from full mix
files (build_muljam_chunks); separation (htdemucs) is optional and off by default for
mixture training.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import encode_audio, load_model
from separation import load_separator as _load_separator, separate_vocals as _separate_vocals


@lru_cache(maxsize=8)
def _decode_song(path: str, sample_rate: int) -> np.ndarray:
    """decode a full audio file to mono float32 at sample_rate (cached per worker)."""
    import subprocess

    command = [
        "ffmpeg", "-v", "error", "-i", path,
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ]
    audio = subprocess.check_output(command)
    return np.frombuffer(audio, dtype=np.float32).copy()


def load_chunk_audio(row: pd.Series | dict, audio_root: Path, sample_rate: int = 16000) -> np.ndarray:
    """load one chunk's audio: a safetensors blob, or a window sliced from a full file."""
    path = Path(audio_root) / row["audio_path"]
    if path.suffix == ".safetensors":
        return load_file(path)["audio"].numpy()
    song = _decode_song(str(path), sample_rate)
    sr = sample_rate
    start, end = int(float(row["chunk_start"]) * sr), int(float(row["chunk_end"]) * sr)
    chunk = song[max(0, start) : end]
    target = end - max(0, start)
    if len(chunk) < target:
        chunk = np.pad(chunk, (0, target - len(chunk)))
    return chunk


def read_chunks(data_dir: Path) -> pd.DataFrame:
    """load chunk metadata, preferring parquet and falling back to csv."""
    pq, csv = data_dir / "chunks.parquet", data_dir / "chunks.csv"
    return pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)


class ChunkDataset(Dataset):
    """loads audio chunks from a prepared chunks directory."""

    def __init__(self, meta_path: Path, audio_root: Path, sample_rate: int = 16000):
        self.df = pd.read_parquet(meta_path) if meta_path.suffix == ".parquet" else pd.read_csv(meta_path)
        self.audio_root = audio_root
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            wav = load_chunk_audio(row, self.audio_root, self.sample_rate)
        except Exception:
            # truncated/corrupt source file (e.g. still downloading) — skip, don't kill the run
            return {"chunk_id": row["chunk_id"], "wav": None, "lang": "", "lyrics": ""}
        return {
            "index": idx,
            "chunk_id": row["chunk_id"],
            "wav": wav,
            "lang": row.get("language", ""),
            "lyrics": row["lyrics"],
        }


def collate_chunks(batch):
    return batch


@click.command()
@click.option("--model-name", default="Qwen/Qwen3-ASR-0.6B-hf", show_default=True)
@click.option("--data-dir", required=True, type=click.Path(path_type=Path), help="dir containing chunks.parquet + audio/")
@click.option("--output-dir", default=None, type=click.Path(path_type=Path), help="where to save cached features (defaults to data-dir/cache/)")
@click.option("--batch-size", default=1, show_default=True, help="batch size; model encodes one audio at a time internally")
@click.option("--num-workers", default=4, show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--dtype", default="bfloat16", type=click.Choice(["float16", "bfloat16", "float32"]), show_default=True)
@click.option("--separate-vocals/--no-separate-vocals", default=False, show_default=True, help="isolate vocals with htdemucs before encoding")
@click.option("--limit", default=None, type=int, help="limit number of chunks for testing")
def main(
    model_name: str,
    data_dir: Path,
    output_dir: Path | None,
    batch_size: int,
    num_workers: int,
    device: str,
    dtype: str,
    separate_vocals: bool,
    limit: int | None,
):
    """pre-cache audio encoder outputs for training efficiency (resumable)."""
    if output_dir is None:
        output_dir = data_dir / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    model, processor = load_model(model_name, device=device, dtype=dt)
    model.eval()

    separator = _load_separator(device=device, dtype=dt) if separate_vocals else None

    meta_path = data_dir / "chunks.parquet"
    if not meta_path.exists():
        meta_path = data_dir / "chunks.csv"
    dataset = ChunkDataset(meta_path, audio_root=data_dir)
    if limit:
        dataset.df = dataset.df.iloc[:limit]
    missing = ~dataset.df["audio_path"].apply(lambda p: (data_dir / p).exists())
    if missing.any():
        click.echo(f"skipping {int(missing.sum())} chunks with missing audio files")
        dataset.df = dataset.df[~missing].reset_index(drop=True)

    old_rows: list[dict] = []
    cache_meta_path = output_dir / "cache.parquet"
    if cache_meta_path.exists():
        done = pd.read_parquet(cache_meta_path)
        old_rows = done.to_dict("records")
        if not limit:
            dataset.df = dataset.df[~dataset.df["chunk_id"].isin(done["chunk_id"])].reset_index(drop=True)
            click.echo(f"resuming: {len(old_rows)} chunks already cached, {len(dataset.df)} to go")

    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_chunks)

    meta_rows = []
    skipped = 0
    for step, batch in enumerate(tqdm(loader, desc="precaching")):
        if step % 500 == 499:  # flush the index so an interrupted run can resume
            pd.DataFrame(old_rows + meta_rows).to_parquet(cache_meta_path, index=False)
        items = [item for item in batch if item["wav"] is not None]
        skipped += len(batch) - len(items)
        wavs = [item["wav"] for item in items]
        chunk_ids = [item["chunk_id"] for item in items]
        if not wavs:
            continue

        if separator is not None:
            wavs = [_separate_vocals(separator, w, device=device) for w in wavs]
        features, lengths = encode_audio(model, processor, wavs, device)

        offset = 0
        for i, cid in enumerate(chunk_ids):
            n = lengths[i].item()
            feats = features[offset : offset + n].cpu().to(torch.bfloat16)
            save_path = output_dir / f"{cid}.safetensors"
            save_file({"features": feats}, save_path)
            meta_rows.append({
                "chunk_id": cid,
                "cache_path": str(save_path.relative_to(data_dir)),
                "num_features": n,
            })
            offset += n

    meta_df = pd.DataFrame(old_rows + meta_rows)
    meta_df.to_parquet(cache_meta_path, index=False)
    click.echo(f"saved {len(meta_rows)} new cached feature sets ({len(meta_df)} total) to {output_dir}")
    if skipped:
        click.echo(f"skipped {skipped} unreadable chunks (re-run later to fill)")


if __name__ == "__main__":
    main()
