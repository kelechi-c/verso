"""asr encoder caching: run audio chunks through the frozen encoder and save to safetensors."""

from __future__ import annotations

from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import encode_audio, load_model
from separation import load_separator as _load_separator, separate_vocals as _separate_vocals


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
        audio_path = self.audio_root / row["audio_path"]
        wav, sr = self._load(audio_path)
        return {
            "index": idx,
            "chunk_id": row["chunk_id"],
            "wav": wav,
            "lang": row.get("language", ""),
            "lyrics": row["lyrics"],
        }

    def _load(self, path: Path) -> tuple[np.ndarray, int]:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            import torch
            arr = load_file(path)["audio"].numpy()
            return arr, self.sample_rate
        import soundfile as sf
        wav, sr = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(-1)
        if sr != self.sample_rate:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.sample_rate).astype(np.float32)
        return wav, self.sample_rate


def collate_chunks(batch):
    return batch


@click.command()
@click.option("--model-name", default="Qwen/Qwen3-ASR-1.7B", show_default=True)
@click.option("--data-dir", required=True, type=click.Path(path_type=Path), help="dir containing chunks.parquet + audio/")
@click.option("--output-dir", default=None, type=click.Path(path_type=Path), help="where to save cached features (defaults to data-dir/cache/)")
@click.option("--batch-size", default=1, show_default=True, help="batch size; model encodes one audio at a time internally")
@click.option("--num-workers", default=4, show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--dtype", default="bfloat16", type=click.Choice(["float16", "bfloat16", "float32"]), show_default=True)
@click.option("--separate-vocals/--no-separate-vocals", default=True, show_default=True, help="isolate vocals with htdemucs before encoding")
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
    """pre-cache audio encoder outputs for training efficiency."""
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

    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_chunks)

    meta_rows = []
    for batch in tqdm(loader, desc="precaching"):
        wavs = [item["wav"] for item in batch]
        chunk_ids = [item["chunk_id"] for item in batch]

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

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_parquet(output_dir / "cache.parquet", index=False)
    click.echo(f"saved {len(meta_rows)} cached feature sets to {output_dir}")


if __name__ == "__main__":
    main()
