"""materializes the weighted v3 training manifest for the extra formatting epoch.

weights: muljam 1x, music4all 3x (stanza/punctuation-rich), gtsinger_mix 0.5x
(stratified by language, unpunctuated), music4all_inst 1x. audio_path points back to
../train/audio so no audio is duplicated.
"""

from __future__ import annotations

import pathlib as pl

import click
import pandas as pd

COLUMNS = [
    "chunk_id", "source", "song_id", "artist", "title", "language",
    "audio_path", "chunk_start", "chunk_end", "duration_sec", "lyrics",
    "teacher_wer", "coverage", "verified_by", "is_instrumental",
]


@click.command()
@click.option("--data-dir", default="data/verso-sft-v3", show_default=True, type=pl.Path)
@click.option("--m4-weight", default=3, show_default=True, type=int)
@click.option("--gtsinger-weight", default=0.5, show_default=True, type=float)
@click.option("--seed", default=42, show_default=True, type=int)
def main(data_dir: pl.Path, m4_weight: int, gtsinger_weight: float, seed: int) -> None:
    """writes train_weighted/chunks.parquet from the filtered v3 train split."""
    train = pd.read_parquet(data_dir / "train" / "chunks.parquet")
    rows: list[pd.DataFrame] = []

    mul = train[train["source"] == "muljam"]
    rows.append(mul)

    m4 = train[train["source"] == "music4all"]
    for rep in range(m4_weight):
        copy = m4.copy()
        copy["chunk_id"] = copy["chunk_id"].astype(str) + f"__w{rep}"
        rows.append(copy)

    gts = train[train["source"] == "gtsinger_mix"]
    picked = []
    for _, grp in gts.groupby(["source", "language"]):
        n = max(1, int(round(len(grp) * gtsinger_weight)))
        picked.append(grp.sample(n=min(n, len(grp)), random_state=seed))
    rows.append(pd.concat(picked, ignore_index=True))

    inst = train[train["source"] == "music4all_inst"]
    rows.append(inst)

    out = pd.concat(rows, ignore_index=True)
    out["audio_path"] = out["audio_path"].map(lambda p: f"../train/{p}")
    out_dir = data_dir / "train_weighted"
    out_dir.mkdir(exist_ok=True)
    out[COLUMNS].to_parquet(out_dir / "chunks.parquet", index=False)
    click.echo(f"weighted chunks: {len(out)} -> {out_dir}")
    click.echo(out.groupby("source").size().to_dict())


if __name__ == "__main__":
    main()
