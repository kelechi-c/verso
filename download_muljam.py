from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import NamedTuple
import click
import requests


class Config(NamedTuple):
    output_dir: Path
    ids_file: Path | None
    meta_file: Path | None
    skip_existing: bool
    quiet: bool


def load_ids(ids_file: Path) -> list[str]:
    """load track ids from npy or plain-text file (one id per line)."""
    if ids_file.suffix == ".npy":
        import numpy as np
        return [str(p) for p in np.load(ids_file)]
    return [line.strip() for line in ids_file.read_text().splitlines() if line.strip()]


def load_track_ids_from_meta(meta_file: Path) -> list[str]:
    """extract unique track file paths from a muljam metadata csv."""
    seen: set[str] = set()
    with meta_file.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            seen.add(str(row["file"]))
    return sorted(seen)


def resolve_ids(config: Config) -> list[str]:
    """resolve track ids from whatever source is configured."""
    if config.ids_file:
        return load_ids(config.ids_file)
    if config.meta_file:
        return load_track_ids_from_meta(config.meta_file)
    raise click.UsageError("provide --ids-file or --meta-file")


def make_url(track_id: str) -> str:
    """build the cdn url for a muljam track id (e.g. '89/1268989.low.mp3')."""
    return f"https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/{track_id}"


def download_one(url: str, dest: Path, quiet: bool, skip_existing: bool) -> bool:
    """download a single file. returns true if something was downloaded."""
    if skip_existing and dest.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    if not quiet:
        size_mb = dest.stat().st_size / 1_000_000
        click.echo(f"  {dest.name}  ({size_mb:.1f} mb)")
    return True


def download_all(track_ids: list[str], config: Config) -> tuple[int, int]:
    """download all tracks. returns (success_count, skip_count)."""
    ok = 0
    skipped = 0
    for track_id in track_ids:
        dest = config.output_dir / track_id
        try:
            downloaded = download_one(make_url(track_id), dest, config.quiet, config.skip_existing)
            if downloaded:
                ok += 1
            else:
                skipped += 1
        except Exception as exc:
            click.echo(f"  error: {track_id}: {exc}", err=True)
    return ok, skipped


@click.command()
@click.option(
    "--output-dir",
    default="data/muljam/mix",
    type=click.Path(path_type=Path),
    show_default=True,
    help="where to save downloaded mp3 files (subdirectories mirror the cdn prefix layout)",
)
@click.option(
    "--ids-file",
    default=None,
    type=click.Path(path_type=Path, exists=True),
    help="npy or txt file with track ids (one per line, e.g. '89/1268989.low.mp3')",
)
@click.option(
    "--meta-file",
    default=None,
    type=click.Path(path_type=Path, exists=True),
    help="muljam metadata csv from which to extract track ids",
)
@click.option(
    "--skip-existing/--overwrite",
    default=True,
    show_default=True,
    help="skip files that already exist",
)
@click.option("--quiet", is_flag=True, default=False, help="suppress per-file output")
def main(
    output_dir: Path,
    ids_file: Path | None,
    meta_file: Path | None,
    skip_existing: bool,
    quiet: bool,
) -> None:
    """download muljam v2 audio tracks from the mtg-jamendo cdn."""
    config = Config(output_dir, ids_file, meta_file, skip_existing, quiet)
    track_ids = resolve_ids(config)
    click.echo(f"resolved {len(track_ids)} track(s)")
    ok, skipped = download_all(track_ids, config)
    click.echo(f"done: {ok} downloaded, {skipped} skipped")


if __name__ == "__main__":
    main()
