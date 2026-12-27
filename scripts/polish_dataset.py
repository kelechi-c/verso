"""surgical cpu hygiene polish for data/verso-sft-v1 (train + valid).

fixes two verified artifacts without touching audio:
  1. english-only standalone lowercase `i` / `i'm` / `i'll` / `i've` / `i'd` -> `I...`
     (scoped strictly to language == 'en' so italian article `i` is untouched).
  2. trims mid-word 1-char cutoffs at the very end of music4all 30s excerpts
     (e.g. `...di un u`), while preserving valid 1-letter words (`a`, `i`, `y`, `o`, `e`).
also runs full integrity checks (empty/instrumental parity, whitespace, song overlap).
"""

from __future__ import annotations

import pathlib as pl
import re
from typing import Any

import click
import pandas as pd

EN_I_RE = re.compile(r"\bi(?=(?:'(?:m|ll|ve|d))?\b)")
DANGLING_TAIL_RE = re.compile(r"(\s+)([bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZ])$")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def polish_text(text: str, language: str, source: str, is_instrumental: bool) -> str:
    """returns cleaned lyrics string for one chunk."""
    if is_instrumental:
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = "\n".join(MULTI_SPACE_RE.sub(" ", ln).strip() for ln in out.split("\n"))
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    if language == "en":
        out = EN_I_RE.sub("I", out)
    if source in {"music4all", "acestep"}:
        out = DANGLING_TAIL_RE.sub("", out).rstrip()
    return out


def polish_split(split_dir: pl.Path, dry_run: bool) -> dict[str, Any]:
    """polishes one split directory and returns before/after counts."""
    pq = split_dir / "chunks.parquet"
    df = pd.read_parquet(pq)
    before = df["lyrics"].fillna("").astype(str).tolist()
    after = [
        polish_text(txt, str(lang), str(src), bool(inst))
        for txt, lang, src, inst in zip(before, df["language"], df["source"], df["is_instrumental"])
    ]
    changed = [(i, b, a) for i, (b, a) in enumerate(zip(before, after)) if b != a]
    if not dry_run and changed:
        df["lyrics"] = after
        df.to_parquet(pq, index=False)
        df.to_csv(split_dir / "chunks.csv", index=False)

    # Integrity checks
    inst_nonempty = sum(1 for a, inst in zip(after, df["is_instrumental"]) if inst and a != "")
    voc_empty = sum(1 for a, inst in zip(after, df["is_instrumental"]) if (not inst) and a == "")
    missing_audio = sum(1 for p in df["audio_path"] if not (split_dir / p).exists())
    return {
        "split": split_dir.name,
        "rows": len(df),
        "changed": len(changed),
        "inst_nonempty": inst_nonempty,
        "voc_empty": voc_empty,
        "missing_audio": missing_audio,
        "sample_diffs": [
            {"chunk_id": str(df.iloc[i]["chunk_id"]), "source": str(df.iloc[i]["source"]), "before": b[-80:], "after": a[-80:]}
            for i, b, a in changed[:4]
        ],
    }


@click.command()
@click.option("--data-dir", default="data/verso-sft-v1", show_default=True, type=pl.Path)
@click.option("--dry-run/--apply", default=False, show_default=True)
def main(data_dir: pl.Path, dry_run: bool) -> None:
    """runs hygiene polish and integrity verification on train + valid splits."""
    import json

    results = [polish_split(data_dir / name, dry_run) for name in ("train", "valid")]
    tr_songs = set(pd.read_parquet(data_dir / "train/chunks.parquet")["song_id"])
    va_songs = set(pd.read_parquet(data_dir / "valid/chunks.parquet")["song_id"])
    report = {
        "dry_run": dry_run,
        "song_overlap": len(tr_songs & va_songs),
        "splits": results,
    }
    click.echo(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
