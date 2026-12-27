"""build line-packed training chunks from muljam v2 meta + v1 formatted lyrics + mixes.

the v2 split meta (id,file,lang,start,end,wrd) is timed but uppercase, unpunctuated and
digit-stripped; the v1 per-song json (`output`, LyricWhiz repo `MulJam/{train,test}`) holds
the same words cased, punctuated and line-broken, but untimed. we align the two word
sequences per song so every timed line maps to a span of formatted tokens.

chunks are whole consecutive lines packed up to chunk_seconds: the cut always falls between
two lines, never through one, so audio and target cover the same words. the target is the
formatted token span from the first to the last matched word of the chunk. chunks whose
lines mostly fail to align are dropped (--min-match). audio_path points at the full mix via
a `mix` symlink inside the output dir; precache slices the window at load time.
"""

from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

import click
import pandas as pd

from prepare_chunks import LyricLine, pack_lines

NON_WORD = re.compile(r"[^\w\s']", re.UNICODE)


class Config(NamedTuple):
    meta: Path
    mix_dir: Path
    lyrics_dir: Path
    output_dir: Path
    chunk_seconds: float
    min_seconds: float
    min_match: float
    max_songs: int | None
    seed: int


class Token(NamedTuple):
    text: str
    newline: bool  # a lyric line break follows this token


def norm_words(text: str) -> list[str]:
    """comparison form: lowercase words with punctuation removed (apostrophes kept)."""
    return NON_WORD.sub(" ", text.lower()).split()


def load_tokens(lyrics_dir: Path, song_id: str) -> tuple[Token, ...]:
    """formatted full-song lyrics as whitespace tokens; empty if the song has none.

    reads the v1 json (`train/` or `test/`), or a plain `<id>.txt` as in v2 song-level-test.
    """
    names = (f"train/{song_id}.json", f"test/{song_id}.json", f"{song_id}.txt")
    path = next((lyrics_dir / n for n in names if (lyrics_dir / n).exists()), None)
    text = path.read_text() if path else "{}"
    output = text if path and path.suffix == ".txt" else json.loads(text).get("output", "")
    lines = [line.split() for line in output.splitlines()] if isinstance(output, str) else []
    return tuple(Token(tok, i == len(words) - 1) for words in lines for i, tok in enumerate(words))


def align_lines(lines: tuple[LyricLine, ...], tokens: tuple[Token, ...]) -> tuple[tuple[int, ...], ...]:
    """for each timed line, the indices of formatted tokens its words matched (may be empty)."""
    line_of = [i for i, line in enumerate(lines) for _ in norm_words(line.text)]
    token_of = [i for i, tok in enumerate(tokens) for _ in norm_words(tok.text)]
    a = [w for line in lines for w in norm_words(line.text)]
    b = [w for tok in tokens for w in norm_words(tok.text)]
    hits: list[list[int]] = [[] for _ in lines]
    for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            hits[line_of[block.a + k]].append(token_of[block.b + k])
    return tuple(tuple(h) for h in hits)


def render(tokens: tuple[Token, ...]) -> str:
    """joins tokens with spaces, restoring the lyric line breaks."""
    return "".join(tok.text + ("\n" if tok.newline else " ") for tok in tokens).strip()


def select_songs(meta: pd.DataFrame, max_songs: int | None, seed: int) -> set[str]:
    """language-proportional stratified sample of song files (all songs if unbounded)."""
    songs = meta.groupby("file")["lang"].agg(lambda s: s.mode().iat[0])
    if max_songs is None or len(songs) <= max_songs:
        return set(songs.index)
    counts = songs.value_counts()
    alloc = (counts / counts.sum() * max_songs).round().astype(int)
    chosen: list[str] = []
    for lang_name, n in alloc.items():
        pool = songs[songs == lang_name].index.tolist()
        chosen.extend(pd.Series(pool).sample(n=min(n, len(pool)), random_state=seed).tolist())
    return set(chosen)


def song_rows(file: str, lines: tuple[LyricLine, ...], lang: str, config: Config) -> tuple[dict, ...]:
    """builds chunk metadata rows for every packed line group in one song."""
    song_id = Path(file).stem.removesuffix(".low")
    tokens = load_tokens(config.lyrics_dir, song_id)
    hits = align_lines(lines, tokens)
    rows = []
    for index, group in enumerate(pack_lines(lines, config.chunk_seconds)):
        matched = [t for i in group for t in hits[i]]
        words = sum(len(norm_words(lines[i].text)) for i in group)
        start, end = lines[group[0]].start, lines[group[-1]].end
        if not matched or end - start < config.min_seconds:
            continue
        rows.append(
            {
                "chunk_id": f"{song_id}_{index:03d}",
                "source_name": file,
                "language": lang,
                "audio_path": f"mix/{file}",
                "sample_rate": 16000,
                "chunk_start": start,
                "chunk_end": end,
                "lyrics": render(tokens[min(matched) : max(matched) + 1]),
                "line_count": len(group),
                "match": round(len(matched) / max(1, words), 3),
            }
        )
    return tuple(rows)


def build(config: Config) -> pd.DataFrame:
    """reads the meta, selects songs, chunks each song, writes and returns the kept rows."""
    meta = pd.read_csv(config.meta)
    keep = select_songs(meta, config.max_songs, config.seed)
    if len(keep) < meta["file"].nunique():
        click.echo(f"stratified subset: {len(keep)}/{meta['file'].nunique()} songs")
    meta = meta[meta["file"].isin(keep)]

    rows: list[dict] = []
    for file, group in meta.groupby("file", sort=True):
        lines = tuple(
            LyricLine(float(r.start), float(r.end), str(r.wrd).strip())
            for r in group.sort_values("start").itertuples()
        )
        rows.extend(song_rows(file, lines, group["lang"].mode().iat[0], config))

    frame = pd.DataFrame(rows)
    kept = frame[frame["match"] >= config.min_match].reset_index(drop=True)
    click.echo(f"dropped {len(frame) - len(kept)}/{len(frame)} chunks below match {config.min_match}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    link = config.output_dir / "mix"
    if not link.exists():
        os.symlink(config.mix_dir.resolve(), link)
    kept.to_csv(config.output_dir / "chunks.csv", index=False)
    kept.to_parquet(config.output_dir / "chunks.parquet", index=False)
    return kept


@click.command()
@click.option("--meta", required=True, type=click.Path(path_type=Path, exists=True), help="preconstructed .meta file")
@click.option("--mix-dir", required=True, type=click.Path(path_type=Path, exists=True), help="dir holding the .low.mp3 mixes")
@click.option("--lyrics-dir", required=True, type=click.Path(path_type=Path, exists=True), help="LyricWhiz MulJam dir (train/ + test/ json)")
@click.option("--output-dir", required=True, type=click.Path(path_type=Path))
@click.option("--chunk-seconds", default=30.0, show_default=True)
@click.option("--min-seconds", default=2.0, show_default=True)
@click.option("--min-match", default=0.9, show_default=True, help="min share of a chunk's timed words found in the formatted lyrics")
@click.option("--max-songs", default=None, type=int, help="language-proportional subset size (default: all)")
@click.option("--seed", default=0, show_default=True)
def main(
    meta: Path,
    mix_dir: Path,
    lyrics_dir: Path,
    output_dir: Path,
    chunk_seconds: float,
    min_seconds: float,
    min_match: float,
    max_songs: int | None,
    seed: int,
) -> None:
    """create line-packed muljam chunks with formatted lyrics for precaching."""
    config = Config(meta, mix_dir, lyrics_dir, output_dir, chunk_seconds, min_seconds, min_match, max_songs, seed)
    frame = build(config)
    langs = frame.groupby("language")["chunk_id"].count().to_dict()
    hours = (frame["chunk_end"] - frame["chunk_start"]).sum() / 3600
    click.echo(f"wrote {len(frame)} chunks ({frame['source_name'].nunique()} songs, {hours:.1f}h) to {output_dir}")
    click.echo(f"chunks per language: {langs}")


if __name__ == "__main__":
    main()
