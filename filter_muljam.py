from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

import click

FilterFn = Callable[[dict], bool]

MIN_DURATION = 1.0
MAX_DURATION = 30.0
MIN_CHARS = 3
MAX_TEXT_AUDIO_RATIO = 10.0
MAX_REPEATED_IN_SONG = 0.6

RE_NON_ALPHA = re.compile(r"[^a-zA-ZÀ-ÿ\u0400-\u04FF\u4E00-\u9FFF\s]")


def filter_duration(row: dict) -> bool:
    """reject segments shorter than min or longer than max."""
    dur = float(row["end"]) - float(row["start"])
    return MIN_DURATION <= dur <= MAX_DURATION


def filter_reasonable_text(row: dict) -> bool:
    """reject empty, too short, or whitespace-only transcripts."""
    text = str(row.get("wrd", row.get("gt", ""))).strip()
    return len(text) >= MIN_CHARS


def filter_text_audio_ratio(row: dict) -> bool:
    """reject segments where text is suspiciously long for the audio duration."""
    dur = float(row["end"]) - float(row["start"])
    text = str(row.get("wrd", row.get("gt", "")))
    words = len(text.split())
    if dur <= 0:
        return False
    return (words / dur) <= MAX_TEXT_AUDIO_RATIO


def filter_alignment_sanity(row: dict) -> bool:
    """reject inverted or zero-duration segments."""
    start = float(row["start"])
    end = float(row["end"])
    return 0 <= start < end


def filter_non_printable(row: dict) -> bool:
    """reject segments with excessive non-alphabetic characters."""
    text = str(row.get("wrd", row.get("gt", "")))
    if not text:
        return False
    non_alpha = RE_NON_ALPHA.findall(text)
    return len(non_alpha) / len(text) < 0.5


def filter_gibberish(row: dict) -> bool:
    """reject segments with abnormally high character repetition."""
    text = str(row.get("wrd", row.get("gt", ""))).upper()
    if not text:
        return False
    char_counts = Counter(c for c in text if c.isalpha())
    if not char_counts:
        return True
    most_common_count = char_counts.most_common(1)[0][1]
    return (most_common_count / sum(char_counts.values())) < 0.6


def build_filter_pipeline(filters: list[FilterFn]) -> FilterFn:
    """compose multiple filters into one."""
    def pipeline(row: dict) -> bool:
        for f in filters:
            if not f(row):
                return False
        return True
    return pipeline


def song_repeat_filter(meta_rows: list[dict], max_ratio: float = MAX_REPEATED_IN_SONG) -> set[str]:
    """return set of segment ids where text repeats too often within the same song."""
    from collections import defaultdict
    song_texts: dict[str, Counter] = defaultdict(Counter)
    song_seg_ids: dict[str, dict[str, str]] = defaultdict(dict)

    for row in meta_rows:
        song = row["file"]
        text = str(row.get("wrd", row.get("gt", ""))).strip().lower()
        seg_id = row["id"]
        song_texts[song][text] += 1
        song_seg_ids[song][text] = seg_id

    bad: set[str] = set()
    for song, counter in song_texts.items():
        total = sum(counter.values())
        for text, count in counter.items():
            if count / total > max_ratio:
                bad.add(song_seg_ids[song][text])
    return bad


def filter_by_repeat(rows: list[dict], max_ratio: float = MAX_REPEATED_IN_SONG) -> list[dict]:
    """remove segments whose text repeats too often within the same song."""
    bad_ids = song_repeat_filter(rows, max_ratio)
    return [row for row in rows if row["id"] not in bad_ids]


def filter_file(filepath: Path, filters: list[FilterFn], output: Path | None = None) -> list[dict]:
    """read metadata, apply filters, optionally write filtered output."""
    with filepath.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    pipeline = build_filter_pipeline(filters)
    passed = [row for row in rows if pipeline(row)]
    passed = filter_by_repeat(passed)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(passed)

    return passed


def report(original: list[dict], passed: list[dict], label: str) -> None:
    """print a filter summary."""
    kept = len(passed)
    total = len(original)
    click.echo(f"  {label}: {kept}/{total} kept ({kept/total*100:.0f}%)")


def show_samples(rows: list[dict], n: int = 5) -> None:
    """print a few sample rows for visual inspection."""
    for row in rows[:n]:
        dur = float(row["end"]) - float(row["start"])
        text = str(row.get("wrd", row.get("gt", "")))
        click.echo(f"    [{row['start']:>6s}-{row['end']:>6s}] ({dur:4.1f}s) [{row['lang']}] {text[:80]}")


DEFAULT_FILTERS: list[FilterFn] = [
    filter_alignment_sanity,
    filter_duration,
    filter_reasonable_text,
    filter_non_printable,
    filter_text_audio_ratio,
    filter_gibberish,
]


@click.command()
@click.argument("meta_file", type=click.Path(path_type=Path, exists=True))
@click.option(
    "--output", "-o",
    default=None,
    type=click.Path(path_type=Path),
    help="write filtered metadata to this path",
)
@click.option(
    "--sample", is_flag=True, default=False,
    help="print sample rows after filtering",
)
def main(meta_file: Path, output: Path | None, sample: bool) -> None:
    """filter muljam metadata through the quality pipeline."""
    with meta_file.open() as f:
        reader = csv.DictReader(f)
        original = list(reader)

    click.echo(f"read {len(original)} rows from {meta_file}")
    click.echo()

    passed = filter_file(meta_file, DEFAULT_FILTERS, output)

    click.echo("\nfilter report:")
    report(original, passed, "all filters")

    if sample and passed:
        click.echo("\nsample rows:")
        show_samples(passed, 8)


if __name__ == "__main__":
    main()
