"""readability-aware lyrics transcription eval on jam-alt (and pt/it jamendolyrics).

evaluates raw music audio -> formatted lyrics using the official `alt-eval` toolkit
(wer, case-sensitive wer, line/section/punctuation/parentheses f1) plus diagnostics
that catch lyrics-asr failure modes: repetition loops, insertion inflation, and
hallucinations on real instrumental gaps.

modes:
  - song:    full-song transcription (native single-pass if --window-sec 0, or windowed)
  - chunks:  line-packed <=30s chunks built on the fly from jam-alt line timings
  - silence: lyric-free instrumental gaps (>=8s with safety margin) -> empty target

offline rescoring:
  pass --from-parquet <path> to recompute alt-eval metrics and markdown report on cpu.
"""

from __future__ import annotations

import json
import math
import pathlib as pl
import subprocess
import zlib
from typing import Any, Literal, NamedTuple

import click
import numpy as np
import pandas as pd


Mode = Literal["song", "chunks", "silence"]
DatasetKey = Literal["jam-alt", "pt-it"]

DATASETS: dict[DatasetKey, tuple[str, str, str | None]] = {
    "jam-alt": ("jamendolyrics/jam-alt", "all", "v1.4.0"),
    "pt-it": ("Felipehonorato/pt_it_jamendolyrics", "all", None),
}

ISO_TO_LANG: dict[str, str] = {
    "en": "English", "fr": "French", "es": "Spanish",
    "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
}
LANG_TO_ISO: dict[str, str] = {v: k for k, v in ISO_TO_LANG.items()}


class LyricLine(NamedTuple):
    start: float
    end: float
    text: str


class EvalItem(NamedTuple):
    """one immutable evaluation example (full song, line-packed chunk, or instrumental gap)."""

    item_id: str
    song_name: str
    language: str
    start_sec: float
    end_sec: float
    ref: str


def compression_ratio(text: str) -> float:
    """raw bytes / zlib bytes; normal lyrics sit near 1.3, repetition loops exceed 2.4."""
    raw = text.encode()
    return len(raw) / max(1, len(zlib.compress(raw)))


def clean_float(value: Any, scale: float = 1.0) -> float | None:
    """converts a metric scalar to rounded float, returning none for nan/inf."""
    if value is None:
        return None
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num * scale, 2)


def as_lines(raw_lines: list[dict[str, Any]]) -> tuple[LyricLine, ...]:
    """normalizes dataset line dicts into immutable timestamp records."""
    return tuple(
        LyricLine(float(ln["start"]), float(ln["end"]), str(ln["text"]))
        for ln in raw_lines
    )


def pack_lines(lines: tuple[LyricLine, ...], chunk_sec: float) -> tuple[tuple[int, ...], ...]:
    """greedily groups consecutive line indices into spans no longer than chunk_sec."""
    groups: list[list[int]] = []
    for i, ln in enumerate(lines):
        if ln.end - ln.start > chunk_sec:
            groups.append([])
        elif groups and groups[-1] and ln.end - lines[groups[-1][0]].start <= chunk_sec:
            groups[-1].append(i)
        else:
            groups.append([i])
    return tuple(tuple(g) for g in groups if g)


def join_alt_lines(lines: tuple[LyricLine, ...]) -> str:
    """joins timed lines, preserving native \\n and \\n\\n endings when present."""
    if any(line.text.endswith("\n") for line in lines):
        return "".join(line.text for line in lines).strip()
    return "\n".join(line.text.strip() for line in lines if line.text.strip()).strip()


def extract_silence_windows(
    lines: tuple[LyricLine, ...],
    total_sec: float,
    min_gap_sec: float = 8.0,
    margin_sec: float = 1.5,
    max_window_sec: float = 25.0,
) -> tuple[tuple[float, float], ...]:
    """finds lyric-free instrumental spans padded away from adjacent sung lines."""
    if not lines:
        return ()
    ordered = tuple(sorted(lines, key=lambda ln: ln.start))
    boundaries: list[tuple[float, float]] = [(0.0, ordered[0].start)]
    for prev, nxt in zip(ordered, ordered[1:]):
        boundaries.append((prev.end, nxt.start))
    boundaries.append((ordered[-1].end, total_sec))

    spans: list[tuple[float, float]] = []
    for raw_start, raw_end in boundaries:
        start = raw_start + (margin_sec if raw_start > 0.0 else 0.0)
        end = raw_end - (margin_sec if raw_end < total_sec else 0.0)
        if end - start >= min_gap_sec:
            spans.append((round(start, 2), round(min(end, start + max_window_sec), 2)))
    return tuple(spans)


def build_items(
    song_name: str,
    language: str,
    full_text: str,
    raw_lines: list[dict[str, Any]],
    total_sec: float,
    mode: Mode,
    chunk_sec: float,
) -> tuple[EvalItem, ...]:
    """maps one dataset song row into song, line-packed chunk, or silence eval items."""
    if mode == "song":
        return (EvalItem(song_name, song_name, language, 0.0, round(total_sec, 2), full_text.strip()),)
    lines = as_lines(raw_lines)
    if mode == "chunks":
        items = []
        for idx, group in enumerate(pack_lines(lines, chunk_sec)):
            sel = tuple(lines[i] for i in group)
            items.append(
                EvalItem(
                    item_id=f"{song_name}__{idx:03d}",
                    song_name=song_name,
                    language=language,
                    start_sec=round(sel[0].start, 2),
                    end_sec=round(sel[-1].end, 2),
                    ref=join_alt_lines(sel),
                )
            )
        return tuple(items)
    spans = extract_silence_windows(lines, total_sec)
    return tuple(
        EvalItem(f"{song_name}__sil_{idx:02d}", song_name, language, s, e, "")
        for idx, (s, e) in enumerate(spans)
    )


def score_vocal_group(frame: pd.DataFrame, loop_ratio: float) -> dict[str, Any]:
    """computes official alt-eval readability metrics + error diagnostics on one subset."""
    from alt_eval import compute_metrics

    refs = frame["ref"].fillna("").astype(str).tolist()
    hyps = frame["hyp"].fillna("").astype(str).tolist()
    langs = frame["language"].fillna("en").astype(str).tolist()

    raw = compute_metrics(refs, hyps, languages=langs, include_other=True)
    ref_words = max(1, int(raw["hits"] + raw["substitutions"] + raw["deletions"]))
    ratios = [compression_ratio(h) if h.strip() else 0.0 for h in hyps]
    blanks = sum(1 for h in hyps if not h.strip())
    loops = sum(1 for r in ratios if loop_ratio > 0 and r > loop_ratio)

    detected_ok = [
        LANG_TO_ISO.get(str(d), str(d).lower()) == str(l).lower()
        for d, l in zip(frame["detected"].fillna(""), langs)
        if str(d)
    ]
    return {
        "n": len(frame),
        "wer": clean_float(raw["WER"], 100.0),
        "wer_case": clean_float(raw["WER_case"], 100.0),
        "er_case": clean_float(raw["ER_case"], 100.0),
        "sub_rate": clean_float(raw["substitutions"] / ref_words, 100.0),
        "del_rate": clean_float(raw["deletions"] / ref_words, 100.0),
        "ins_rate": clean_float(raw["insertions"] / ref_words, 100.0),
        "f1_line": clean_float(raw.get("F1_line"), 100.0),
        "f1_punc": clean_float(raw.get("F1_punc"), 100.0),
        "f1_sect": clean_float(raw.get("F1_sect"), 100.0),
        "f1_pare": clean_float(raw.get("F1_pare"), 100.0),
        "loop_rate": clean_float(loops / max(1, len(frame)), 100.0),
        "blank_rate": clean_float(blanks / max(1, len(frame)), 100.0),
        "lang_acc": clean_float(sum(detected_ok) / len(detected_ok), 100.0) if detected_ok else None,
        "avg_lines_ref": clean_float(np.mean([r.count("\n") + 1 for r in refs if r.strip()]) if refs else 0.0),
        "avg_lines_hyp": clean_float(np.mean([h.count("\n") + 1 if h.strip() else 0 for h in hyps]) if hyps else 0.0),
    }


def score_silence_group(frame: pd.DataFrame) -> dict[str, Any]:
    """measures hallucination rate and leaked words on guaranteed lyric-free audio."""
    hyps = [str(h).strip() for h in frame["hyp"].fillna("")]
    word_counts = [len(h.split()) for h in hyps]
    hallucinated = sum(1 for c in word_counts if c > 0)
    return {
        "n": len(frame),
        "hallucination_rate": clean_float(hallucinated / max(1, len(frame)), 100.0),
        "avg_words_per_clip": clean_float(float(np.mean(word_counts)) if word_counts else 0.0),
        "max_words": max(word_counts, default=0),
        "total_hallucinated_words": int(sum(word_counts)),
    }


def score_frame(frame: pd.DataFrame, mode: Mode, loop_ratio: float) -> dict[str, Any]:
    """scores overall and per-language metrics for vocal or silence evaluation frames."""
    if mode == "silence":
        overall = score_silence_group(frame)
        per_lang = {
            str(lang): score_silence_group(group)
            for lang, group in sorted(frame.groupby("language"), key=lambda kv: str(kv[0]))
        }
        return {**overall, "per_language": per_lang}

    vocal = frame[frame["ref"].fillna("").astype(str).str.strip() != ""].copy()
    overall = score_vocal_group(vocal, loop_ratio)
    per_lang = {
        str(lang): score_vocal_group(group, loop_ratio)
        for lang, group in sorted(vocal.groupby("language"), key=lambda kv: str(kv[0]))
    }
    return {**overall, "per_language": per_lang}


def worst_examples(frame: pd.DataFrame, mode: Mode, top_k: int = 5) -> list[dict[str, Any]]:
    """returns the top_k worst predictions for rapid qualitative error analysis."""
    from alt_eval import compute_metrics

    scored: list[tuple[float, dict[str, Any]]] = []
    for _, row in frame.iterrows():
        hyp = str(row.get("hyp") or "")
        ref = str(row.get("ref") or "")
        lang = str(row.get("language") or "en")
        if mode == "silence":
            badness = float(len(hyp.split()))
        else:
            if not ref.strip():
                continue
            badness = float(compute_metrics([ref], [hyp], languages=[lang], include_other=False)["WER"]) * 100.0
        scored.append(
            (
                badness,
                {
                    "item_id": str(row.get("item_id", "")),
                    "language": lang,
                    "score": round(badness, 2),
                    "ref_head": ref[:160].replace("\n", " / "),
                    "hyp_head": hyp[:160].replace("\n", " / "),
                },
            )
        )
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def fmt(val: Any) -> str:
    """formats optional metric values for compact markdown tables."""
    return "—" if val is None else f"{val:.2f}"


def render_markdown(summary: dict[str, Any], worst: list[dict[str, Any]]) -> str:
    """renders a compact markdown summary table + worst examples for logs and articles."""
    mode = summary["mode"]
    lines = [
        f"# alt-eval report ({summary['dataset']} / {mode})",
        "",
        f"- model: `{summary.get('model')}` | adapter: `{summary.get('adapter')}`",
        f"- decoding: `window_sec={summary.get('window_sec')}`, `rp={summary.get('repetition_penalty')}`, `loop_ratio={summary.get('loop_ratio')}`, `force_lang={summary.get('force_language')}`",
        "",
    ]
    if mode == "silence":
        lines.append("| split | n | hall_rate% | avg_words | max_words |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for name, m in [("overall", summary), *summary["per_language"].items()]:
            lines.append(f"| {name} | {m['n']} | {fmt(m['hallucination_rate'])} | {fmt(m['avg_words_per_clip'])} | {m['max_words']} |")
    else:
        lines.append("| split | n | WER↓ | WER'↓ | Sub | Del | Ins | F1_line↑ | F1_punc↑ | F1_sect↑ | F1_pare↑ | loop% |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, m in [("overall", summary), *summary["per_language"].items()]:
            lines.append(
                f"| {name} | {m['n']} | {fmt(m['wer'])} | {fmt(m['wer_case'])} | "
                f"{fmt(m['sub_rate'])} | {fmt(m['del_rate'])} | {fmt(m['ins_rate'])} | "
                f"{fmt(m['f1_line'])} | {fmt(m['f1_punc'])} | {fmt(m['f1_sect'])} | {fmt(m['f1_pare'])} | {fmt(m['loop_rate'])} |"
            )

    if worst:
        lines += ["", "## worst examples", ""]
        for ex in worst:
            lines.append(f"- `{ex['item_id']}` ({ex['language']}, score={ex['score']}):")
            if ex["ref_head"]:
                lines.append(f"  - ref: `{ex['ref_head']}`")
            lines.append(f"  - hyp: `{ex['hyp_head']}`")
    return "\n".join(lines) + "\n"


def decode_ffmpeg(src: pl.Path | bytes, sample_rate: int = 16000) -> np.ndarray:
    """decodes an audio file path or raw encoded bytes via ffmpeg to mono float32."""
    is_bytes = isinstance(src, (bytes, bytearray))
    cmd = [
        "ffmpeg", "-v", "error", "-i", "pipe:0" if is_bytes else str(src),
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ]
    out = subprocess.check_output(cmd, input=bytes(src) if is_bytes else None)
    return np.frombuffer(out, dtype=np.float32).copy()


def load_song_audio(audio_entry: dict[str, Any], sample_rate: int = 16000) -> np.ndarray:
    """decodes a hf audio dict (bytes, local path, or array) to mono float32."""
    raw_bytes = audio_entry.get("bytes")
    if raw_bytes:
        return decode_ffmpeg(raw_bytes, sample_rate)
    path = audio_entry.get("path")
    if path and pl.Path(path).exists():
        return decode_ffmpeg(pl.Path(path), sample_rate)
    arr = audio_entry.get("array")
    if arr is not None:
        return np.asarray(arr, dtype=np.float32)
    raise ValueError("audio entry has neither bytes, existing path, nor decoded array")


def transcribe_audio(
    model: Any,
    processor: Any,
    wav: np.ndarray,
    language: str | None,
    window_sec: float,
    max_new_tokens: int,
    repetition_penalty: float,
    loop_ratio: float,
    sample_rate: int = 16000,
) -> tuple[str, str]:
    """transcribes one audio clip either natively (window_sec <= 0) or in fixed windows."""
    from eval import transcribe

    lang_arg = [language] if language else None
    ratio_arg = loop_ratio if loop_ratio > 0 else None
    if window_sec <= 0 or len(wav) <= int(window_sec * sample_rate):
        out = transcribe(model, processor, [wav], lang_arg, max_new_tokens, repetition_penalty, ratio_arg)[0]
        return str(out.get("language", "")), str(out.get("transcription", "")).strip()

    step = int(window_sec * sample_rate)
    parts: list[str] = []
    detected = ""
    for start in range(0, len(wav), step):
        seg = wav[start : start + step]
        if len(seg) < sample_rate // 2:
            continue
        out = transcribe(model, processor, [seg], lang_arg, max_new_tokens, repetition_penalty, ratio_arg)[0]
        detected = detected or str(out.get("language", ""))
        text = str(out.get("transcription", "")).strip()
        if text:
            parts.append(text)
    return detected, "\n".join(parts).strip()


@click.command()
@click.option("--dataset", "dataset_key", default="jam-alt", type=click.Choice(["jam-alt", "pt-it"]), show_default=True)
@click.option("--mode", default="song", type=click.Choice(["song", "chunks", "silence"]), show_default=True)
@click.option("--model-name", default="Qwen/Qwen3-ASR-1.7B-hf", show_default=True)
@click.option("--adapter", default=None, type=click.Path(path_type=pl.Path), help="peft adapter dir")
@click.option("--out", required=True, type=click.Path(path_type=pl.Path), help="output parquet path (.json and .md written beside it)")
@click.option("--from-parquet", default=None, type=click.Path(exists=True, path_type=pl.Path), help="rescore an existing predictions parquet on cpu")
@click.option("--window-sec", default=30.0, show_default=True, help="window seconds for song mode (0 = native full-song pass)")
@click.option("--chunk-sec", default=30.0, show_default=True, help="max chunk duration for chunks mode")
@click.option("--max-new-tokens", default=None, type=int, help="token cap (default: 1536 if native full-song, else 512)")
@click.option("--repetition-penalty", default=1.05, show_default=True)
@click.option("--loop-ratio", default=2.4, show_default=True, help="zlib ratio threshold for loop guard (0 = off)")
@click.option("--force-language/--detect-language", default=False, show_default=True)
@click.option("--limit", default=None, type=int, help="limit number of songs (for fast smoke checks)")
@click.option("--subset-file", default=None, type=click.Path(exists=True, path_type=pl.Path), help="json list of song names to evaluate/rescore")
@click.option("--device", default="cuda", show_default=True)
def main(
    dataset_key: DatasetKey,
    mode: Mode,
    model_name: str,
    adapter: pl.Path | None,
    out: pl.Path,
    from_parquet: pl.Path | None,
    window_sec: float,
    chunk_sec: float,
    max_new_tokens: int | None,
    repetition_penalty: float,
    loop_ratio: float,
    force_language: bool,
    limit: int | None,
    subset_file: pl.Path | None,
    device: str,
) -> None:
    """runs or rescores readability-aware alt-eval on jam-alt (song, chunks, or silence)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    token_cap = max_new_tokens or (1536 if mode == "song" and window_sec <= 0 else 512)
    subset_songs = set(json.loads(subset_file.read_text())) if subset_file else None

    if from_parquet is not None:
        frame = pd.read_parquet(from_parquet)
        if subset_songs is not None:
            before = len(frame)
            frame = frame[frame["song_name"].astype(str).isin(subset_songs)].reset_index(drop=True)
            click.echo(f"subset `{subset_file}`: {len(frame)}/{before} rows across {frame['song_name'].nunique()} songs")
        click.echo(f"rescoring {len(frame)} rows from {from_parquet}")
    else:
        import torch
        from datasets import Audio, load_dataset
        from eval import load

        repo, config, revision = DATASETS[dataset_key]
        click.echo(f"loading {repo} (config={config}, revision={revision})")
        ds = load_dataset(repo, config, split="test", revision=revision).cast_column("audio", Audio(decode=False))
        if subset_songs is not None:
            ds = ds.filter(lambda row: str(row["name"]) in subset_songs)
            click.echo(f"subset `{subset_file}`: {len(ds)} songs")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))

        done = pd.read_parquet(out).to_dict("records") if out.exists() else []
        done_ids = {str(r["item_id"]) for r in done}
        model, processor = load(model_name, adapter, device, torch.bfloat16)

        for song_idx, row in enumerate(ds):
            wav = load_song_audio(row["audio"], sample_rate=16000)
            total_sec = len(wav) / 16000.0
            items = build_items(
                song_name=str(row["name"]),
                language=str(row["language"]),
                full_text=str(row["text"]),
                raw_lines=list(row["lines"]),
                total_sec=total_sec,
                mode=mode,
                chunk_sec=chunk_sec,
            )
            pending = [it for it in items if it.item_id not in done_ids]
            for it in pending:
                seg = wav[int(it.start_sec * 16000) : int(it.end_sec * 16000)]
                lang_name = ISO_TO_LANG.get(it.language) if force_language else None
                seg_window = window_sec if mode == "song" else 0.0
                detected, hyp = transcribe_audio(
                    model, processor, seg, lang_name, seg_window, token_cap, repetition_penalty, loop_ratio
                )
                done.append(
                    {
                        "item_id": it.item_id,
                        "song_name": it.song_name,
                        "language": it.language,
                        "detected": detected,
                        "start_sec": it.start_sec,
                        "end_sec": it.end_sec,
                        "duration_sec": round(it.end_sec - it.start_sec, 2),
                        "ref": it.ref,
                        "hyp": hyp,
                        "compression_ratio": round(compression_ratio(hyp), 3) if hyp else 0.0,
                    }
                )
                done_ids.add(it.item_id)
            pd.DataFrame(done).to_parquet(out, index=False)
            click.echo(f"song {song_idx + 1}/{len(ds)}: {row['name']} ({len(done)} items total)")
        frame = pd.DataFrame(done)

    metrics = score_frame(frame, mode, loop_ratio)
    summary: dict[str, Any] = {
        **metrics,
        "dataset": dataset_key,
        "mode": mode,
        "model": model_name,
        "adapter": str(adapter) if adapter else None,
        "window_sec": window_sec,
        "max_new_tokens": token_cap,
        "repetition_penalty": repetition_penalty,
        "loop_ratio": loop_ratio,
        "force_language": force_language,
    }
    worst = worst_examples(frame, mode)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    out.with_suffix(".md").write_text(render_markdown(summary, worst))
    click.echo(render_markdown(summary, worst))


if __name__ == "__main__":
    main()
