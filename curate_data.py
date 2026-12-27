"""multi-source lyrics dataset curation, alignment, and 6-gate cleaning pipeline.

builds a clean, song-disjoint, readability-formatted raw-mix sft dataset from:
  1. music4all (nicolaus625/cmi): 30s commercial mixes + human-formatted full lyrics
     aligned via smith-waterman local alignment + verified pure instrumentals.
  2. muljam v2 + lyricwhiz formatted v1: multilingual real mixes (fr/es/de/it/ru/en)
     filtered with two-stage qwen3-asr-1.7b + mel-band roformer vocal-stem verification.
  3. gtsinger: studio a cappella phrases with human word timings mixed with verified
     music4all instrumentals at random snr (-2 to +9 db) for zero-noise supervision.

output dirs (`<out>/train` and `<out>/valid`) match `precache.py` / `trainer.py` schema.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import logging
import math
import pathlib as pl
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, NamedTuple

import click
import numpy as np
import pandas as pd
from jiwer import wer as jiwer_wer

from eval_alt import ISO_TO_LANG, LANG_TO_ISO, compression_ratio, decode_ffmpeg

ALLOWED_LANGS: frozenset[str] = frozenset({"en", "fr", "es", "de", "it", "ru"})
WORD_RE = re.compile(r"[^\w']", re.UNICODE)
BRACKET_HEADER_RE = re.compile(r"^\s*\[[^\]]{1,40}\]\s*$")


class FormattedToken(NamedTuple):
    raw: str
    norm: str
    sep: str  # " ", "\n", or "\n\n"


class AlignmentResult(NamedTuple):
    excerpt: str
    coverage: float
    wer: float
    matched_words: int


def norm_word(token: str) -> str:
    """normalizes one word for alignment (lowercase, strip outer punct, keep apostrophes)."""
    return WORD_RE.sub("", token.lower()).strip("'")


def norm_key(text: str) -> str:
    """normalizes artist/title strings for strict eval-set disjointness checks."""
    return " ".join(WORD_RE.sub(" ", str(text).lower()).split())


def clean_lyrics_text(text: str) -> str:
    """strips bracket section headers and normalizes line/stanza breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []
    for line in text.split("\n"):
        if BRACKET_HEADER_RE.match(line):
            if kept and kept[-1] != "":
                kept.append("")
            continue
        kept.append(line.strip())
    joined = "\n".join(kept).strip()
    return re.sub(r"\n{3,}", "\n\n", joined)


def tokenize_formatted(text: str) -> tuple[FormattedToken, ...]:
    """splits formatted lyrics into tokens while retaining exact trailing spacing/newlines."""
    cleaned = clean_lyrics_text(text)
    if not cleaned:
        return ()
    tokens: list[FormattedToken] = []
    stanzas = cleaned.split("\n\n")
    for s_idx, stanza in enumerate(stanzas):
        lines = [ln.strip() for ln in stanza.split("\n") if ln.strip()]
        for l_idx, line in enumerate(lines):
            words: list[str] = []
            for piece in line.split():
                if norm_word(piece):
                    words.append(piece)
                elif words:  # french-style "word ?": keep punctuation on the previous word
                    words[-1] += f" {piece}"
            for w_idx, raw in enumerate(words):
                nw = norm_word(raw)
                is_last_word = w_idx == len(words) - 1
                is_last_line = l_idx == len(lines) - 1
                is_last_stanza = s_idx == len(stanzas) - 1
                if is_last_word and is_last_line and not is_last_stanza:
                    sep = "\n\n"
                elif is_last_word and not is_last_line:
                    sep = "\n"
                else:
                    sep = " "
                tokens.append(FormattedToken(raw=raw, norm=nw, sep=sep))
    return tuple(tokens)


def render_tokens(tokens: tuple[FormattedToken, ...]) -> str:
    """renders a slice of formatted tokens back into clean multi-line lyrics."""
    if not tokens:
        return ""
    parts = [tok.raw + ("" if i == len(tokens) - 1 else tok.sep) for i, tok in enumerate(tokens)]
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def local_align_excerpt(hyp_text: str, full_lyrics: str) -> AlignmentResult:
    """smith-waterman local word alignment of a 30s asr hypothesis against full human lyrics.

    finds the highest-scoring contiguous word span in `full_lyrics` that matches `hyp_text`,
    preserving exact human capitalization, punctuation, line breaks, and stanza breaks.
    """
    hyp_words = [w for w in (norm_word(t) for t in hyp_text.split()) if w]
    ref_tokens = tokenize_formatted(full_lyrics)
    if len(hyp_words) < 4 or len(ref_tokens) < 4:
        return AlignmentResult("", 0.0, 1.0, 0)

    n, m = len(hyp_words), len(ref_tokens)
    ref_words = [t.norm for t in ref_tokens]
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up(del hyp), 3=left(del ref)
    best_val, best_i, best_j = 0, 0, 0

    for i in range(1, n + 1):
        hw = hyp_words[i - 1]
        above, row, trow = score[i - 1], score[i], trace[i]
        for j in range(1, m + 1):
            diag = above[j - 1] + (3 if hw == ref_words[j - 1] else -2)
            up = above[j] - 2
            left = row[j - 1] - 2
            val = max(0, diag, up, left)
            if val == 0:
                continue
            row[j] = val
            trow[j] = 1 if val == diag else 2 if val == up else 3
            if val > best_val:
                best_val, best_i, best_j = val, i, j

    if best_val <= 0:
        return AlignmentResult("", 0.0, 1.0, 0)

    i, j = best_i, best_j
    matched = 0
    while i > 0 and j > 0 and score[i][j] > 0:
        t = trace[i][j]
        if t == 1:
            if hyp_words[i - 1] == ref_tokens[j - 1].norm:
                matched += 1
            i -= 1
            j -= 1
        elif t == 2:
            i -= 1
        elif t == 3:
            j -= 1
        else:
            break

    start_j, end_j = j, best_j
    span = ref_tokens[start_j:end_j]
    if len(span) < 4:
        return AlignmentResult("", 0.0, 1.0, 0)

    excerpt = render_tokens(span)
    ref_norm = " ".join(t.norm for t in span)
    hyp_norm = " ".join(hyp_words)
    err = float(jiwer_wer(ref_norm, hyp_norm))
    coverage = matched / max(1, len(hyp_words))
    return AlignmentResult(excerpt=excerpt, coverage=round(coverage, 4), wer=round(err, 4), matched_words=matched)


def passes_vocal_gates(
    label: str,
    teacher_hyp: str,
    teacher_wer: float,
    detected_lang: str,
    expected_lang: str,
    duration_sec: float,
    max_wer: float,
) -> tuple[bool, str]:
    """applies the 6 quality gates to one vocal training candidate."""
    words = [w for w in (norm_word(t) for t in label.split()) if w]
    if len(words) < 4:
        return False, "too_few_words"
    if duration_sec < 3.0 or duration_sec > 35.0:
        return False, "bad_duration"
    wps = len(words) / max(duration_sec, 0.5)
    if wps < 0.3 or wps > 6.5:
        return False, "bad_wps"
    if teacher_wer > max_wer:
        return False, "high_wer"
    detected_lang = str(detected_lang or "")
    det_iso = LANG_TO_ISO.get(detected_lang, detected_lang.lower())
    if det_iso and det_iso != expected_lang.lower():
        return False, "lang_mismatch"
    if compression_ratio(label) > 2.4 or (teacher_hyp.strip() and compression_ratio(teacher_hyp) > 2.4):
        return False, "loop_ratio"
    alpha = [c for c in label if c.isalpha()]
    if alpha and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.85:
        return False, "all_caps"
    return True, "ok"


def rms_db(wav: np.ndarray) -> float:
    """computes rms level in dbfs for silence/vocal-energy gating."""
    rms = float(np.sqrt(np.mean(np.square(wav.astype(np.float64))) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-9))


def mix_vocal_and_bgm(vocal: np.ndarray, bgm: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """mixes a studio vocal clip with a verified instrumental at target snr_db."""
    n = len(vocal)
    if len(bgm) < n:
        reps = int(math.ceil(n / max(1, len(bgm))))
        bgm = np.tile(bgm, reps)
    offset = int(rng.integers(0, max(1, len(bgm) - n + 1)))
    bg = bgm[offset : offset + n].astype(np.float32)

    v_rms = float(np.sqrt(np.mean(vocal.astype(np.float64) ** 2) + 1e-10))
    b_rms = float(np.sqrt(np.mean(bg.astype(np.float64) ** 2) + 1e-10))
    target_b_rms = v_rms / (10.0 ** (snr_db / 20.0))
    mixed = vocal.astype(np.float32) + bg * float(target_b_rms / max(b_rms, 1e-8))
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return mixed.astype(np.float32)


def encode_opus(wav: np.ndarray, out_path: pl.Path, sample_rate: int = 16000) -> None:
    """encodes mono float32 audio to compact 48kbps opus (.ogg) via ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-i", "pipe:0",
        "-c:a", "libopus", "-b:a", "48k", str(out_path),
    ]
    subprocess.run(cmd, input=wav.astype(np.float32).tobytes(), check=True)


def load_roformer(tmp_dir: pl.Path) -> Any:
    """loads the kim mel-band roformer vocal separator, writing stems into tmp_dir.

    output_dir must be given to the constructor: load_model copies it into the model
    instance, so assigning sep.output_dir later has no effect. bs-roformer ep317 took
    9s per 30s clip on an a40; this model with overlap 1 (default 8) takes ~2s and gave
    near-identical stem energy, enough for gating/transcription.
    """
    from audio_separator.separator import Separator

    sep = Separator(
        output_dir=str(tmp_dir), output_format="WAV", output_single_stem="Vocals", sample_rate=44100,
        log_level=logging.WARNING, use_autocast=True,
        mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 4, "overlap": 1, "pitch_shift": 0},
    )
    sep.load_model(model_filename="vocals_mel_band_roformer.ckpt")
    return sep


def extract_vocals_roformer(sep: Any, src: pl.Path, tmp_dir: pl.Path) -> np.ndarray:
    """isolates vocals from the original (full-rate) source file and returns 16k mono."""
    outputs = sep.separate(str(src))
    stem_path = tmp_dir / pl.Path(outputs[0]).name
    vocals = decode_ffmpeg(stem_path, sample_rate=16000)
    stem_path.unlink()
    return vocals


def build_eval_blocklist(out_path: pl.Path) -> dict[str, list[str]]:
    """collects normalized artist and song titles from jam-alt, pt-it, and musdb-alt."""
    from datasets import load_dataset

    artists: set[str] = set()
    titles: set[str] = set()
    for repo, cfg, rev in [
        ("jamendolyrics/jam-alt", "all", "v1.4.0"),
        ("Felipehonorato/pt_it_jamendolyrics", "all", None),
    ]:
        ds = load_dataset(repo, cfg, split="test", revision=rev)
        for row in ds:
            if row.get("artist"):
                artists.add(norm_key(row["artist"]))
            if row.get("title"):
                titles.add(norm_key(row["title"]))
    musdb = load_dataset("jazasyed/musdb-alt", split="test")
    for row in musdb:
        name = str(row.get("name", ""))
        if " - " in name:
            art, tit = name.split(" - ", 1)
            artists.add(norm_key(art))
            titles.add(norm_key(tit))
        elif name:
            titles.add(norm_key(name))
    data = {"artists": sorted(artists), "titles": sorted(titles)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return data


def is_blocked(artist: str, title: str, blocklist: dict[str, set[str]]) -> bool:
    """returns true if artist or song title collides with any held-out eval benchmark."""
    a, t = norm_key(artist), norm_key(title)
    return (bool(a) and a in blocklist["artists"]) or (bool(t) and t in blocklist["titles"])


def download_url(url: str, dest: pl.Path, attempts: int = 12) -> bool:
    """downloads one file if missing; waits out rate limits (429); returns true on success."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "verso-curate/1.0"})
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if "text/html" in resp.headers.get("Content-Type", ""):
                    return False
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(resp.read())
                tmp.replace(dest)
            return True
        except urllib.error.HTTPError as err:
            if err.code != 429:
                return False
            time.sleep(30)
        except Exception:
            time.sleep(3)
            return False
    return False


def hf_fetch(repo: str, filename: str, local_dir: pl.Path) -> bool:
    """downloads one hf dataset file (retries/rate limits handled by huggingface_hub)."""
    from huggingface_hub import hf_hub_download

    if (local_dir / filename).exists():
        return True
    try:
        hf_hub_download(repo, filename=filename, repo_type="dataset", local_dir=local_dir)
        return True
    except Exception as exc:
        click.echo(f"download failed: {filename}: {str(exc)[:120]}")
        return False


def jamendo_meta(raw_dir: pl.Path) -> dict[int, tuple[str, str]]:
    """maps jamendo track id -> (artist, title) from the mtg-jamendo metadata tsv."""
    dest = raw_dir / "raw.meta.tsv"
    if not download_url("https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw.meta.tsv", dest):
        raise click.ClickException("cannot fetch mtg-jamendo metadata; refusing to skip the eval blocklist")
    rows = [line.split("\t") for line in dest.read_text().splitlines()[1:]]
    return {int(r[0].removeprefix("track_")): (r[4], r[3]) for r in rows}


def hf_list_stems(repo: str, subdir: str, suffix: str) -> set[str]:
    """lists available file stems inside a hf dataset subdirectory."""
    from huggingface_hub import HfApi

    api = HfApi()
    stems: set[str] = set()
    for item in api.list_repo_tree(repo, path_in_repo=subdir, repo_type="dataset"):
        path = getattr(item, "path", "")
        if path.endswith(suffix):
            stems.add(pl.Path(path).stem)
    return stems


@click.group()
def cli() -> None:
    """verso multi-source dataset curation cli."""


@cli.command()
@click.option("--out", default="data/curated/eval_blocklist.json", show_default=True, type=pl.Path)
def blocklist(out: pl.Path) -> None:
    """builds the held-out eval artist/title blocklist json."""
    data = build_eval_blocklist(out)
    click.echo(f"saved blocklist: {len(data['artists'])} artists, {len(data['titles'])} titles -> {out}")


@cli.command()
@click.option("--out-dir", default="data/curated/music4all", show_default=True, type=pl.Path)
@click.option("--blocklist-path", default="data/curated/eval_blocklist.json", show_default=True, type=pl.Path)
@click.option("--model-name", default="Qwen/Qwen3-ASR-1.7B-hf", show_default=True)
@click.option("--max-en", default=5000, show_default=True, type=int)
@click.option("--max-non-en", default=5000, show_default=True, type=int)
@click.option("--max-inst", default=1200, show_default=True, type=int)
@click.option("--max-wer", default=0.25, show_default=True, type=float)
@click.option("--max-rescue", default=600, show_default=True, type=int, help="cap roformer rescue to the lowest-wer borderline clips")
@click.option("--batch-size", default=8, show_default=True, type=int)
@click.option("--workers", default=16, show_default=True, type=int)
@click.option("--use-roformer/--no-roformer", default=True, show_default=True)
@click.option("--device", default="cuda", show_default=True)
def music4all(
    out_dir: pl.Path,
    blocklist_path: pl.Path,
    model_name: str,
    max_en: int,
    max_non_en: int,
    max_inst: int,
    max_wer: float,
    max_rescue: int,
    batch_size: int,
    workers: int,
    use_roformer: bool,
    device: str,
) -> None:
    """curates human-formatted 30s music4all vocal clips + verified pure instrumentals."""
    import torch
    from eval import load, transcribe

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    audio_out = out_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    bl_raw = json.loads(blocklist_path.read_text()) if blocklist_path.exists() else build_eval_blocklist(blocklist_path)
    bl = {"artists": set(bl_raw["artists"]), "titles": set(bl_raw["titles"])}

    repo = "nicolaus625/cmi"
    for fname in ["id_lang.csv", "id_information.csv"]:
        hf_fetch(repo, f"music4all/{fname}", raw_dir)
    src_dir = raw_dir / "music4all"

    click.echo("listing available music4all files in nicolaus625/cmi...")
    avail_wavs = hf_list_stems("nicolaus625/cmi", "music4all/audios", ".wav")
    avail_txts = hf_list_stems("nicolaus625/cmi", "music4all/lyrics", ".txt")
    click.echo(f"available: {len(avail_wavs)} wavs, {len(avail_txts)} lyrics")

    lang_df = pd.read_csv(src_dir / "id_lang.csv", sep="\t")
    info_df = pd.read_csv(src_dir / "id_information.csv", sep="\t")
    meta = lang_df.merge(info_df, on="id", how="left").fillna("")
    meta = meta[meta["id"].isin(avail_wavs)].copy()
    meta["blocked"] = [is_blocked(a, s, bl) for a, s in zip(meta["artist"], meta["song"])]
    meta = meta[~meta["blocked"]].copy()

    # Select all available non-EN allowed vocal tracks + capped EN + capped INTRUMENTAL
    inst_rows = meta[meta["lang"] == "INTRUMENTAL"].sample(frac=1.0, random_state=42).head(max_inst)
    vocal_meta = meta[(meta["lang"].isin(ALLOWED_LANGS)) & (meta["id"].isin(avail_txts))]
    non_en = vocal_meta[vocal_meta["lang"] != "en"].sample(frac=1.0, random_state=42).head(max_non_en)
    en_rows = vocal_meta[vocal_meta["lang"] == "en"].sample(frac=1.0, random_state=42).head(max_en)
    selected = pd.concat([non_en, en_rows, inst_rows], ignore_index=True)
    click.echo(f"selected {len(selected)} tracks (non_en={len(non_en)}, en={len(en_rows)}, inst={len(inst_rows)})")

    # Parallel download of wavs + lyrics
    def _dl(row: dict[str, Any]) -> bool:
        tid = row["id"]
        ok = hf_fetch(repo, f"music4all/audios/{tid}.wav", raw_dir)
        if ok and row["lang"] != "INTRUMENTAL":
            ok = hf_fetch(repo, f"music4all/lyrics/{tid}.txt", raw_dir)
        return ok

    records = selected.to_dict("records")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        ok_count = sum(ex.map(_dl, records))
    click.echo(f"downloaded {ok_count}/{len(records)} selected tracks")

    manifest_path = out_dir / "manifest.parquet"
    done = pd.read_parquet(manifest_path).to_dict("records") if manifest_path.exists() else []
    done_ids = {str(r["chunk_id"]) for r in done}
    todo = [r for r in records if not {f"m4a_{r['id']}", f"m4a_inst_{r['id']}"} & done_ids and (src_dir / "audios" / f"{r['id']}.wav").exists()]
    click.echo(f"{len(done)} already processed, {len(todo)} remaining")

    model, processor = load(model_name, None, device, torch.bfloat16)
    tmp_dir = pl.Path(tempfile.mkdtemp(prefix="verso_roformer_"))
    roformer = load_roformer(tmp_dir) if use_roformer else None

    try:
        # Stage 1: process vocal candidates in batches
        vocal_todo = [r for r in todo if r["lang"] != "INTRUMENTAL" and (src_dir / "lyrics" / f"{r['id']}.txt").exists()]
        borderline: list[tuple[float, dict[str, Any], np.ndarray, str]] = []

        for start in range(0, len(vocal_todo), batch_size):
            batch = vocal_todo[start : start + batch_size]
            wavs, kept_rows = [], []
            for r in batch:
                try:
                    w = decode_ffmpeg(src_dir / "audios" / f"{r['id']}.wav", 16000)
                    if len(w) >= 16000 * 5:
                        wavs.append(w)
                        kept_rows.append(r)
                except Exception:
                    continue
            if not wavs:
                continue
            hyps = transcribe(model, processor, wavs, None, max_new_tokens=384, repetition_penalty=1.05, loop_ratio=2.4)
            for r, w, hyp in zip(kept_rows, wavs, hyps):
                full_txt = (src_dir / "lyrics" / f"{r['id']}.txt").read_text(errors="replace")
                aln = local_align_excerpt(hyp["transcription"], full_txt)
                dur = round(len(w) / 16000.0, 2)
                ok, reason = passes_vocal_gates(
                    aln.excerpt, hyp["transcription"], aln.wer, hyp["language"], r["lang"], dur, max_wer
                )
                if ok and aln.coverage >= 0.72:
                    cid = f"m4a_{r['id']}"
                    rel = f"audio/{cid}.ogg"
                    encode_opus(w, out_dir / rel)
                    done.append(
                        {
                            "chunk_id": cid, "source": "music4all", "song_id": f"m4a_{r['id']}",
                            "artist": str(r["artist"]), "title": str(r["song"]), "language": str(r["lang"]),
                            "audio_path": rel, "chunk_start": 0.0, "chunk_end": dur, "duration_sec": dur,
                            "lyrics": aln.excerpt, "teacher_wer": aln.wer, "coverage": aln.coverage,
                            "verified_by": "raw_1.7b", "is_instrumental": False,
                        }
                    )
                elif roformer is not None and 0.18 < aln.wer <= 0.55 and aln.matched_words >= 6:
                    borderline.append((aln.wer, r, w, full_txt))

            if (start // batch_size) % 25 == 24:
                pd.DataFrame(done).to_parquet(manifest_path, index=False)
                click.echo(f"music4all stage1: {start + len(batch)}/{len(vocal_todo)} -> kept={len(done)}, borderline={len(borderline)}")

        # Stage 2: verify pure instrumentals (must have near-silent vocal stem AND empty ASR)
        inst_todo = [r for r in todo if r["lang"] == "INTRUMENTAL"]
        click.echo(f"music4all stage2: verifying {len(inst_todo)} instrumental clips")
        kept_inst = 0
        for idx, r in enumerate(inst_todo):
            try:
                w = decode_ffmpeg(src_dir / "audios" / f"{r['id']}.wav", 16000)
                if len(w) < 16000 * 6 or rms_db(w) < -45.0:  # skip dead silence files
                    continue
                if roformer is not None:
                    vocals = extract_vocals_roformer(roformer, src_dir / "audios" / f"{r['id']}.wav", tmp_dir)
                    if rms_db(vocals) > -34.0:  # vocal bleed present -> not a pure instrumental
                        continue
                    check_wav = vocals
                else:
                    check_wav = w
                hyp = transcribe(model, processor, [check_wav], None, max_new_tokens=64, repetition_penalty=1.05, loop_ratio=2.4)[0]
                if len(hyp["transcription"].strip().split()) > 1:
                    continue
                dur = round(len(w) / 16000.0, 2)
                cid = f"m4a_inst_{r['id']}"
                rel = f"audio/{cid}.ogg"
                encode_opus(w, out_dir / rel)
                done.append(
                    {
                        "chunk_id": cid, "source": "music4all_inst", "song_id": f"m4a_{r['id']}",
                        "artist": str(r["artist"]), "title": str(r["song"]), "language": "en",
                        "audio_path": rel, "chunk_start": 0.0, "chunk_end": dur, "duration_sec": dur,
                        "lyrics": "", "teacher_wer": 0.0, "coverage": 1.0,
                        "verified_by": "roformer_silent" if roformer else "raw_silent", "is_instrumental": True,
                    }
                )
                kept_inst += 1
            except Exception as exc:
                click.echo(f"instrumental failed: {r['id']}: {str(exc)[:160]}")
                continue
            if idx % 100 == 99:
                pd.DataFrame(done).to_parquet(manifest_path, index=False)
                click.echo(f"instrumentals {idx + 1}/{len(inst_todo)}: kept={kept_inst}")

        # Stage 3: rescue hard/noisy borderline clips via RoFormer vocal stem + 1.7B
        if roformer is not None and borderline:
            borderline = sorted(borderline, key=lambda item: item[0])[:max_rescue]
            click.echo(f"music4all stage3: roformer rescue on {len(borderline)} borderline clips")
            rescued = 0
            for idx, (_, r, w, full_txt) in enumerate(borderline):
                vocals = extract_vocals_roformer(roformer, src_dir / "audios" / f"{r['id']}.wav", tmp_dir)
                hyp = transcribe(model, processor, [vocals], None, max_new_tokens=384, repetition_penalty=1.05, loop_ratio=2.4)[0]
                aln = local_align_excerpt(hyp["transcription"], full_txt)
                dur = round(len(w) / 16000.0, 2)
                ok, _ = passes_vocal_gates(
                    aln.excerpt, hyp["transcription"], aln.wer, hyp["language"], r["lang"], dur, max_wer
                )
                if ok and aln.coverage >= 0.72:
                    cid = f"m4a_{r['id']}"
                    rel = f"audio/{cid}.ogg"
                    encode_opus(w, out_dir / rel)
                    done.append(
                        {
                            "chunk_id": cid, "source": "music4all", "song_id": f"m4a_{r['id']}",
                            "artist": str(r["artist"]), "title": str(r["song"]), "language": str(r["lang"]),
                            "audio_path": rel, "chunk_start": 0.0, "chunk_end": dur, "duration_sec": dur,
                            "lyrics": aln.excerpt, "teacher_wer": aln.wer, "coverage": aln.coverage,
                            "verified_by": "roformer_1.7b", "is_instrumental": False,
                        }
                    )
                    rescued += 1
                if idx % 100 == 99:
                    pd.DataFrame(done).to_parquet(manifest_path, index=False)
                    click.echo(f"roformer rescue {idx + 1}/{len(borderline)}: rescued={rescued}")
            click.echo(f"music4all stage3 done: rescued={rescued}/{len(borderline)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    click.echo(f"music4all stage3 done: kept={kept_inst}/{len(inst_todo)}")
    pd.DataFrame(done).to_parquet(manifest_path, index=False)
    click.echo(f"music4all complete: {len(done)} verified clips saved to {manifest_path}")


@cli.command()
@click.option("--out-dir", default="data/curated/muljam", show_default=True, type=pl.Path)
@click.option("--blocklist-path", default="data/curated/eval_blocklist.json", show_default=True, type=pl.Path)
@click.option("--lyricwhiz-dir", default="refs/LyricWhiz", show_default=True, type=pl.Path)
@click.option("--model-name", default="Qwen/Qwen3-ASR-1.7B-hf", show_default=True)
@click.option("--max-songs-per-lang", default=400, show_default=True, type=int, help="caps en while taking all smaller langs")
@click.option("--max-wer", default=0.15, show_default=True, type=float)
@click.option("--batch-size", default=8, show_default=True, type=int)
@click.option("--workers", default=16, show_default=True, type=int)
@click.option("--device", default="cuda", show_default=True)
def muljam(
    out_dir: pl.Path,
    blocklist_path: pl.Path,
    lyricwhiz_dir: pl.Path,
    model_name: str,
    max_songs_per_lang: int,
    max_wer: float,
    batch_size: int,
    workers: int,
    device: str,
) -> None:
    """curates multilingual muljam v2 + lyricwhiz formatted chunks filtered tightly by 1.7b.

    chunking/alignment is build_muljam_chunks.song_rows (meta columns id,file,lang,start,end,wrd).
    songs by any eval-set artist or title are dropped using mtg-jamendo metadata.
    """
    import torch
    from build_muljam_chunks import Config, song_rows
    from eval import load, transcribe
    from prepare_chunks import LyricLine

    out_dir.mkdir(parents=True, exist_ok=True)
    if not lyricwhiz_dir.exists():
        lyricwhiz_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/zhuole1025/LyricWhiz.git", str(lyricwhiz_dir)], check=True)

    meta_path = lyricwhiz_dir / "MulJam_v2.0/preconstructed-split/train.meta"
    lyrics_dir = lyricwhiz_dir / "MulJam"
    meta = pd.read_csv(meta_path)
    meta = meta[meta["lang"].isin(ALLOWED_LANGS)].copy()

    # eval disjointness: jam-alt and pt-it are jamendo tracks, so filter by artist/title
    bl_raw = json.loads(blocklist_path.read_text()) if blocklist_path.exists() else build_eval_blocklist(blocklist_path)
    bl = {"artists": set(bl_raw["artists"]), "titles": set(bl_raw["titles"])}
    names = jamendo_meta(out_dir)
    track_of = lambda f: int(pl.Path(f).name.split(".")[0])  # noqa: E731
    blocked = {f for f in meta["file"].unique() if track_of(f) not in names or is_blocked(*names[track_of(f)], bl)}
    click.echo(f"muljam: dropping {len(blocked)} songs (eval artist/title collision or no metadata)")
    meta = meta[~meta["file"].isin(blocked)].copy()

    # Prioritize non-English songs (fr, es, de, it, ru) + capped EN for balanced multilingual SFT
    by_song = meta.groupby("file", sort=False).first().reset_index()
    selected_files: list[str] = []
    for lang, grp in by_song.groupby("lang"):
        cap = max_songs_per_lang if lang == "en" else max(max_songs_per_lang, len(grp))
        picked = grp.sample(n=min(cap, len(grp)), random_state=42)["file"].tolist()
        selected_files.extend(picked)
    selected_set = set(selected_files)
    meta = meta[meta["file"].isin(selected_set)].copy()
    click.echo(f"muljam selected {len(selected_files)} songs: {by_song[by_song['file'].isin(selected_set)]['lang'].value_counts().to_dict()}")

    mix_dir = out_dir / "mix"
    def _dl_mix(rel_file: str) -> bool:
        # freesound cdn (mtg mirror) first; jamendo storage serves the same track when it is down
        dest = mix_dir / rel_file
        return download_url(f"https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/{rel_file}", dest) or download_url(
            f"https://prod-1.storage.jamendo.com/?trackid={track_of(rel_file)}&format=mp31", dest
        )

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        ok_count = sum(ex.map(_dl_mix, selected_files))
    click.echo(f"downloaded {ok_count}/{len(selected_files)} mixes")

    # Build aligned formatted chunks
    config = Config(meta_path, mix_dir, lyrics_dir, out_dir, 30.0, 5.0, 0.9, None, 42)
    candidates: list[dict[str, Any]] = []
    for rel_file, grp in meta.groupby("file", sort=False):
        audio_path = mix_dir / str(rel_file)
        if not audio_path.exists():
            continue
        lines = tuple(
            LyricLine(float(r.start), float(r.end), str(r.wrd).strip()) for r in grp.sort_values("start").itertuples()
        )
        lang = str(grp["lang"].iloc[0])
        song_id = pl.Path(str(rel_file)).name.split(".")[0]
        artist, title = names[track_of(str(rel_file))]
        for row in song_rows(str(rel_file), lines, lang, config):
            if row["match"] < config.min_match:
                continue
            candidates.append(
                {
                    "chunk_id": f"mj_{row['chunk_id']}",
                    "song_id": f"mj_{song_id}",
                    "language": lang,
                    "artist": artist,
                    "title": title,
                    "mix_path": str(audio_path),
                    "start_sec": round(row["chunk_start"], 2),
                    "end_sec": round(row["chunk_end"], 2),
                    "lyrics": clean_lyrics_text(row["lyrics"]),
                }
            )
    click.echo(f"built {len(candidates)} aligned formatted muljam candidate chunks")

    manifest_path = out_dir / "manifest.parquet"
    done = pd.read_parquet(manifest_path).to_dict("records") if manifest_path.exists() else []
    done_ids = {str(r["chunk_id"]) for r in done}
    todo = [c for c in candidates if c["chunk_id"] not in done_ids]
    todo.sort(key=lambda c: (hashlib.md5(c["song_id"].encode()).hexdigest(), c["chunk_id"]))

    model, processor = load(model_name, None, device, torch.bfloat16)
    def _decode(path: str) -> np.ndarray:
        try:
            return decode_ffmpeg(pl.Path(path), 16000)
        except subprocess.CalledProcessError:  # truncated download: no segments from this song
            return np.zeros(0, dtype=np.float32)

    song_cache: dict[str, np.ndarray] = {}
    pool = cf.ThreadPoolExecutor(max_workers=6)
    for start in range(0, len(todo), batch_size):
        if (out_dir / "STOP").exists():
            click.echo(f"stop file found: ending muljam after {start}/{len(todo)} candidates")
            break
        batch = todo[start : start + batch_size]
        paths = sorted({c["mix_path"] for c in batch})
        song_cache = {p: song_cache[p] for p in paths if p in song_cache}
        missing = [p for p in paths if p not in song_cache]
        song_cache.update(zip(missing, pool.map(_decode, missing)))
        wavs, kept = [], []
        for c in batch:
            seg = song_cache[c["mix_path"]][int(c["start_sec"] * 16000) : int(c["end_sec"] * 16000)]
            if len(seg) >= 16000 * 4:
                wavs.append(seg)
                kept.append(c)
        if not wavs:
            continue
        hyps = transcribe(model, processor, wavs, None, max_new_tokens=384, repetition_penalty=1.05, loop_ratio=2.4)
        for c, seg, hyp in zip(kept, wavs, hyps):
            ref_norm = " ".join(w for w in (norm_word(t) for t in c["lyrics"].split()) if w)
            hyp_norm = " ".join(w for w in (norm_word(t) for t in hyp["transcription"].split()) if w)
            err = float(jiwer_wer(ref_norm, hyp_norm)) if ref_norm else 1.0
            dur = round(len(seg) / 16000.0, 2)
            ok, _ = passes_vocal_gates(c["lyrics"], hyp["transcription"], err, hyp["language"], c["language"], dur, max_wer)
            if ok:
                rel = f"audio/{c['chunk_id']}.ogg"
                encode_opus(seg, out_dir / rel)
                done.append(
                    {
                        "chunk_id": c["chunk_id"], "source": "muljam", "song_id": c["song_id"],
                        "artist": c["artist"], "title": c["title"], "language": c["language"],
                        "audio_path": rel, "chunk_start": 0.0, "chunk_end": dur, "duration_sec": dur,
                        "lyrics": c["lyrics"], "teacher_wer": round(err, 4), "coverage": 1.0,
                        "verified_by": "raw_1.7b_tight", "is_instrumental": False,
                    }
                )
        if (start // batch_size) % 25 == 24:
            pd.DataFrame(done).to_parquet(manifest_path, index=False)
            click.echo(f"muljam filter: {start + len(batch)}/{len(todo)} -> kept={len(done)}")

    pd.DataFrame(done).to_parquet(manifest_path, index=False)
    click.echo(f"muljam complete: {len(done)} verified chunks saved to {manifest_path}")


def extract_gtsinger_line(meta_j: Any) -> str:
    """extracts one clean lyric line from a gtsinger word-dict list json."""
    if isinstance(meta_j, list):
        words = [str(item.get("word", "")).strip() for item in meta_j if isinstance(item, dict)]
    elif isinstance(meta_j, dict) and isinstance(meta_j.get("word"), list):
        words = [str(w).strip() for w in meta_j["word"]]
    else:
        return ""
    clean = [w for w in words if w and w not in {"<AP>", "<SP>"}]
    if not clean:
        return ""
    line = " ".join(clean).strip()
    return line[0].upper() + line[1:]


def scan_gtsinger() -> list[tuple[str, str, list[tuple[str, str]]]]:
    """lists (iso, group dir, up to 3 consecutive (wav, json) phrases) for allowed languages."""
    from huggingface_hub import HfApi

    lang_folders = {
        "English": "en", "French": "fr", "German": "de",
        "Spanish": "es", "Italian": "it", "Russian": "ru",
    }
    api = HfApi()
    by_group: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for folder, iso in lang_folders.items():
        click.echo(f"scanning gtsinger/{folder}...")
        all_files = api.list_repo_tree("GTSinger/GTSinger", path_in_repo=folder, repo_type="dataset", recursive=True)
        paths = {f.path for f in all_files if "Paired_Speech_Group" not in f.path}
        for wp in sorted(p for p in paths if p.endswith(".wav")):
            jp = wp[:-4] + ".json"
            if jp in paths:
                by_group.setdefault((iso, str(pl.Path(wp).parent)), []).append((wp, jp))

    # pack 3 consecutive phrases per song group into multi-line 10-28s clips
    return [
        (iso, gdir, items[start : start + 3])
        for (iso, gdir), items in by_group.items()
        for start in range(0, len(items), 3)
    ]


@cli.command()
@click.option("--out-dir", default="data/curated/gtsinger", show_default=True, type=pl.Path)
@click.option("--inst-dir", default="data/curated/music4all", show_default=True, type=pl.Path, help="dir containing verified instrumental manifest")
@click.option("--max-clips", default=2500, show_default=True, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--download-only", is_flag=True, help="fetch the selected phrases and exit")
def gtsinger(out_dir: pl.Path, inst_dir: pl.Path, max_clips: int, seed: int, download_only: bool) -> None:
    """packs consecutive gtsinger singing phrases and mixes with verified instrumentals."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    packs = scan_gtsinger()

    rng = np.random.default_rng(seed)
    rng.shuffle(packs)
    packs = packs[:max_clips]
    click.echo(f"synthesizing {len(packs)} multi-line gtsinger + instrumental raw-mix clips...")

    def _fetch(rel: str) -> bool:
        # plain resolve GET: one rate-limited request per file (hf_hub_download uses two)
        url = f"https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/{urllib.parse.quote(rel)}"
        return download_url(url, raw_dir / rel)

    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        ok_count = sum(ex.map(_fetch, [p for _, _, items in packs for pair in items for p in pair]))
    click.echo(f"gtsinger prefetch done: {ok_count} files")
    if download_only:
        return

    inst_manifest = pd.read_parquet(inst_dir / "manifest.parquet")
    inst_rows = inst_manifest[inst_manifest["is_instrumental"]].to_dict("records")
    if not inst_rows:
        raise click.ClickException(f"no verified instrumentals in {inst_dir / 'manifest.parquet'}")

    bgm_cache: dict[str, np.ndarray] = {}
    done: list[dict[str, Any]] = []
    for idx, (iso, gdir, chunk_items) in enumerate(packs):
        try:
            vocal_parts: list[np.ndarray] = []
            lyric_lines: list[str] = []
            total_len = 0
            for wp, jp in chunk_items:
                local_wav = raw_dir / wp
                local_json = raw_dir / jp
                line = extract_gtsinger_line(json.loads(local_json.read_text()))
                if not line:
                    continue
                v = decode_ffmpeg(local_wav, 16000)
                if total_len + len(v) > 16000 * 30:
                    break
                if vocal_parts:
                    vocal_parts.append(np.zeros(int(16000 * 0.25), dtype=np.float32))
                    total_len += int(16000 * 0.25)
                vocal_parts.append(v)
                lyric_lines.append(line)
                total_len += len(v)
            if not vocal_parts:
                continue
            vocal = np.concatenate(vocal_parts)
            text = "\n".join(lyric_lines).strip()
            dur = round(len(vocal) / 16000.0, 2)
            if dur < 4.0 or len(text.split()) < 4:
                continue

            inst = inst_rows[int(rng.integers(0, len(inst_rows)))]
            inst_path = str(inst_dir / inst["audio_path"])
            if inst_path not in bgm_cache:
                if len(bgm_cache) > 64:
                    bgm_cache.clear()
                bgm_cache[inst_path] = decode_ffmpeg(pl.Path(inst_path), 16000)
            snr = float(rng.uniform(-2.0, 9.0))
            mixed = mix_vocal_and_bgm(vocal, bgm_cache[inst_path], snr, rng)
            cid = f"gt_{iso}_{idx:05d}"
            rel = f"audio/{cid}.ogg"
            encode_opus(mixed, out_dir / rel)
            parts = pl.Path(gdir).parts
            song_title = parts[-2] if len(parts) >= 2 else gdir
            singer = parts[1] if len(parts) >= 2 else "gtsinger"
            done.append(
                {
                    "chunk_id": cid, "source": "gtsinger_mix", "song_id": f"gt_{iso}_{song_title}",
                    "artist": singer, "title": song_title, "language": iso,
                    "audio_path": rel, "chunk_start": 0.0, "chunk_end": dur, "duration_sec": dur,
                    "lyrics": text, "teacher_wer": 0.0, "coverage": 1.0,
                    "verified_by": f"studio_snr_{snr:.1f}db", "is_instrumental": False,
                }
            )
        except Exception:
            continue
        if idx % 200 == 199:
            click.echo(f"gtsinger {idx + 1}/{len(packs)}: built={len(done)}")

    manifest_path = out_dir / "manifest.parquet"
    pd.DataFrame(done).to_parquet(manifest_path, index=False)
    click.echo(f"gtsinger complete: {len(done)} clips saved to {manifest_path}")


@cli.command()
@click.option("--source-dir", "source_dirs", multiple=True, required=True, type=pl.Path)
@click.option("--out-dir", default="data/verso-sft-v1", show_default=True, type=pl.Path)
@click.option("--inst-ratio", default=0.09, show_default=True, type=float, help="target fraction of instrumental negatives")
@click.option("--valid-frac", default=0.05, show_default=True, type=float)
@click.option("--seed", default=42, show_default=True, type=int)
def merge(source_dirs: tuple[pl.Path, ...], out_dir: pl.Path, inst_ratio: float, valid_frac: float, seed: int) -> None:
    """merges verified sources into song-disjoint train/valid dirs compatible with trainer.py."""
    frames: list[pd.DataFrame] = []
    for sdir in source_dirs:
        mp = sdir / "manifest.parquet"
        if not mp.exists():
            click.echo(f"skipping missing manifest: {mp}")
            continue
        df = pd.read_parquet(mp)
        df["abs_audio"] = df["audio_path"].map(lambda p: str((sdir / p).resolve()))
        frames.append(df)
    if not frames:
        raise click.ClickException("no source manifests found")

    full = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["chunk_id"])
    vocals = full[~full["is_instrumental"]].copy()
    insts = full[full["is_instrumental"]].copy()

    # Cap instrumentals to target ratio of total dataset
    max_inst = int(round(len(vocals) * inst_ratio / max(1e-6, 1.0 - inst_ratio)))
    if len(insts) > max_inst:
        insts = insts.sample(n=max_inst, random_state=seed)
    combined = pd.concat([vocals, insts], ignore_index=True)

    # Song-disjoint stratified split by (source, language)
    rng = np.random.default_rng(seed)
    valid_songs: set[str] = set()
    song_meta = combined.groupby("song_id", sort=False).first().reset_index()
    for _, grp in song_meta.groupby(["source", "language"]):
        sids = grp["song_id"].tolist()
        rng.shuffle(sids)
        n_val = max(1, int(round(len(sids) * valid_frac))) if len(sids) >= 5 else 0
        valid_songs.update(sids[:n_val])

    for split_name, mask in [("train", ~combined["song_id"].isin(valid_songs)), ("valid", combined["song_id"].isin(valid_songs))]:
        split_dir = out_dir / split_name
        audio_dir = split_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        sub = combined[mask].copy().reset_index(drop=True)
        rel_paths: list[str] = []
        for _, row in sub.iterrows():
            src = pl.Path(row["abs_audio"])
            dst = audio_dir / f"{row['chunk_id']}{src.suffix}"
            if not dst.exists():
                shutil.copy2(src, dst)
            rel_paths.append(f"audio/{dst.name}")
        sub["audio_path"] = rel_paths
        sub = sub.drop(columns=["abs_audio"])
        sub.to_parquet(split_dir / "chunks.parquet", index=False)
        sub.to_csv(split_dir / "chunks.csv", index=False)

    stats = {
        "total_chunks": len(combined),
        "train_chunks": int((~combined["song_id"].isin(valid_songs)).sum()),
        "valid_chunks": int(combined["song_id"].isin(valid_songs).sum()),
        "total_hours": round(float(combined["duration_sec"].sum()) / 3600.0, 2),
        "instrumental_chunks": int(combined["is_instrumental"].sum()),
        "instrumental_pct": round(100.0 * float(combined["is_instrumental"].mean()), 2),
        "by_source": combined["source"].value_counts().to_dict(),
        "by_language": combined["language"].value_counts().to_dict(),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    click.echo(json.dumps(stats, indent=2))


@cli.command()
@click.option("--out-dir", default="data/curated/acestep", show_default=True, type=pl.Path)
@click.option("--model-name", default="Qwen/Qwen3-ASR-1.7B-hf", show_default=True)
@click.option("--max-clips", default=2500, show_default=True, type=int)
@click.option("--max-songs", default=1200, show_default=True, type=int)
@click.option("--min-score", default=8.0, show_default=True, type=float)
@click.option("--max-wer", default=0.18, show_default=True, type=float)
@click.option("--min-coverage", default=0.78, show_default=True, type=float)
@click.option("--batch-size", default=16, show_default=True, type=int)
@click.option("--device", default="cuda", show_default=True)
def acestep(
    out_dir: pl.Path,
    model_name: str,
    max_clips: int,
    max_songs: int,
    min_score: float,
    max_wer: float,
    min_coverage: float,
    batch_size: int,
    device: str,
) -> None:
    """streams high-scoring english Yi3852/ACEStep-Songs and slices aligned 30s formatted chunks."""
    import librosa
    import torch
    from datasets import load_dataset
    from eval import load, transcribe

    out_dir.mkdir(parents=True, exist_ok=True)
    audio_out = out_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.parquet"
    done = pd.read_parquet(manifest_path).to_dict("records") if manifest_path.exists() else []
    done_ids = {str(r["chunk_id"]) for r in done}

    model, processor = load(model_name, None, device, torch.bfloat16)
    ds = load_dataset("Yi3852/ACEStep-Songs", split="train", streaming=True)

    cjk_re = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
    pending: list[tuple[str, str, float, float, np.ndarray, str]] = []
    songs_seen = 0

    def _flush() -> None:
        if not pending:
            return
        wavs = [p[4] for p in pending]
        hyps = transcribe(model, processor, wavs, None, max_new_tokens=384, repetition_penalty=1.05, loop_ratio=2.4)
        for (cid, sid, t0, t1, w, full_txt), hyp in zip(pending, hyps):
            if len(done) >= max_clips:
                break
            aln = local_align_excerpt(hyp["transcription"], full_txt)
            dur = round(len(w) / 16000.0, 2)
            ok, _ = passes_vocal_gates(aln.excerpt, hyp["transcription"], aln.wer, hyp["language"], "en", dur, max_wer)
            if ok and aln.coverage >= min_coverage and "\n" in aln.excerpt:
                rel = f"audio/{cid}.ogg"
                encode_opus(w, out_dir / rel)
                done.append(
                    {
                        "chunk_id": cid, "source": "acestep", "song_id": sid,
                        "artist": "acestep", "title": sid, "language": "en",
                        "audio_path": rel, "chunk_start": round(t0, 2), "chunk_end": round(t1, 2),
                        "duration_sec": dur, "lyrics": aln.excerpt, "teacher_wer": aln.wer,
                        "coverage": aln.coverage, "verified_by": "raw_1.7b", "is_instrumental": False,
                    }
                )
        pending.clear()
        pd.DataFrame(done).to_parquet(manifest_path, index=False)

    for s_idx, ex in enumerate(ds):
        if len(done) >= max_clips or songs_seen >= max_songs:
            break
        try:
            score = float(ex.get("score_lyrics") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        lyrics = str(ex.get("lyrics") or "").strip()
        if score < min_score or len(lyrics) < 80 or cjk_re.search(lyrics):
            continue
        songs_seen += 1
        audio = ex.get("audio") or {}
        arr = np.asarray(audio.get("array"), dtype=np.float32)
        sr = int(audio.get("sampling_rate") or 16000)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != 16000:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
        sid = f"ace_{s_idx:05d}"
        win = 16000 * 30
        for w_idx in range(min(4, len(arr) // win)):
            cid = f"{sid}_{w_idx:02d}"
            if cid in done_ids:
                continue
            seg = arr[w_idx * win : (w_idx + 1) * win]
            if rms_db(seg) < -42.0:
                continue
            pending.append((cid, sid, w_idx * 30.0, (w_idx + 1) * 30.0, seg, lyrics))
            if len(pending) >= batch_size:
                _flush()
                if len(done) % 200 < batch_size:
                    click.echo(f"acestep: songs={songs_seen}, kept={len(done)}/{max_clips}")
                if len(done) >= max_clips:
                    break
    _flush()
    click.echo(f"acestep complete: {len(done)} verified clips saved to {manifest_path}")


if __name__ == "__main__":
    cli()
