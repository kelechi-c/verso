"""build data/verso-sft-v3: strict high-purity subset from the real v1+v2 pools.

the script unions data/verso-sft-v1 and data/verso-sft-v2 (dedup by chunk_id), drops the
synthetic acestep source, applies strict label/formatting gates per source, dedupes exact
lyric repeats, caps chunks per song, runs an audio-quality pass (loudness/clipping/edges),
caps instrumentals to a target ratio, and writes a fresh song-disjoint stratified split
plus a machine-readable selection report. schema matches trainer.py's chunks.parquet.
"""

from __future__ import annotations

import json
import math
import pathlib as pl
import re
import shutil
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import click
import numpy as np
import pandas as pd
import soundfile as sf

from polish_dataset import polish_text

CHUNK_COLUMNS = [
    "chunk_id", "source", "song_id", "artist", "title", "language",
    "audio_path", "chunk_start", "chunk_end", "duration_sec", "lyrics",
    "teacher_wer", "coverage", "verified_by", "is_instrumental",
]
WEIRD_RE = re.compile(r"[\[\]{}<>]")
SNR_RE = re.compile(r"studio_snr_([-0-9.]+)db")


def norm_lyrics(text: str) -> str:
    """normalizes text for exact lyric dedupe (case/punctuation/whitespace-insensitive)."""
    s = unicodedata.normalize("NFKC", text).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_pool(v1_dir: pl.Path, v2_dir: pl.Path) -> pd.DataFrame:
    """loads both splits of both dataset versions; returns one deduped row per chunk_id."""
    frames: list[pd.DataFrame] = []
    for root in (v1_dir, v2_dir):
        for split in ("train", "valid"):
            df = pd.read_parquet(root / split / "chunks.parquet")
            df["_abs_audio"] = [
                str((root / split / str(p)).resolve()) for p in df["audio_path"]
            ]
            df["_version"] = root.name
            df["_src_split"] = split
            frames.append(df)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("_version")
        .drop_duplicates("chunk_id")
        .reset_index(drop=True)
    )


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """adds word/formatting features and applies whitespace/casing hygiene polish."""
    out = df.copy()
    out["_ly"] = out["lyrics"].fillna("").astype(str)
    out["_ly"] = [
        polish_text(t, str(lang), str(src), bool(inst))
        for t, lang, src, inst in zip(
            out["_ly"], out["language"], out["source"], out["is_instrumental"]
        )
    ]
    out["_words"] = out["_ly"].str.split().str.len()
    out["_wps"] = out["_words"] / out["duration_sec"].clip(lower=0.5)
    out["_punc"] = out["_ly"].str.contains(r"[.,!?;:]", regex=True)
    out["_nl"] = out["_ly"].str.contains("\n")
    out["_sect"] = out["_ly"].str.contains("\n\n")
    out["_paren"] = out["_ly"].str.contains(r"\([^)]*\)", regex=True)
    alpha = out["_ly"].str.count(r"[A-Za-z]")
    upper = out["_ly"].str.count(r"[A-Z]")
    out["_cap_frac"] = (upper / alpha.clip(lower=1)).fillna(0.0)
    out["_snr"] = out["verified_by"].astype(str).str.extract(SNR_RE)[0].astype(float)
    return out


def common_vocal_mask(df: pd.DataFrame) -> pd.Series:
    """quality gates shared by every vocal source."""
    return (
        (df["_words"] >= 8)
        & (df["duration_sec"].between(8.0, 30.5))
        & (df["_wps"].between(0.4, 5.0))
        & df["_nl"]
        & df["_ly"].ne("")
        & (df["_cap_frac"] <= 0.85)
        & ~df["_ly"].str.contains(WEIRD_RE)
    )


def audio_qc_row(row: pd.Series) -> dict[str, Any]:
    """decodes one ogg and returns loudness, clipping, edge-silence and duration checks."""
    path = str(row["_abs_audio"])
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        dur = len(x) / sr
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
        peak = float(np.max(np.abs(x)) + 1e-9)
        clip = float(np.mean(np.abs(x) >= 0.999))
        nz = np.flatnonzero(np.abs(x) >= 0.003)
        lead = float(nz[0] / sr) if len(nz) else dur
        trail = float((len(x) - 1 - nz[-1]) / sr) if len(nz) else dur
        return {
            "_true_dur": dur,
            "_rms_db": 20.0 * math.log10(max(rms, 1e-9)),
            "_peak_db": 20.0 * math.log10(max(peak, 1e-9)),
            "_clip_frac": clip,
            "_lead_sil": lead,
            "_trail_sil": trail,
            "_decode_ok": True,
        }
    except Exception:
        return {
            "_true_dur": np.nan, "_rms_db": np.nan, "_peak_db": np.nan,
            "_clip_frac": np.nan, "_lead_sil": np.nan, "_trail_sil": np.nan,
            "_decode_ok": False,
        }


def add_audio_qc(df: pd.DataFrame, workers: int) -> pd.DataFrame:
    """runs audio qc in parallel over selected rows and merges the metrics."""
    rows = [row for _, row in df.iterrows()]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        metrics = list(ex.map(audio_qc_row, rows))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(metrics)], axis=1)


def audio_qc_mask(df: pd.DataFrame, max_clip_frac: float, min_rms_db: float, max_edge_sil: float) -> pd.Series:
    """keeps decodable clips with matching duration, safe loudness, low clipping, and no long dead edges."""
    return (
        df["_decode_ok"]
        & (df["_true_dur"] - df["duration_sec"]).abs().le(0.35)
        & df["_rms_db"].ge(min_rms_db)
        & df["_clip_frac"].le(max_clip_frac)
        & df["_lead_sil"].le(max_edge_sil)
        & df["_trail_sil"].le(max_edge_sil)
    )


@click.command()
@click.option("--v1-dir", default="data/verso-sft-v1", show_default=True, type=pl.Path)
@click.option("--v2-dir", default="data/verso-sft-v2", show_default=True, type=pl.Path)
@click.option("--out-dir", default="data/verso-sft-v3", show_default=True, type=pl.Path)
@click.option("--m4-max-wer", default=0.15, show_default=True, type=float)
@click.option("--m4-min-coverage", default=0.85, show_default=True, type=float)
@click.option("--muljam-max-wer", default=0.10, show_default=True, type=float)
@click.option("--muljam-song-cap", default=6, show_default=True, type=int)
@click.option("--gtsinger-min-snr", default=1.0, show_default=True, type=float)
@click.option("--gtsinger-lyric-cap", default=2, show_default=True, type=int)
@click.option("--gtsinger-song-cap", default=6, show_default=True, type=int)
@click.option("--max-clip-frac", default=0.005, show_default=True, type=float)
@click.option("--min-rms-db", default=-36.0, show_default=True, type=float)
@click.option("--max-edge-sil", default=2.0, show_default=True, type=float)
@click.option("--inst-ratio", default=0.09, show_default=True, type=float)
@click.option("--valid-frac", default=0.08, show_default=True, type=float)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--workers", default=8, show_default=True, type=int)
def main(
    v1_dir: pl.Path, v2_dir: pl.Path, out_dir: pl.Path, m4_max_wer: float,
    m4_min_coverage: float, muljam_max_wer: float, muljam_song_cap: int,
    gtsinger_min_snr: float, gtsinger_lyric_cap: int, gtsinger_song_cap: int,
    max_clip_frac: float, min_rms_db: float, max_edge_sil: float,
    inst_ratio: float, valid_frac: float, seed: int, workers: int,
) -> None:
    """builds the filtered v3 dataset and writes its selection report."""
    if out_dir.exists():
        raise click.ClickException(f"output dir already exists: {out_dir}")
    pool = add_text_features(load_pool(v1_dir, v2_dir))
    report: dict[str, Any] = {
        "inputs": {"v1": str(v1_dir), "v2": str(v2_dir), "unique_pool": int(len(pool))},
        "criteria": {
            "shared_vocal": {
                "words_min": 8, "duration_sec": [8.0, 30.5], "wps": [0.4, 5.0],
                "newline_required": True, "cap_frac_max": 0.85,
            },
            "music4all": {"teacher_wer_max": m4_max_wer, "coverage_min": m4_min_coverage},
            "muljam": {"teacher_wer_max": muljam_max_wer, "punct_required": True, "song_cap": muljam_song_cap},
            "gtsinger_mix": {
                "min_snr_db": gtsinger_min_snr, "lyric_cap": gtsinger_lyric_cap,
                "song_cap": gtsinger_song_cap, "sort": "snr desc",
            },
            "audio_qc": {
                "max_duration_mismatch_s": 0.35, "min_rms_db": min_rms_db,
                "max_clip_frac": max_clip_frac, "max_edge_silence_s": max_edge_sil,
            },
            "instrumental_ratio": inst_ratio, "valid_frac": valid_frac, "seed": seed,
        },
        "rejected": {},
        "selected": {},
    }

    real = pool[pool["source"] != "acestep"].copy()
    report["rejected"]["acestep_synthetic"] = int((pool["source"] == "acestep").sum())
    vocals = real[~real["is_instrumental"]].copy()
    insts = real[real["is_instrumental"]].copy()
    report["inputs"]["real_pool"] = int(len(real))

    # shared gates
    mask = common_vocal_mask(vocals)
    report["rejected"]["vocal_shared_gates"] = int((~mask).sum())
    vocals = vocals[mask].copy()

    # source gates
    m4 = vocals[
        (vocals["source"] == "music4all")
        & (vocals["teacher_wer"] <= m4_max_wer)
        & (vocals["coverage"] >= m4_min_coverage)
    ].copy()
    report["rejected"]["music4all_label_gate"] = int((vocals["source"] == "music4all").sum() - len(m4))

    mj = vocals[
        (vocals["source"] == "muljam")
        & (vocals["teacher_wer"] <= muljam_max_wer)
        & vocals["_punc"]
    ].copy()
    report["rejected"]["muljam_label_format_gate"] = int((vocals["source"] == "muljam").sum() - len(mj))
    mj["_lyn"] = mj["_ly"].map(norm_lyrics)
    mj = mj.sort_values(["teacher_wer", "coverage"], ascending=[True, False])
    mj = mj.drop_duplicates(["language", "_lyn"])
    mj = mj.groupby("song_id", sort=False).head(muljam_song_cap)

    gt = vocals[
        (vocals["source"] == "gtsinger_mix")
        & vocals["_snr"].ge(gtsinger_min_snr)
    ].copy()
    report["rejected"]["gtsinger_snr_gate"] = int((vocals["source"] == "gtsinger_mix").sum() - len(gt))
    gt["_lyn"] = gt["_ly"].map(norm_lyrics)
    gt = gt.sort_values("_snr", ascending=False)
    gt = gt.groupby(["language", "_lyn"], sort=False).head(gtsinger_lyric_cap)
    gt = gt.groupby("song_id", sort=False).head(gtsinger_song_cap)

    selected_vocals = pd.concat([m4, mj, gt], ignore_index=True)
    selected_vocals = add_audio_qc(selected_vocals, workers)
    qc_ok = audio_qc_mask(selected_vocals, max_clip_frac, min_rms_db, max_edge_sil)
    report["rejected"]["vocal_audio_qc"] = int((~qc_ok).sum())
    selected_vocals = selected_vocals[qc_ok].copy()
    n_before_inst = len(selected_vocals)
    report["selected"]["vocals_before_inst_cap"] = int(n_before_inst)

    # instrumentals: audio-check and keep the cleanest top slice to hit target ratio
    insts = add_audio_qc(insts, workers)
    inst_ok = audio_qc_mask(insts, max_clip_frac, min_rms_db, max_edge_sil)
    report["rejected"]["instrumental_audio_qc"] = int((~inst_ok).sum())
    insts = insts[inst_ok].copy()
    max_inst = int(round(n_before_inst * inst_ratio / max(1e-6, 1.0 - inst_ratio)))
    if len(insts) > max_inst:
        insts["_qc_rank"] = insts["_clip_frac"] * 1e6 + (insts["_lead_sil"] + insts["_trail_sil"])
        insts = insts.sort_values(["_qc_rank", "_rms_db"], ascending=[True, False]).head(max_inst)

    combined = pd.concat([selected_vocals, insts], ignore_index=True)
    combined["_ly"] = combined["_ly"].fillna("")

    # fresh song-disjoint stratified split (source x language)
    rng = np.random.default_rng(seed)
    valid_songs: set[str] = set()
    song_meta = combined.groupby("song_id", sort=False).first().reset_index()
    for _, grp in song_meta.groupby(["source", "language"]):
        sids = grp["song_id"].tolist()
        rng.shuffle(sids)
        n_val = max(1, int(round(len(sids) * valid_frac))) if len(sids) >= 5 else 0
        valid_songs.update(sids[:n_val])

    combined["_split"] = np.where(combined["song_id"].isin(valid_songs), "valid", "train")
    out_dir.mkdir(parents=True)
    split_rows: dict[str, int] = {}
    for split_name in ("train", "valid"):
        split_dir = out_dir / split_name
        audio_dir = split_dir / "audio"
        audio_dir.mkdir(parents=True)
        sub = combined[combined["_split"] == split_name].reset_index(drop=True)
        rel_paths: list[str] = []
        for _, row in sub.iterrows():
            src = pl.Path(row["_abs_audio"])
            dst = audio_dir / f"{row['chunk_id']}{src.suffix}"
            shutil.copy2(src, dst)
            rel_paths.append(f"audio/{dst.name}")
        sub["lyrics"] = sub["_ly"]
        sub["audio_path"] = rel_paths
        sub[CHUNK_COLUMNS].to_parquet(split_dir / "chunks.parquet", index=False)
        sub[CHUNK_COLUMNS].to_csv(split_dir / "chunks.csv", index=False)
        split_rows[split_name] = int(len(sub))

    train_df = combined[combined["_split"] == "train"]
    valid_df = combined[combined["_split"] == "valid"]
    report["selected"].update({
        "total": int(len(combined)), "train": split_rows["train"], "valid": split_rows["valid"],
        "hours": round(float(combined["duration_sec"].sum()) / 3600.0, 2),
        "instrumentals": int(combined["is_instrumental"].sum()),
        "instrumental_pct": round(100.0 * float(combined["is_instrumental"].mean()), 2),
        "by_source": combined["source"].value_counts().to_dict(),
        "by_language": combined["language"].value_counts().to_dict(),
        "source_x_language": combined.groupby(["source", "language"]).size().unstack(fill_value=0).to_dict(),
        "song_disjoint_overlap": int(len(set(train_df["song_id"]) & set(valid_df["song_id"]))),
        "quality": {
            src: {
                "n": int(len(g)),
                "teacher_wer_median": round(float(g["teacher_wer"].median()), 4),
                "teacher_wer_p90": round(float(g["teacher_wer"].quantile(0.9)), 4),
                "coverage_median": round(float(g["coverage"].median()), 4),
                "snr_median_db": round(float(g["_snr"].median()), 2) if g["_snr"].notna().any() else None,
                "rms_median_db": round(float(g["_rms_db"].median()), 2),
                "clip_max": round(float(g["_clip_frac"].max()), 6),
                "has_newline_pct": round(100.0 * float(g["_nl"].mean()), 1) if not g["is_instrumental"].all() else None,
                "has_punct_pct": round(100.0 * float(g["_punc"].mean()), 1) if not g["is_instrumental"].all() else None,
                "has_stanza_pct": round(100.0 * float(g["_sect"].mean()), 1) if not g["is_instrumental"].all() else None,
            }
            for src, g in combined.groupby("source")
        },
    })
    (out_dir / "dataset_stats.json").write_text(json.dumps(report, indent=2))
    click.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
