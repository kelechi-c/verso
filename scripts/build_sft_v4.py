#!/usr/bin/env python3
"""Build data/verso-sft-v4: v3 real-only weighted recipe + 475 new punctuated 4-lang MulJam v2 chunks.

Preserves chorus repeats inside the new MulJam chunks (no global lyric dedupe!), keeps strict
song-disjointness against v3/valid, and uses symlinks/hardlinks so zero audio bytes are wasted.
"""

from __future__ import annotations

import json
import os
import pathlib as pl

import pandas as pd

COLUMNS = [
    "chunk_id", "source", "song_id", "artist", "title", "language",
    "audio_path", "chunk_start", "chunk_end", "duration_sec", "lyrics",
    "teacher_wer", "coverage", "verified_by", "is_instrumental",
]


def main() -> None:
    root = pl.Path("/home/tensor/Shared/code/ml/verso")
    v3_dir = root / "data/verso-sft-v3"
    new_mj_dir = root / "data/verso_muljam_4lang_v4"
    out_dir = root / "data/verso-sft-v4"
    out_train = out_dir / "train_weighted"
    out_valid = out_dir / "valid"
    (out_train / "audio").mkdir(parents=True, exist_ok=True)
    (out_valid / "audio").mkdir(parents=True, exist_ok=True)

    v3_train = pd.read_parquet(v3_dir / "train/chunks.parquet")
    v3_valid = pd.read_parquet(v3_dir / "valid/chunks.parquet")
    valid_songs = set(v3_valid["song_id"].astype(str))
    existing_ids = set(v3_train["chunk_id"].astype(str)) | set(v3_valid["chunk_id"].astype(str))

    # Materialize weighted v3 base (muljam 1x, music4all 3x, gtsinger_mix 0.5x, music4all_inst 1x)
    parts: list[pd.DataFrame] = []
    parts.append(v3_train[v3_train["source"] == "muljam"].copy())

    m4 = v3_train[v3_train["source"] == "music4all"].copy()
    for rep in range(3):
        c = m4.copy()
        c["chunk_id"] = c["chunk_id"].astype(str) + f"__w{rep}"
        parts.append(c)

    gts = v3_train[v3_train["source"] == "gtsinger_mix"].copy()
    gts_picked = []
    for _, grp in gts.groupby(["source", "language"]):
        n = max(1, int(round(len(grp) * 0.5)))
        gts_picked.append(grp.sample(n=min(n, len(grp)), random_state=42))
    parts.append(pd.concat(gts_picked, ignore_index=True))

    parts.append(v3_train[v3_train["source"] == "music4all_inst"].copy())

    # Copy/link v3 audio into train_weighted/audio & valid/audio (keeps tarball self-contained!)
    def _link_file(src: pl.Path, dst: pl.Path) -> None:
        if dst.exists():
            return
        try:
            os.link(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())

    base_df = pd.concat(parts, ignore_index=True)
    for ap in sorted(set(base_df["audio_path"].astype(str))):
        name = pl.Path(ap).name
        _link_file(v3_dir / "train" / ap, out_train / "audio" / name)
    for ap in sorted(set(v3_valid["audio_path"].astype(str))):
        name = pl.Path(ap).name
        _link_file(v3_dir / "valid" / ap, out_valid / "audio" / name)

    # Load brand-new chorus-preserving 4-lang MulJam v2 chunks (punctuated + clean WER <= 0.12)
    # NO global lyric dedupe! Only dedupe exact chunk_id and protect song-disjointness vs valid.
    new_rows: list[dict] = []
    skipped_valid = 0
    skipped_punct = 0
    skipped_dup = 0
    for line in (new_mj_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("verso_punct_ok", True):
            skipped_punct += 1
            continue
        if str(r["song_id"]) in valid_songs:
            skipped_valid += 1
            continue
        if str(r["chunk_id"]) in existing_ids:
            skipped_dup += 1
            continue
        src_ogg = new_mj_dir / r["audio_path"]
        if not src_ogg.exists():
            continue
        _link_file(src_ogg, out_train / "audio" / src_ogg.name)
        new_rows.append({
            "chunk_id": str(r["chunk_id"]),
            "source": "muljam_v4",
            "song_id": str(r["song_id"]),
            "artist": str(r.get("artist", "")),
            "title": str(r.get("title", "")),
            "language": str(r["language"]),
            "audio_path": f"audio/{src_ogg.name}",
            "chunk_start": float(r["chunk_start"]),
            "chunk_end": float(r["chunk_end"]),
            "duration_sec": float(r["duration_sec"]),
            "lyrics": str(r["lyrics"]),
            "teacher_wer": float(r["teacher_wer"]),
            "coverage": float(r.get("match", 1.0)),
            "verified_by": str(r.get("verified_by", "qwen3-asr-1.7b-mix")),
            "is_instrumental": False,
        })
        existing_ids.add(str(r["chunk_id"]))

    new_df = pd.DataFrame(new_rows)
    full_train = pd.concat([base_df[COLUMNS], new_df[COLUMNS]], ignore_index=True)

    # Double-check 0 missing audio & 0 song overlap with valid!
    miss_tr = sum(not (out_train / p).exists() for p in set(full_train["audio_path"].astype(str)))
    miss_va = sum(not (out_valid / p).exists() for p in set(v3_valid["audio_path"].astype(str)))
    overlap = len(set(full_train["song_id"].astype(str)) & valid_songs)
    assert miss_tr == 0 and miss_va == 0, f"missing audio tr={miss_tr} va={miss_va}"
    assert overlap == 0, f"song overlap with valid: {overlap}"

    full_train.to_parquet(out_train / "chunks.parquet", index=False)
    v3_valid[COLUMNS].to_parquet(out_valid / "chunks.parquet", index=False)

    stats = {
        "train_total": len(full_train),
        "valid_total": len(v3_valid),
        "new_muljam_v4_added": len(new_df),
        "skipped_punct": skipped_punct,
        "skipped_valid_overlap": skipped_valid,
        "skipped_dup_id": skipped_dup,
        "by_source": full_train["source"].value_counts().to_dict(),
        "by_language": full_train["language"].value_counts().to_dict(),
        "new_by_language": new_df["language"].value_counts().to_dict() if len(new_df) else {},
        "missing_audio": {"train": miss_tr, "valid": miss_va},
        "song_overlap_with_valid": overlap,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
