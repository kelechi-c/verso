"""Render a minimal, SF Pro 1080p side-by-side comparison video for Verso.

Reads out/showcase_transcripts.json + samples/*.mp3, renders crisp dark cards
with Pillow (using SF Pro Display Regular/Bold), and encodes a Twitter/X-ready
H.264/AAC MP4 with ffmpeg, including a live progress bar per clip.
"""

from __future__ import annotations

import json
import pathlib as pl
import subprocess
import tempfile
import textwrap

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 30

FONT_REG = "/home/tensor/.local/share/fonts/sf/SF-Pro-Display-Regular.otf"
FONT_BOLD = "/home/tensor/.local/share/fonts/sf/SF-Pro-Display-Bold.otf"

BG = (11, 11, 13)
CARD_BG = (20, 20, 24)
CARD_BG_VERSO = (22, 23, 27)
BORDER = (46, 46, 54)
BORDER_VERSO = (72, 74, 86)
TEXT_PRI = (245, 245, 247)
TEXT_SEC = (160, 160, 170)
TEXT_MUTED = (110, 110, 120)
ACCENT = (52, 211, 153)  # calm emerald dot for Verso

# Preferred showcase segments: (filename, target_start_sec, duration_sec)
CLIPS = [
    ("bad_guy.mp3", 0.0, 30.0),
    ("ma_meilleure_ennemie.mp3", 30.0, 30.0),
    ("despecha.mp3", 0.0, 30.0),
    ("get_lucky.mp3", 30.0, 30.0),
    ("time_hans_zimmer.mp3", 60.0, 25.0),
]


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Wrap preserving explicit newlines."""
    if not text.strip():
        return []
    out: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            out.append("")
            continue
        words = para.split()
        cur = words[0]
        for w in words[1:]:
            cand = f"{cur} {w}"
            if draw.textlength(cand, font=font) <= max_width:
                cur = cand
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


def _draw_rounded_rect(draw: ImageDraw.ImageDraw, box, radius: int, fill, outline, width: int = 1) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _format_window_label(start: float, dur: float) -> str:
    def _mmss(s: float) -> str:
        m, sec = divmod(int(round(s)), 60)
        return f"{m}:{sec:02d}"

    return f"{_mmss(start)} – {_mmss(start + dur)}"


def render_intro_card(out_path: pl.Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(FONT_BOLD, 96)
    f_sub = _font(FONT_REG, 36)
    f_meta = _font(FONT_REG, 24)

    title = "verso"
    sub = "Formatted lyrics transcription on Qwen3-ASR-1.7B"
    meta = "LoRA r=16  ·  37 MB adapter  ·  EN / FR / DE / ES / Instrumental"

    tw = draw.textlength(title, font=f_title)
    sw = draw.textlength(sub, font=f_sub)
    mw = draw.textlength(meta, font=f_meta)

    draw.text(((W - tw) / 2, 395), title, font=f_title, fill=TEXT_PRI)
    draw.text(((W - sw) / 2, 520), sub, font=f_sub, fill=TEXT_SEC)
    draw.text(((W - mw) / 2, 595), meta, font=f_meta, fill=TEXT_MUTED)

    img.save(out_path)


def render_comparison_card(
    title: str,
    artist: str,
    lang: str,
    win_label: str,
    base_text: str,
    verso_text: str,
    base_lang: str,
    verso_lang: str,
    is_instrumental: bool,
    out_path: pl.Path,
) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    margin_x = 96
    top_y = 76
    card_top = 200
    card_bottom = 960
    gap = 40
    card_w = (W - 2 * margin_x - gap) // 2

    # Header
    f_title = _font(FONT_BOLD, 48)
    f_artist = _font(FONT_REG, 28)
    f_pill = _font(FONT_BOLD, 20)
    f_time = _font(FONT_REG, 24)
    f_card_lbl = _font(FONT_BOLD, 24)
    f_body_base = _font(FONT_REG, 28)
    f_body_verso = _font(FONT_REG, 28)
    f_empty = _font(FONT_REG, 28)

    draw.text((margin_x, top_y), title, font=f_title, fill=TEXT_PRI)
    title_w = draw.textlength(title, font=f_title)
    draw.text((margin_x + title_w + 22, top_y + 16), f"— {artist}", font=f_artist, fill=TEXT_SEC)

    # Right header: lang pill + window timestamp
    pill_w = max(68, int(draw.textlength(lang, font=f_pill)) + 28)
    pill_x2 = W - margin_x
    pill_x1 = pill_x2 - pill_w
    _draw_rounded_rect(draw, (pill_x1, top_y + 12, pill_x2, top_y + 50), 19, (30, 30, 36), BORDER, 1)
    pw = draw.textlength(lang, font=f_pill)
    draw.text((pill_x1 + (pill_w - pw) / 2, top_y + 19), lang, font=f_pill, fill=TEXT_PRI)

    tl_w = draw.textlength(win_label, font=f_time)
    draw.text((pill_x1 - tl_w - 24, top_y + 18), win_label, font=f_time, fill=TEXT_MUTED)

    # Cards
    left_x1, left_x2 = margin_x, margin_x + card_w
    right_x1, right_x2 = left_x2 + gap, W - margin_x

    _draw_rounded_rect(draw, (left_x1, card_top, left_x2, card_bottom), 24, CARD_BG, BORDER, 1)
    _draw_rounded_rect(draw, (right_x1, card_top, right_x2, card_bottom), 24, CARD_BG_VERSO, BORDER_VERSO, 1)

    # Card labels + detected lang + divider
    pad_x = 44
    f_det = _font(FONT_REG, 19)
    draw.text((left_x1 + pad_x, card_top + 34), "Qwen3-ASR-1.7B (0-shot)", font=f_card_lbl, fill=TEXT_SEC)
    if base_lang:
        bl = f"lang: {base_lang}"
        draw.text((left_x2 - pad_x - draw.textlength(bl, font=f_det), card_top + 38), bl, font=f_det, fill=TEXT_MUTED)
    draw.line((left_x1 + pad_x, card_top + 82, left_x2 - pad_x, card_top + 82), fill=BORDER, width=1)

    draw.ellipse((right_x1 + pad_x, card_top + 43, right_x1 + pad_x + 12, card_top + 55), fill=ACCENT)
    draw.text((right_x1 + pad_x + 24, card_top + 34), "Verso", font=f_card_lbl, fill=TEXT_PRI)
    if verso_lang:
        vl = f"lang: {verso_lang}"
        draw.text((right_x2 - pad_x - draw.textlength(vl, font=f_det), card_top + 38), vl, font=f_det, fill=ACCENT)
    draw.line((right_x1 + pad_x, card_top + 82, right_x2 - pad_x, card_top + 82), fill=BORDER_VERSO, width=1)

    text_max_w = card_w - 2 * pad_x
    text_top = card_top + 114
    max_lines = 16
    line_h = 39

    def _draw_body(x1: int, text: str, font: ImageFont.FreeTypeFont, color, is_verso: bool) -> None:
        cleaned = text.strip()
        if not cleaned:
            msg = "[ no lyrics — silence / instrumental ]" if is_instrumental else "[ empty output ]"
            draw.text((x1 + pad_x, text_top + 220), msg, font=f_empty, fill=ACCENT if is_verso and is_instrumental else TEXT_MUTED)
            return
        lines = _wrap_lines(draw, cleaned, font, text_max_w)
        # Auto-shrink slightly if long window
        cur_font = font
        cur_lh = line_h
        if len(lines) > max_lines:
            cur_font = _font(FONT_REG, 23)
            cur_lh = 32
            lines = _wrap_lines(draw, cleaned, cur_font, text_max_w)
        if len(lines) > 19:
            lines = lines[:18] + ["…"]
        y = text_top
        for ln in lines:
            if not ln:
                y += cur_lh // 2
                continue
            draw.text((x1 + pad_x, y), ln, font=cur_font, fill=color)
            y += cur_lh

    _draw_body(left_x1, base_text, f_body_base, TEXT_SEC, is_verso=False)
    _draw_body(right_x1, verso_text, f_body_verso, TEXT_PRI, is_verso=True)

    # Progress bar track background (animated fill added by ffmpeg)
    draw.rounded_rectangle((margin_x, 1006, W - margin_x, 1012), radius=3, fill=(36, 36, 42))

    # Minimal footer
    f_foot = _font(FONT_REG, 19)
    draw.text((margin_x, 1028), "github.com/kelechi-c/verso   ·   tensorkelechi/verso-lyrics-qwen3-asr-1.7b", font=f_foot, fill=TEXT_MUTED)

    img.save(out_path)


def build_video(data_path: pl.Path, out_mp4: pl.Path) -> None:
    tracks = {d["file"]: d for d in json.loads(data_path.read_text())}
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = pl.Path(tmp)
        segments: list[pl.Path] = []

        # 1. Intro (3.0s, silent)
        intro_png = tdir / "intro.png"
        intro_mp4 = tdir / "seg_00_intro.mp4"
        render_intro_card(intro_png)
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-loop", "1", "-t", "3.0", "-i", str(intro_png),
                "-f", "lavfi", "-t", "3.0", "-i", "anullsrc=r=44100:cl=stereo",
                "-vf", "fade=t=in:st=0:d=0.4,fade=t=out:st=2.6:d=0.4,format=yuv420p",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", str(FPS),
                "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(intro_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        segments.append(intro_mp4)

        # 2. Per-song comparison clips
        margin_x = 96
        bar_w = W - 2 * margin_x
        for idx, (fname, start_s, dur_s) in enumerate(CLIPS, start=1):
            track = tracks.get(fname)
            audio_path = pl.Path("samples") / fname
            if not track or not audio_path.exists():
                print(f"skipping {fname} (missing transcript or audio)")
                continue

            # Find matching 30s window
            win = min(track["windows"], key=lambda w: abs(w["start"] - start_s))
            actual_start = float(win["start"])
            actual_dur = min(dur_s, max(5.0, float(win["end"]) - actual_start))

            png = tdir / f"card_{idx:02d}.png"
            seg_mp4 = tdir / f"seg_{idx:02d}.mp4"
            render_comparison_card(
                title=track["title"],
                artist=track["artist"],
                lang=track["lang"],
                win_label=_format_window_label(actual_start, actual_dur),
                base_text=win.get("base_text", ""),
                verso_text=win.get("verso_text", ""),
                base_lang=win.get("base_lang", ""),
                verso_lang=win.get("verso_lang", ""),
                is_instrumental=(track["lang"] == "INST"),
                out_path=png,
            )

            # Animated progress bar overlay via ffmpeg drawbox + audio fades
            fade_out_st = max(0.5, actual_dur - 0.5)
            vf = (
                f"drawbox=x={margin_x}:y=1006:w='min({bar_w},{bar_w}*t/{actual_dur:.2f})':h=6:"
                f"color=0xF5F5F7@0.85:t=fill,"
                f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_st:.2f}:d=0.4,format=yuv420p"
            )
            af = f"afade=t=in:st=0:d=0.35,afade=t=out:st={fade_out_st:.2f}:d=0.4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-loop", "1", "-t", f"{actual_dur:.2f}", "-i", str(png),
                    "-ss", f"{actual_start:.2f}", "-t", f"{actual_dur:.2f}", "-i", str(audio_path),
                    "-vf", vf, "-af", af,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", str(FPS),
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                    "-shortest",
                    str(seg_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            segments.append(seg_mp4)
            print(f"rendered {fname} [{actual_start:.0f}s–{actual_start+actual_dur:.0f}s]")

        # 3. Concatenate all segments
        concat_txt = tdir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{s}'" for s in segments) + "\n")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c", "copy", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"saved {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_video(pl.Path("out/showcase_transcripts.json"), pl.Path("out/verso_showcase.mp4"))
