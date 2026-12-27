"""Render a minimal, SF Pro 1080p 3-column comparison video for Verso.

Columns: Qwen3-ASR-1.7B (0-shot) | Verso | Ground truth (LRCLIB).
Encodes a Twitter/X-ready H.264/AAC MP4 with ffmpeg and a live progress bar.
"""

from __future__ import annotations

import json
import pathlib as pl
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 30

FONT_REG = "/home/tensor/.local/share/fonts/sf/SF-Pro-Display-Regular.otf"
FONT_BOLD = "/home/tensor/.local/share/fonts/sf/SF-Pro-Display-Bold.otf"

BG = (11, 11, 13)
CARD_BG = (20, 20, 24)
CARD_BG_VERSO = (22, 23, 27)
CARD_BG_GT = (17, 17, 20)
BORDER = (44, 44, 52)
BORDER_VERSO = (72, 74, 86)
BORDER_GT = (38, 38, 46)
TEXT_PRI = (245, 245, 247)
TEXT_SEC = (160, 160, 170)
TEXT_GT = (188, 188, 198)
TEXT_MUTED = (110, 110, 120)
ACCENT = (52, 211, 153)

# (filename, target_start_sec, duration_sec, ground_truth_excerpt)
CLIPS: list[tuple[str, float, float, str]] = [
    (
        "bad_guy.mp3",
        0.0,
        30.0,
        "White shirt now red, my bloody nose\n"
        "Sleepin', you're on your tippy toes\n"
        "Creepin' around like no one knows\n"
        "Think you're so criminal",
    ),
    (
        "ma_meilleure_ennemie.mp3",
        30.0,
        30.0,
        "La pire des bénédictions\n"
        "La plus belle des malédictions\n"
        "De toi, j'devrais m'éloigner\n"
        "Mais comme dit le dicton\n"
        '"Plutôt qu\'être seul, mieux vaut être mal accompagné"\n\n'
        "Tu sais c'qu'on dit\n"
        '"Soit près d\'tes amis les plus chers"\n'
        "Mais aussi\n"
        '"Encore plus près d\'tes adversaires"\n\n'
        "Mais ma meilleure ennemie, c'est toi\n"
        "Fuis-moi, le pire, c'est toi et moi",
    ),
    (
        "despecha.mp3",
        0.0,
        30.0,
        "Yeah-yeah\n"
        "Yeah-yeah\n"
        "Mmm\n\n"
        "Baby, no me llame'\n"
        "Que yo estoy ocupá' olvidando tus male'\n"
        "Ya decidí que esta noche se sale\n"
        "Con toda' mis motomami', con toda' mis gyale'\n\n"
        "Y ando despechá', oah, alocá'\n"
        "Bajé con un flow nuevo de caja, baby, hackeá'\n"
        "Lo muevo de...",
    ),
    (
        "get_lucky.mp3",
        30.0,
        30.0,
        "We've come too far\n"
        "To give up who we are\n"
        "So let's raise the bar\n"
        "And our cups to the stars\n\n"
        "She's up all night 'til the sun\n"
        "I'm up all night to get some\n"
        "She's up all night for good fun\n"
        "I'm up all night to get lucky\n"
        "We're up all night 'til the sun",
    ),
    ("time_hans_zimmer.mp3", 60.0, 25.0, ""),
]


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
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
    meta = "0-shot  vs  Verso  vs  Ground truth   ·   EN / FR / ES / Instrumental"
    draw.text(((W - draw.textlength(title, font=f_title)) / 2, 395), title, font=f_title, fill=TEXT_PRI)
    draw.text(((W - draw.textlength(sub, font=f_sub)) / 2, 520), sub, font=f_sub, fill=TEXT_SEC)
    draw.text(((W - draw.textlength(meta, font=f_meta)) / 2, 595), meta, font=f_meta, fill=TEXT_MUTED)
    img.save(out_path)


def render_comparison_card(
    title: str,
    artist: str,
    lang: str,
    win_label: str,
    base_text: str,
    verso_text: str,
    gt_text: str,
    base_lang: str,
    verso_lang: str,
    is_instrumental: bool,
    out_path: pl.Path,
) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    margin_x = 72
    top_y = 68
    card_top = 186
    card_bottom = 964
    gap = 26
    card_w = (W - 2 * margin_x - 2 * gap) // 3

    f_title = _font(FONT_BOLD, 46)
    f_artist = _font(FONT_REG, 26)
    f_pill = _font(FONT_BOLD, 19)
    f_time = _font(FONT_REG, 22)
    f_card_lbl = _font(FONT_BOLD, 21)
    f_det = _font(FONT_REG, 17)
    f_body = _font(FONT_REG, 23)
    f_empty = _font(FONT_REG, 21)

    draw.text((margin_x, top_y), title, font=f_title, fill=TEXT_PRI)
    tw = draw.textlength(title, font=f_title)
    draw.text((margin_x + tw + 20, top_y + 15), f"— {artist}", font=f_artist, fill=TEXT_SEC)

    pill_w = max(66, int(draw.textlength(lang, font=f_pill)) + 26)
    px2 = W - margin_x
    px1 = px2 - pill_w
    _draw_rounded_rect(draw, (px1, top_y + 11, px2, top_y + 47), 18, (30, 30, 36), BORDER, 1)
    draw.text((px1 + (pill_w - draw.textlength(lang, font=f_pill)) / 2, top_y + 18), lang, font=f_pill, fill=TEXT_PRI)
    tl_w = draw.textlength(win_label, font=f_time)
    draw.text((px1 - tl_w - 22, top_y + 17), win_label, font=f_time, fill=TEXT_MUTED)

    cols = [
        ("Qwen3-ASR-1.7B (0-shot)", f"lang: {base_lang}" if base_lang else "", base_text, CARD_BG, BORDER, TEXT_SEC, False),
        ("Verso", f"lang: {verso_lang}" if verso_lang else "", verso_text, CARD_BG_VERSO, BORDER_VERSO, TEXT_PRI, True),
        ("Ground truth (LRCLIB)", "reference" if not is_instrumental else "", gt_text, CARD_BG_GT, BORDER_GT, TEXT_GT, False),
    ]

    pad_x = 32
    text_top = card_top + 104
    text_max_w = card_w - 2 * pad_x

    for i, (label, meta, body, bg, border, color, is_verso) in enumerate(cols):
        x1 = margin_x + i * (card_w + gap)
        x2 = x1 + card_w
        _draw_rounded_rect(draw, (x1, card_top, x2, card_bottom), 20, bg, border, 1)

        if is_verso:
            draw.ellipse((x1 + pad_x, card_top + 41, x1 + pad_x + 11, card_top + 52), fill=ACCENT)
            draw.text((x1 + pad_x + 21, card_top + 32), label, font=f_card_lbl, fill=TEXT_PRI)
        else:
            draw.text((x1 + pad_x, card_top + 32), label, font=f_card_lbl, fill=TEXT_SEC if i == 0 else TEXT_GT)

        if meta:
            mw = draw.textlength(meta, font=f_det)
            draw.text((x2 - pad_x - mw, card_top + 35), meta, font=f_det, fill=ACCENT if is_verso else TEXT_MUTED)
        draw.line((x1 + pad_x, card_top + 76, x2 - pad_x, card_top + 76), fill=border, width=1)

        cleaned = body.strip()
        if not cleaned:
            msg = "[ no lyrics — instrumental ]" if is_instrumental else "[ empty output ]"
            draw.text((x1 + pad_x, text_top + 220), msg, font=f_empty, fill=ACCENT if is_verso and is_instrumental else TEXT_MUTED)
            continue

        cur_font = f_body
        lh = 33
        lines = _wrap_lines(draw, cleaned, cur_font, text_max_w)
        if len(lines) > 19:
            cur_font = _font(FONT_REG, 20)
            lh = 28
            lines = _wrap_lines(draw, cleaned, cur_font, text_max_w)
        y = text_top
        for ln in lines[:22]:
            if not ln:
                y += lh // 2
                continue
            draw.text((x1 + pad_x, y), ln, font=cur_font, fill=color)
            y += lh

    draw.rounded_rectangle((margin_x, 1006, W - margin_x, 1012), radius=3, fill=(36, 36, 42))
    f_foot = _font(FONT_REG, 18)
    draw.text((margin_x, 1028), "github.com/kelechi-c/verso   ·   tensorkelechi/verso-lyrics-qwen3-asr-1.7b", font=f_foot, fill=TEXT_MUTED)
    img.save(out_path)


def build_video(data_path: pl.Path, out_mp4: pl.Path) -> None:
    tracks = {d["file"]: d for d in json.loads(data_path.read_text())}
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = pl.Path(tmp)
        segments: list[pl.Path] = []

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
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        segments.append(intro_mp4)

        margin_x = 72
        bar_w = W - 2 * margin_x
        for idx, (fname, start_s, dur_s, gt_text) in enumerate(CLIPS, start=1):
            track = tracks.get(fname)
            audio_path = pl.Path("samples") / fname
            if not track or not audio_path.exists():
                continue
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
                gt_text=gt_text,
                base_lang=win.get("base_lang", ""),
                verso_lang=win.get("verso_lang", ""),
                is_instrumental=(track["lang"] == "INST"),
                out_path=png,
            )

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
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            segments.append(seg_mp4)
            print(f"rendered {fname} [{actual_start:.0f}s–{actual_start+actual_dur:.0f}s]")

        concat_txt = tdir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{s}'" for s in segments) + "\n")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(out_mp4)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    print(f"saved {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_video(pl.Path("out/showcase_transcripts.json"), pl.Path("out/verso_showcase.mp4"))
