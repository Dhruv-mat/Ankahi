"""Build the hackathon demo video from real footage (no AI-generated video or people).

    <overnight venv python> scripts/build_demo_video.py

Inputs (gitignored, local): media/raw_takes (the user's camera takes), data/phrasebank/pb04/take2.* (webcam take),
Ankahi-overnight/media/demo_raw/v_* (real app screen recordings made with scripts/demo_record.mjs), TORGO clip (audio
is NEVER played: TORGO is licensed for academic use only, so it is shown as a waveform + transcript).
Output: media/final/ankahi_demo.mp4 (1920x1080, 30 fps, H.264 + AAC, speech normalised to -16 LUFS).
Style: background #1C1512, cream #F3EBE2, teal #6FB7AE, Inter; 0.5 s fades; no music (added later by the user), basic generated sound effects.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "media" / "raw_takes"
B2 = RAW / "batch2"
OV = ROOT.parent / "Ankahi-overnight" / "media" / "demo_raw"
WORK = ROOT / "media" / "work" / "build"
FONTS = ROOT / "media" / "work" / "fonts"
OUT = ROOT / "media" / "final" / "ankahi_demo.mp4"
W, H, FPS = 1920, 1080, 30
BG, CREAM, TEAL = "000000", "F3EBE2", "6FB7AE"  # pure black background (v3)
XF = 0.5  # cross-fade between segments
WORK.mkdir(parents=True, exist_ok=True)
OUT.parent.mkdir(parents=True, exist_ok=True)


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def dur(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True, check=True).stdout.strip())


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]
VOICE_FX = "highpass=f=80,afftdn=nr=8:nf=-32,aresample=48000,aformat=channel_layouts=stereo"


# ------------------------------------------------------------------ static graphics (PIL)

def rounded_mask(w: int, h: int, r: int, path: Path) -> Path:
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255)
    m.save(path)
    return path


def shadow(w: int, h: int, r: int, path: Path, blur: int = 28, pad: int = 60) -> Path:
    im = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([pad, pad + 10, pad + w, pad + h + 10], r, fill=(0, 0, 0, 150))
    im.filter(ImageFilter.GaussianBlur(blur)).save(path)
    return path


def panel_png(src: Path, box: tuple[int, int, int, int], w: int, path: Path, r: int = 26) -> tuple[Path, int, int]:
    im = Image.open(src).convert("RGB").crop(box)
    h = round(im.height * w / im.width)
    im = im.resize((w, h), Image.LANCZOS).convert("RGBA")
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255)
    im.putalpha(m)
    im.save(path)
    return path, w, h


# ------------------------------------------------------------------ segments (each: video + stereo audio, own clock)

segs: list[tuple[str, Path, float]] = []


def add(name: str, path: Path) -> None:
    segs.append((name, path, dur(path)))
    print(f"  segment {name}: {segs[-1][2]:.2f} s", flush=True)


def silent_card(name: str, seconds: float) -> None:
    p = WORK / f"{name}.mkv"
    ff("-f", "lavfi", "-i", f"color=c=0x{BG}:s={W}x{H}:r={FPS}:d={seconds}", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
       "-t", f"{seconds}", *ENC, str(p))
    add(name, p)


def take(name: str, src: Path, a: float, b: float, extra_v: str = "", noauto: bool = False) -> Path:
    """Trim a landscape camera take to [a, b] at 1920x1080, light noise reduction on the voice."""
    p = WORK / f"{name}.mkv"
    v = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},setsar=1{extra_v}"
    pre = ["-noautorotate"] if noauto else []  # 170000 carries a wrong rotation flag
    ff(*pre, "-ss", f"{a}", "-to", f"{b}", "-i", str(src), "-vf", v, "-af", VOICE_FX, *ENC, str(p))
    return p


def join2(name: str, p1: Path, p2: Path, xf: float = 0.3) -> None:
    d1 = dur(p1)
    p = WORK / f"{name}.mkv"
    ff("-i", str(p1), "-i", str(p2), "-filter_complex",
       f"[0:v][1:v]xfade=transition=fade:duration={xf}:offset={d1 - xf}[v];[0:a][1:a]acrossfade=d={xf}[a]",
       "-map", "[v]", "-map", "[a]", *ENC, str(p))
    add(name, p)


def build_segments() -> dict:
    T = {}
    torgo = OV / "clips" / "torgo_M01_dolphins.wav"

    # S1 OPENING: black, teal waveform of the real TORGO clip (audio muted), text from the ASS layer. 12 s.
    p = WORK / "s1_open.mkv"
    ff("-f", "lavfi", "-i", f"color=c=0x{BG}:s={W}x{H}:r={FPS}:d=12", "-i", str(torgo), "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
       "-filter_complex",
       f"[1:a]aformat=channel_layouts=mono,volume=5,adelay=500,apad,atrim=0:12,showwaves=s=1200x200:mode=cline:colors=0x{TEAL}:rate={FPS}:scale=sqrt:draw=full,format=rgba,"
       f"colorchannelmixer=aa=0.85[w];[0:v][w]overlay=(W-w)/2:(H-h)/2+40[v];"
       # the user's decision (30 Nov): play the real TORGO speaker here (non-profit use, cited on screen)
       f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay=500|500,apad,atrim=0:12[aud]",
       "-map", "[v]", "-map", "[aud]", "-t", "12", *ENC, str(p))
    add("open", p)

    # S2 MAKE THEM FEEL IT
    add("feel", take("s2_feel", B2 / "20261130_165630.mp4", 1.30, 37.95))

    # S3 THE TURN (card; no audio recorded for this line)
    silent_card("turn", 5.5)

    # S4 PROOF: narration (camera pointed at the ceiling -> audio only) over the real app replay (M01, unseen sentence)
    shot_base, shot_ank = OV / "v_proof_m01" / "demo.png", OV / "v_proof_m01" / "TORGO_M01.png"
    pb, pw, ph = panel_png(shot_base, (882, 168, 1511, 520), 820, WORK / "panel_base.png")
    pa, _, _ = panel_png(shot_ank, (882, 168, 1511, 520), 820, WORK / "panel_ank.png")
    sh = shadow(pw, ph, 26, WORK / "panel_shadow.png")
    narr = RAW / "20261130_155045.mp4"
    L = 21.2
    xl, xr, y = 110, 990, 330
    p = WORK / "s4_proof.mkv"
    ff("-f", "lavfi", "-i", f"color=c=0x{BG}:s={W}x{H}:r={FPS}:d={L}",
       "-loop", "1", "-t", f"{L}", "-i", str(pb), "-loop", "1", "-t", f"{L}", "-i", str(pa), "-loop", "1", "-t", f"{L}", "-i", str(sh),
       "-i", str(torgo), "-ss", "0.05", "-to", "20.3", "-i", str(narr),
       "-filter_complex",
       f"[4:a]aformat=channel_layouts=mono,volume=5,adelay=300,apad,atrim=0:{L},showwaves=s=1100x170:mode=cline:colors=0x{TEAL}:rate={FPS}:scale=sqrt:draw=full,format=rgba,"
       f"colorchannelmixer=aa=0.8,fade=out:st=5.4:d=0.5:alpha=1[w];"
       f"[1:v]format=rgba,fade=in:st=6.0:d=0.5:alpha=1[b];[2:v]format=rgba,fade=in:st=10.9:d=0.5:alpha=1[a];"
       f"[3:v]format=rgba,split[s1][s2];[s1]fade=in:st=6.0:d=0.5:alpha=1[sh1];[s2]fade=in:st=10.9:d=0.5:alpha=1[sh2];"
       f"[0:v][w]overlay=(W-w)/2:470[v0];[v0][sh1]overlay={xl - 60}:{y - 60}[v1];[v1][b]overlay={xl}:{y}[v2];"
       f"[v2][sh2]overlay={xr - 60}:{y - 60}[v3];[v3][a]overlay={xr}:{y}[v];"
       f"[5:a]{VOICE_FX},adelay=400|400,apad,atrim=0:{L}[aud]",
       "-map", "[v]", "-map", "[aud]", "-t", f"{L}", *ENC, str(p))
    add("proof", p)
    T["proof_panels"] = (pw, ph, xl, xr, y)

    # S5 LIVE, IN HINDI: split screen. Left = the user's vertical seated take (155210, portrait panel), right = the
    # real app replaying that take: the phrase bank offers the right sentence as option 2, it is tapped, then spoken in
    # the user's consented cloned voice. One continuous recording, no cuts.
    rec = OV / "v_live_155210b" / "v_live_155210b.mp4"
    face = RAW / "20261130_155210.mp4"
    patch = WORK / "header_patch.png"  # header strip before the recorder's caption pill appears (pixel-identical UI)
    ff("-ss", "12", "-i", str(rec), "-frames:v", "1", "-vf", "crop=360:100:780:0", str(patch))
    fh = 900
    fw = round(fh * 1080 / 1920)
    aw = 860
    ah = round(1080 * aw / 960)
    mface = rounded_mask(fw, fh, 28, WORK / "mask_face.png")
    mapp = rounded_mask(aw, ah, 26, WORK / "mask_app.png")
    shf, sha = shadow(fw, fh, 28, WORK / "sh_face.png"), shadow(aw, ah, 26, WORK / "sh_app.png")
    fx, fy = 230, (H - fh) // 2
    ax, ay = fx + fw + 120, (H - ah) // 2
    a0, a1 = 1.8, 22.0
    Lp = a1 - a0
    face_start = 2.40 - 0.30 - a0  # take's first sample in segment time (sound onset 2.40 s, take onset 0.30 s)
    p = WORK / "s5_live.mkv"
    ff("-f", "lavfi", "-i", f"color=c=0x{BG}:s={W}x{H}:r={FPS}:d={Lp}", "-ss", f"{a0}", "-to", f"{a1}", "-i", str(rec),
       "-i", str(face),
       "-loop", "1", "-t", f"{Lp}", "-i", str(mapp), "-loop", "1", "-t", f"{Lp}", "-i", str(mface),
       "-loop", "1", "-t", f"{Lp}", "-i", str(sha), "-loop", "1", "-t", f"{Lp}", "-i", str(shf),
       "-loop", "1", "-t", f"{Lp}", "-i", str(patch),
       "-filter_complex",
       f"[1:v]fps={FPS},crop=960:1080:480:0[r0];[r0][7:v]overlay=300:0,scale={aw}:{ah},format=rgba[app0];[3:v]format=gray[ma];[app0][ma]alphamerge[app];"
       f"[2:v]fps={FPS},scale={fw}:{fh},format=rgba,tpad=start_duration={face_start:.3f}:start_mode=clone:stop_mode=clone:stop_duration={Lp}[f0];"
       f"[4:v]format=gray[mf];[f0][mf]alphamerge[fc];"
       f"[0:v][5:v]overlay={ax - 60}:{ay - 60}[v1];[v1][app]overlay={ax}:{ay}[v2];[v2][6:v]overlay={fx - 60}:{fy - 60}[v3];"
       f"[v3][fc]overlay={fx}:{fy}[v];"
       f"[1:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{Lp}[aud]",
       "-map", "[v]", "-map", "[aud]", "-t", f"{Lp}", *ENC, str(p))
    add("live", p)
    T["live"] = {"mumble": [2.40 - a0, 7.2 - a0], "result": 9.25 - a0, "tap": 13.75 - a0, "speak": 15.25 - a0,
                 "reply": [16.85 - a0, 19.95 - a0], "panels": [fx, fw, ax, aw]}

    silent_card("myvoice", 5.0)

    # S6 VOICE BANKING, S7 WHAT'S NEXT + CLOSE (landscape takes, full frame)
    add("bank", take("s6_bank", B2 / "20261130_170000.mp4", 3.0, 27.7, noauto=True))
    add("next", take("s7_next", B2 / "20261130_170259.mp4", 7.95, 35.5))

    # S8 END CARD with the spoken line (camera on the wall -> audio only)
    p = WORK / "s8_end.mkv"
    ff("-f", "lavfi", "-i", f"color=c=0x{BG}:s={W}x{H}:r={FPS}:d=7.5", "-ss", "0.4", "-to", "4.7", "-i", str(B2 / "20261130_170438.mp4"),
       "-filter_complex", f"[1:a]{VOICE_FX},adelay=1000|1000,apad,atrim=0:7.5[aud]", "-map", "0:v", "-map", "[aud]", "-t", "7.5", *ENC, str(p))
    add("end", p)
    return T


# ------------------------------------------------------------------ text layer v3: glass elements (PIL) + ffmpeg overlay

def build_elements(off: dict, T: dict) -> list:
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    from demo_text import CREAM as C, MUTED, TEAL as TL, Element, Run

    els: list = []
    L = 120  # left margin of the editorial grid

    def eyebrow(t):
        return Run(t.upper(), 22, "SemiBold", TL, tracking=3.2, gap_after=18)

    def label(a, b, text):
        els.append(Element(a, b, [Run(text, 22, "Medium", C)], x=48, y=40, pad=(20, 12), radius=20, fill_a=26, chip_dot=True, max_w=900))

    def caption(a, b, text, meaning=None, cx=None, y=-56):
        runs = [Run(text, 36, "Medium", C, gap_after=8)]
        if meaning:
            runs.append(Run(meaning, 28, "Regular", TL))
        els.append(Element(a, b, runs, x=None if cx is None else cx, y=y, align="center", pad=(30, 18), radius=24,
                           fill_a=22, max_w=1400 if cx is None else 720, fade=0.18))

    def cap(seg, lines, end):
        o = off[seg]
        for i, (t, text) in enumerate(lines):
            t2 = lines[i + 1][0] - 0.05 if i + 1 < len(lines) else end
            caption(o + t, o + t2, text)

    # S1 OPENING (black, waveform of the real speaker in the middle)
    o = off["open"]
    label(o + 0.3, o + 11.8, "Real speaker with severe dysarthria (TORGO)")
    els.append(Element(o + 1.5, o + 11.6, [Run("He just said something important.", 64, "SemiBold", C)],
                       x=L, y=150, max_w=1300))
    els.append(Element(o + 6.0, o + 11.6, [eyebrow("Your phone heard"), Run("“Then I’ve been… slammed around our book.”", 44, "Regular", C)],
                       x=L, y=-150, max_w=1300))
    els.append(Element(o + 0.3, o + 11.8, [Run("Real recording: TORGO database (Rudzicz et al., 2012), non-profit research use", 20, "Regular", MUTED)],
                       x=48, y=-30, glass=False, pad=(0, 0), max_w=1400))
    # S2 FEEL
    cap("feel", [(0.40, "Say your head is completely clear,"), (2.60, "and you know exactly what you want to say:"),
                 (6.30, "my chest hurts, I’m kind of tired, I love you."), (10.50, "But it comes out slurred."),
                 (13.70, "Your doctor pretends he can understand."), (15.90, "Your wife tries to make sense of what you’re saying."),
                 (19.45, "Your grandchild probably asks you to stop repeating himself."),
                 (23.40, "This is the reality for millions of people:"),
                 (25.80, "people who’ve had ALS, throat cancer, or have gone through a stroke."),
                 (30.60, "And every single voice app that has been built"), (33.00, "has not been built with their voices in mind.")], 36.4)
    # S3 TURN
    o = off["turn"]
    els.append(Element(o + 0.3, o + 5.3, [eyebrow("Ankahi — Hindi for “the unsaid”"),
                                          Run("So I built one for the people they left out.", 64, "SemiBold", C)], x=L, y=None, max_w=1600))
    # S4 PROOF
    o = off["proof"]
    pw, ph, xl, xr, y = T["proof_panels"]
    label(o + 0.2, o + 21.0, "Real speaker with severe dysarthria (TORGO)")
    els.append(Element(o + 0.4, o + 5.9, [eyebrow("He said · a sentence never used in training"),
                                          Run("“The dolphins swam around our boat.”", 52, "SemiBold", C)], x=L, y=170, max_w=1400))
    els.append(Element(o + 6.0, o + 21.0, [eyebrow("Standard model heard")], x=xl - 20, y=y - 78, glass=False, pad=(20, 0), max_w=800))
    els.append(Element(o + 10.9, o + 21.0, [eyebrow("Ankahi · 5 min of his speech")], x=xr - 20, y=y - 78, glass=False, pad=(20, 0), max_w=800))
    els.append(Element(o + 12.8, o + 21.0, [Run("Word errors for this speaker", 22, "Medium", MUTED, gap_after=6),
                                            Run("110%  →  52%", 44, "SemiBold", TL)], x=None, y=70, align="center", pad=(40, 22), radius=26))
    cap("proof", [(0.55, "This is a real person with severe dysarthria."), (6.35, "The standard model heard nonsense."),
                  (8.85, "With five minutes of his speech, Ankahi gets it right."),
                  (12.95, "Eight real speakers tested, and every single one improved."),
                  (17.75, "The worse the speech, the bigger the gain.")], 20.8)
    # S5 LIVE
    o = off["live"]
    lv = T["live"]
    fx, fw, ax, aw = lv["panels"]
    label(o + 0.2, o + lv["reply"][1] + 1.0, "Acted speech · personalised model")
    caption(o + lv["mumble"][0], o + lv["mumble"][1] + 0.3, "“mujhe saans lene mein takleef ho rahi hai”", "I’m having trouble breathing.",
            cx=None, y=-40)
    els.append(Element(o + lv["result"] + 0.3, o + lv["speak"] + 0.6, [Run("Option 2 comes from my phrase bank  ·  tap it", 24, "Medium", C)],
                       x=None, y=-40, align="center", pad=(26, 14), radius=22, fill_a=22))
    caption(o + lv["reply"][0], o + lv["reply"][1] + 0.6, "In my cloned voice (synthetic): “saans lene mein takleef ho rahi hai”",
            "I’m having trouble breathing.", y=-40)
    # card after the playback
    o = off["myvoice"]
    els.append(Element(o + 0.3, o + 4.8, [Run("Not a robot voice. My voice.", 64, "SemiBold", C, gap_after=20),
                                          Run("It never guesses. If it isn’t sure, it lets you choose.", 36, "Regular", (243, 235, 226, 200))],
                       x=L, y=None, max_w=1300))
    # S6 BANK
    cap("bank", [(0.00, "Here’s the part that I care about the most."), (2.50, "Imagine a person has ALS today."),
                 (5.20, "They can record their voice on Ankahi,"),
                 (7.60, "and years from now, when their voice is no longer clear and they can’t speak properly,"),
                 (12.20, "Ankahi still remembers how to speak exactly as they spoke,"),
                 (16.60, "and their voice now becomes clear."),
                 (19.40, "Their kids can hear not a machine, but their parent.")], 24.5)
    # S7 NEXT
    cap("next", [(0.15, "Now, this is just version one."),
                 (2.45, "This works for people who can still make some sound and whose muscles still work."),
                 (6.75, "Now imagine a person whose throat muscles, larynx, has stopped working altogether."),
                 (13.05, "We could use EMG sensors to still recover what is left of their voice,"),
                 (17.95, "because I believe people should never lose the ability to speak,"),
                 (23.05, "never lose the ability to convey their emotions.")], 27.4)
    # S8 END
    o = off["end"]
    els.append(Element(o + 0.3, o + 7.4, [Run("Ankahi", 132, "SemiBold", C, gap_after=10),
                                          Run("Kyunki har baat kahi jaani chahiye.", 40, "Regular", TL, gap_after=8),
                                          Run("Because everything deserves to be said.", 34, "Regular", (243, 235, 226, 200))],
                       x=None, y=300, align="center", glass=False, pad=(0, 0), max_w=1600))
    els.append(Element(o + 1.6, o + 7.4, [Run("ankahi.dhruvtoocool.in", 30, "Medium", TL)], x=None, y=700, align="center",
                       pad=(34, 18), radius=30))
    caption(o + 1.1, o + 5.4, "Ankahi, because everything deserves to be said.")
    return els


# ------------------------------------------------------------------ text layer (ASS): captions, labels, cards (v2, unused)

def ass_time(t: float) -> str:
    t = max(0.0, t)
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def col(hexrgb: str, alpha: int = 0) -> str:
    return f"&H{alpha:02X}{hexrgb[4:6]}{hexrgb[2:4]}{hexrgb[0:2]}"


def build_ass(off: dict[str, float], T: dict) -> Path:
    ev = []

    def e(style: str, a: float, b: float, text: str, fad: tuple[int, int] = (200, 200), pos: tuple[int, int] | None = None) -> None:
        tag = f"{{\\fad({fad[0]},{fad[1]})" + (f"\\pos({pos[0]},{pos[1]})" if pos else "") + "}"
        ev.append(f"Dialogue: 0,{ass_time(a)},{ass_time(b)},{style},,0,0,0,,{tag}{text}")

    def cap(seg: str, lines: list[tuple[float, str]], end: float) -> None:
        o = off[seg]
        for i, (t, text) in enumerate(lines):
            t2 = lines[i + 1][0] - 0.05 if i + 1 < len(lines) else end
            e("Cap", o + t, o + t2, text, (120, 120))

    hi = "{\\fnNirmala UI}"
    # S1 OPENING
    o = off["open"]
    e("Card", o + 1.5, o + 11.6, "He just said something important.", (600, 500), (960, 330))
    e("CardSub", o + 6.0, o + 11.6, "Your phone heard: “Then I’ve been… slammed around our book.”", (600, 500), (960, 760))
    e("Label", o + 0.3, o + 11.8, "Real speaker with severe dysarthria (TORGO)", (400, 400))
    e("Note", o + 0.3, o + 11.8, "Real recording: TORGO database (Rudzicz et al., 2012), used for non-profit research", (400, 400))
    # S2 FEEL
    cap("feel", [(0.40, "Say your head is completely clear,"), (2.60, "and you know exactly what you want to say:"),
                 (6.30, "my chest hurts, I’m kind of tired, I love you."), (10.50, "But it comes out slurred."),
                 (13.70, "Your doctor pretends he can understand."), (15.90, "Your wife tries to make sense of what you’re saying."),
                 (19.45, "Your grandchild probably asks you to stop repeating himself."),
                 (23.40, "This is the reality for millions of people:"),
                 (25.80, "people who’ve had ALS, throat cancer, or have gone through a stroke."),
                 (30.60, "And every single voice app that has been built"), (33.00, "has not been built with their voices in mind.")], 36.4)
    # S3 TURN
    o = off["turn"]
    e("Card", o + 0.3, o + 5.3, "So I built one for the people they left out.", (600, 500), (960, 470))
    e("CardTeal", o + 1.4, o + 5.3, f"Ankahi · {hi}अनकही{{\\fnInter}} · the unsaid", (600, 500), (960, 600))
    # S4 PROOF
    o = off["proof"]
    pw, ph, xl, xr, y = T["proof_panels"]
    e("Label", o + 0.2, o + 21.0, "Real speaker with severe dysarthria (TORGO)", (300, 300))
    e("CardSub", o + 0.4, o + 5.9, "He said: “The dolphins swam around our boat.”", (500, 400), (960, 330))
    e("Small", o + 0.4, o + 5.9, "a sentence never used in training · audio muted (academic licence)", (500, 400), (960, 410))
    e("PanelHead", o + 6.0, o + 21.0, "Standard model heard", (400, 300), (xl + pw // 2, y - 40))
    e("PanelHeadTeal", o + 10.9, o + 21.0, "Ankahi, after 5 min of his speech", (400, 300), (xr + pw // 2, y - 40))
    e("Stat", o + 12.8, o + 21.0, "Real speaker with severe dysarthria · word errors 110% → 52%", (500, 300), (960, 905))
    cap("proof", [(0.55, "This is a real person with severe dysarthria."), (6.35, "The standard model heard nonsense."),
                  (8.85, "With five minutes of his speech, Ankahi gets it right."),
                  (12.95, "Eight real speakers tested, and every single one improved."),
                  (17.75, "The worse the speech, the bigger the gain.")], 20.8)
    # S5 LIVE
    o = off["live"]
    lv = T["live"]
    fx, fw, ax, aw = lv["panels"]
    cx = fx + fw // 2
    e("Label", o + 0.2, o + lv["reply"][1] + 1.0, "Acted speech · personalised model", (300, 300))
    e("CapL", o + lv["mumble"][0], o + lv["mumble"][1] + 0.3, "“mujhe saans lene mein takleef ho rahi hai”\\N{\\fs34\\c&HAEB76F&}I’m having trouble breathing.", (120, 120), (cx, 1062))
    e("Small", o + lv["result"] + 0.3, o + lv["speak"] + 0.6, "Option 2 comes from my phrase bank: tap it", (300, 300), (ax + aw // 2, 1062))
    e("CapL", o + lv["reply"][0], o + lv["reply"][1] + 0.6, "Ankahi, in my cloned voice (synthetic):\\N“saans lene mein takleef ho rahi hai”\\N{\\fs34\\c&HAEB76F&}I’m having trouble breathing.", (120, 120), (cx, 1062))
    # card after the playback
    o = off["myvoice"]
    e("Card", o + 0.3, o + 4.8, "Not a robot voice. My voice.", (500, 400), (960, 470))
    e("CardSub", o + 1.2, o + 4.8, "It never guesses. If it isn’t sure, it lets you choose.", (500, 400), (960, 590))
    # S6 BANK (170000, trimmed from 3.0 s)
    cap("bank", [(0.00, "Here’s the part that I care about the most."), (2.50, "Imagine a person has ALS today."),
                 (5.20, "They can record their voice on Ankahi,"),
                 (7.60, "and years from now, when their voice is no longer clear and they can’t speak properly,"),
                 (12.20, "Ankahi still remembers how to speak exactly as they spoke,"),
                 (16.60, "and their voice now becomes clear."),
                 (19.40, "Their kids can hear not a machine, but their parent.")], 24.5)
    # S7 NEXT (170259, second attempt, trimmed from 7.95 s)
    cap("next", [(0.15, "Now, this is just version one."),
                 (2.45, "This works for people who can still make some sound and whose muscles still work."),
                 (6.75, "Now imagine a person whose throat muscles, larynx, has stopped working altogether."),
                 (13.05, "We could use EMG sensors to still recover what is left of their voice,"),
                 (17.95, "because I believe people should never lose the ability to speak,"),
                 (23.05, "never lose the ability to convey their emotions.")], 27.4)
    # S8 END
    o = off["end"]
    e("Title", o + 0.3, o + 7.4, "Ankahi", (700, 500), (960, 380))
    e("CardTeal", o + 0.9, o + 7.4, "Kyunki har baat kahi jaani chahiye.", (700, 500), (960, 520))
    e("CardSub", o + 1.3, o + 7.4, "Because everything deserves to be said.", (700, 500), (960, 600))
    e("Url", o + 1.8, o + 7.4, "ankahi.dhruvtoocool.in", (700, 500), (960, 720))
    e("Cap", o + 1.1, o + 5.4, "Ankahi, because everything deserves to be said.", (120, 120))

    def style(name, size, colour, bold=0, align=2, mv=0, border=0, outline=0, back="000000", back_a=255, ml=80, mr=80):
        box = col(back, back_a) if border == 3 else col("000000", 160)
        return (f"Style: {name},Inter,{size},{col(colour)},{col(colour)},{box},{col(back, back_a)},{bold},0,0,0,100,100,0,0,"
                f"{border},{outline},0,{align},{ml},{mr},{mv},1")

    head = "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        style("Cap", 40, CREAM, 0, 2, 70, 3, 16, BG, 60, 240, 240),
        style("CapL", 40, CREAM, 0, 2, 0, 3, 16, BG, 40, 0, 0),
        style("Card", 64, CREAM, 0, 5),
        style("CardSub", 42, CREAM, 0, 5),
        style("CardTeal", 46, TEAL, 0, 5),
        style("Title", 120, CREAM, 1, 5),
        style("Url", 34, TEAL, 0, 5),
        style("Label", 26, TEAL, 0, 7, 44, 3, 10, BG, 60, 48, 48),
        style("Note", 22, "A89C90", 0, 1, 40, 0, 0, BG, 255, 48, 48),
        style("Small", 24, "A89C90", 0, 5),
        style("PanelHead", 32, CREAM, 0, 5),
        style("PanelHeadTeal", 32, TEAL, 0, 5),
        style("Stat", 36, CREAM, 0, 5, 0, 3, 14, "2B211B", 0),
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])
    p = WORK / "text.ass"
    p.write_text(head + "\n" + "\n".join(ev) + "\n", encoding="utf-8-sig")
    return p


# ------------------------------------------------------------------ sound effects (generated, basic)

def build_sfx(total: float, events: list) -> Path:
    from scipy.signal import butter, lfilter

    sr = 48000
    y = np.zeros((int(total * sr) + sr, 2), np.float32)
    rng = np.random.default_rng(7)

    def click():
        t = np.arange(int(0.05 * sr)) / sr
        return (np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 90) * 0.35).astype(np.float32)

    def chime():
        t = np.arange(int(0.7 * sr)) / sr
        return ((np.sin(2 * np.pi * 880 * t) + 0.6 * np.sin(2 * np.pi * 1320 * t)) * np.exp(-t * 6) * 0.12).astype(np.float32)

    def whoosh():
        n = int(0.6 * sr)
        b, a = butter(2, [300 / (sr / 2), 2500 / (sr / 2)], btype="band")
        x = lfilter(b, a, rng.standard_normal(n)).astype(np.float32)
        return (x * np.sin(np.linspace(0, np.pi, n)) ** 2 * 0.06).astype(np.float32)

    gen = {"click": click, "chime": chime, "whoosh": whoosh}
    for kind, t0 in events:
        w = gen[kind]()
        a = int(max(0.0, t0) * sr)
        y[a:a + len(w)] += w[:, None]
    p = WORK / "sfx.wav"
    sf.write(p, y[: int(total * sr)], sr, subtype="PCM_16")
    return p


# ------------------------------------------------------------------ music pad (unused since v2; kept for reference)

def build_music(total: float, start: float, quiet: list[tuple[float, float]], loud: list[tuple[float, float]]) -> Path:
    sr = 48000
    n = int(total * sr)
    t = np.arange(n) / sr
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 246.94, 293.66], [164.81, 207.65, 246.94]]
    y = np.zeros((n, 2), np.float32)
    seg = 8.0
    for i in range(int(total / seg) + 2):
        c = chords[i % len(chords)]
        a, b = int(i * seg * sr), min(n, int((i + 1) * seg * sr + 2 * sr))
        if a >= n:
            break
        tt = t[a:b]
        env = np.minimum(1, (tt - tt[0]) / 2.5) * np.minimum(1, np.maximum(0, (tt[-1] - tt) / 2.5))
        for k, f in enumerate(c):
            lfo = 1 + 0.003 * np.sin(2 * np.pi * (0.13 + 0.05 * k) * tt)
            ph = 2 * np.pi * f * lfo * tt
            tone = 0.6 * np.sin(ph) + 0.25 * np.sin(2 * ph + 0.3) + 0.1 * np.sin(3 * ph + 0.7)
            pan = 0.35 + 0.3 * k / 2
            y[a:b, 0] += (tone * env * (1 - pan)).astype(np.float32)
            y[a:b, 1] += (tone * env * pan).astype(np.float32)
    # gentle low-pass + room (simple one-pole + short feedback delays)
    from scipy.signal import lfilter
    y = lfilter([0.06], [1, -0.94], y, axis=0).astype(np.float32)
    for d, g in ((0.031, 0.35), (0.047, 0.28), (0.073, 0.2)):
        k = int(d * sr)
        y[k:] += g * y[:-k]
    y /= np.abs(y).max() + 1e-9
    gain = np.full(n, 0.0, np.float32)
    base = 10 ** (-30 / 20)   # under speech
    card = 10 ** (-19 / 20)   # on silent cards
    gain[int(start * sr):] = base
    for a, b in loud:
        gain[int(a * sr):int(b * sr)] = card
    for a, b in quiet:  # no music during the voice playback
        gain[int(a * sr):int(b * sr)] = 0.0
    k = int(0.6 * sr)
    c = np.concatenate([[0.0], np.cumsum(gain, dtype=np.float64)])
    lo = np.clip(np.arange(n) - k // 2, 0, n)
    hi = np.clip(np.arange(n) + k // 2, 0, n)
    gain = ((c[hi] - c[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)  # moving average (smooth fades)
    y *= gain[:, None]
    p = WORK / "music.wav"
    sf.write(p, y, sr, subtype="PCM_16")
    return p


def main() -> None:
    import os
    if os.environ.get("REUSE_SEGMENTS") == "1" and (WORK / "segments.json").exists():
        st = json.loads((WORK / "segments.json").read_text())
        segs.extend((n, Path(p), d) for n, p, d in st["segs"])
        T = st["T"]
    else:
        T = build_segments()
        (WORK / "segments.json").write_text(json.dumps({"segs": [(n, str(p), d) for n, p, d in segs], "T": T}))
    off, t = {}, 0.0
    for i, (name, _, d) in enumerate(segs):
        off[name] = t
        t += d - (XF if i < len(segs) - 1 else 0)
    total = t
    print(f"timeline {total:.2f} s:", {k: round(v, 2) for k, v in off.items()}, flush=True)
    (WORK / "timeline.json").write_text(json.dumps({"offsets": off, "total": total, "live": T["live"]}, indent=1))
    # concat with cross-fades
    inputs, fv, fa = [], [], []
    for _, p, _ in segs:
        inputs += ["-i", str(p)]
    acc_v, acc_a, acc_t = "[0:v]", "[0:a]", segs[0][2]
    for i in range(1, len(segs)):
        o = acc_t - XF
        fv.append(f"{acc_v}[{i}:v]xfade=transition=fade:duration={XF}:offset={o:.3f}[v{i}]")
        fa.append(f"{acc_a}[{i}:a]acrossfade=d={XF}[a{i}]")
        acc_v, acc_a, acc_t = f"[v{i}]", f"[a{i}]", acc_t + segs[i][2] - XF
    joined = WORK / "joined.mkv"
    ff(*inputs, "-filter_complex", ";".join(fv + fa), "-map", acc_v, "-map", acc_a, *ENC, str(joined))
    # basic sound effects (no music; the user adds music later): soft clicks for mic press / tap / speak, a gentle
    # chime when the options appear, a quiet whoosh into each text card
    lv = T["live"]
    sfx = [("whoosh", off["turn"]), ("whoosh", off["myvoice"]), ("whoosh", off["end"]),
           ("click", off["live"] + lv["mumble"][0] - 0.2), ("chime", off["live"] + lv["result"]),
           ("click", off["live"] + lv["tap"]), ("click", off["live"] + lv["speak"])]
    music = build_sfx(total, sfx)
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    from demo_text import overlay_args

    els = build_elements(off, T)
    tdir = WORK / "text"
    tdir.mkdir(exist_ok=True)
    t_inputs, t_chain, t_last = overlay_args(els, FONTS, tdir, first_input=2)
    script = WORK / "overlay_graph.txt"
    script.write_text(f"[0:a][1:a]amix=inputs=2:normalize=0:duration=first,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a];"
                      f"{t_chain};{t_last}null[v]", encoding="utf-8")
    ff("-i", str(joined), "-i", str(music), *t_inputs, "-filter_complex_script", str(script),
       "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(OUT))
    print(f"done: {OUT} ({dur(OUT):.2f} s)")


if __name__ == "__main__":
    main()
