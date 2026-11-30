"""Text layer for the demo video (v4): glass cards, captions, chips and pill buttons rendered with PIL (Inter),
overlaid by ffmpeg. Look: warm black with a soft amber glow, bold tightly-tracked headlines, frosted panels with a
gradient sheen and a bright edge, pill chips/buttons, centred compositions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CREAM = (246, 239, 230)
TEAL = (111, 183, 174)
AMBER = (232, 150, 86)
MUTED = (246, 239, 230, 150)
SOFT = (246, 239, 230, 205)
INK = (28, 21, 18)


def _font(fonts: Path, weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(fonts / f"Inter-{weight}.ttf"), size)


@dataclass
class Run:
    text: str
    size: int
    weight: str = "Regular"
    color: tuple = CREAM
    tracking: float | None = None  # px between letters; default: tight for big type, wide for eyebrows
    gap_after: int = 14
    upper: bool = False


@dataclass
class Element:
    t0: float
    t1: float
    runs: list[Run]
    x: int | None = None   # left edge; None = centred
    y: int | None = None   # top edge; None = centred; negative = bottom edge distance from frame bottom
    align: str = "center"
    max_w: int = 1400
    pad: tuple[int, int] = (64, 52)
    radius: int = 36
    style: str = "glass"   # glass | caption | chip | button | none
    dot: bool = False
    fade: float = 0.4
    cx: int | None = None  # centre x (overrides x)
    png: Path | None = field(default=None)


def _track(r: Run) -> float:
    if r.tracking is not None:
        return r.tracking
    if r.upper:
        return r.size * 0.16
    return -r.size * 0.022 if r.size >= 40 else 0.0


def _width(draw, text, font, tr) -> float:
    if abs(tr) < 0.01:
        return draw.textlength(text, font=font)
    return sum(draw.textlength(c, font=font) for c in text) + tr * max(0, len(text) - 1)


def _draw(draw, xy, text, font, fill, tr):
    x, y = xy
    if abs(tr) < 0.01:
        draw.text((x, y), text, font=font, fill=fill)
        return
    for c in text:
        draw.text((x, y), c, font=font, fill=fill)
        x += draw.textlength(c, font=font) + tr


def _wrap(draw, text, font, max_w, tr):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if _width(draw, t, font, tr) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _vgrad(w, h, top, bottom):
    a = np.linspace(top, bottom, h, dtype=np.float32)[:, None, None]
    top_c = np.array(a, dtype=np.float32)
    return top_c


def _panel(size, box, radius, style):
    """Background shape for an element: frosted glass with sheen + bright edge, dark caption glass, chip or button."""
    W, H = size
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    # soft drop shadow
    sh = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([x0, y0 + 12, x1, y1 + 12], radius, fill=(0, 0, 0, 170 if style != "chip" else 110))
    out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(26 if style == "glass" else 14)))
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius, fill=255)
    if style == "button":
        fill = Image.new("RGBA", size, (248, 236, 196, 255))
        out.paste(fill, (0, 0), mask)
        return out
    # vertical gradient fill (lighter at the top = glass sheen)
    if style == "caption":
        top, bot, tint = 0.62, 0.5, (14, 11, 10)
    elif style == "chip":
        top, bot, tint = 0.20, 0.12, (255, 246, 236)
    else:
        top, bot, tint = 0.20, 0.07, (255, 244, 232)
    alpha = np.zeros((H, W), np.float32)
    ramp = np.linspace(top, bot, h, dtype=np.float32)[:, None]
    alpha[y0:y1, x0:x1] = np.repeat(ramp, w, axis=1)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = tint
    rgba[..., 3] = (alpha * 255).clip(0, 255).astype(np.uint8)
    body = Image.fromarray(rgba, "RGBA")
    body.putalpha(Image.fromarray((np.asarray(body.getchannel("A"), np.float32) * (np.asarray(mask, np.float32) / 255)).astype(np.uint8)))
    out = Image.alpha_composite(out, body)
    # bright edge, stronger at the top (light catching the glass)
    edge = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle(box, radius, outline=(255, 255, 255, 255), width=2)
    ea = np.asarray(edge.getchannel("A"), np.float32)
    fall = np.ones((H, 1), np.float32)
    fall[y0:y1, 0] = np.linspace(0.55 if style != "caption" else 0.30, 0.10, h)
    edge.putalpha(Image.fromarray((ea * fall).clip(0, 255).astype(np.uint8)))
    return Image.alpha_composite(out, edge)


def render(el: Element, fonts: Path, out: Path, W: int = 1920, H: int = 1080) -> tuple[int, int]:
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    blocks, cw, ch = [], 0.0, 0
    for r in el.runs:
        txt = r.text.upper() if r.upper else r.text
        f = _font(fonts, r.weight, r.size)
        tr = _track(r)
        lines = _wrap(probe, txt, f, el.max_w, tr)
        lh = round(r.size * (1.12 if r.size >= 56 else 1.3))
        blocks.append((lines, f, r, lh, tr))
        cw = max(cw, max(_width(probe, ln, f, tr) for ln in lines))
        ch += lh * len(lines) + r.gap_after
    ch -= blocks[-1][2].gap_after if blocks else 0
    px, py = el.pad
    dot_w = 26 if el.dot else 0
    w, h = int(cw + 2 * px + dot_w), int(ch + 2 * py)
    m = 48
    size = (w + 2 * m, h + 2 * m)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    if el.style != "none":
        im = _panel(size, (m, m, m + w, m + h), el.radius, el.style)
    d = ImageDraw.Draw(im)
    if el.dot:
        cy = m + h // 2
        d.ellipse([m + px - 3, cy - 6, m + px + 9, cy + 6], fill=AMBER + (255,))
    y = m + py
    for lines, f, r, lh, tr in blocks:
        col = r.color if len(r.color) == 4 else r.color + (255,)
        if el.style == "button":
            col = INK + (255,)
        for ln in lines:
            lw = _width(d, ln, f, tr)
            x = m + px + dot_w + ((w - 2 * px - dot_w - lw) / 2 if el.align == "center" else 0)
            top = f.getbbox("Hg")[1]
            _draw(d, (x, y - top * 0.35), ln, f, col, tr)
            y += lh
        y += r.gap_after
    im.save(out)
    X = (W - w) // 2 - m if el.x is None else el.x - m
    if el.cx is not None:
        X = el.cx - w // 2 - m
    if el.y is None:
        Y = (H - h) // 2 - m
    elif el.y < 0:
        Y = H + el.y - h - m
    else:
        Y = el.y - m
    return X, Y


def background_plate(path: Path, W: int = 1920, H: int = 1080) -> Path:
    """Warm black: pure black base with a soft amber glow high in the frame and a faint bronze glow low left."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def glow(cx, cy, rx, ry, strength):
        return strength * np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))

    g1 = glow(W * 0.5, H * 0.18, W * 0.42, H * 0.42, 1.0)
    g2 = glow(W * 0.12, H * 0.95, W * 0.35, H * 0.30, 0.55)
    img = np.zeros((H, W, 3), np.float32)
    img += g1[..., None] * np.array([58, 30, 14], np.float32)
    img += g2[..., None] * np.array([34, 20, 12], np.float32)
    img += np.random.default_rng(3).normal(0, 1.6, (H, W, 1)).astype(np.float32)  # fine grain (no banding)
    Image.fromarray(img.clip(0, 255).astype(np.uint8), "RGB").save(path)
    return path


def overlay_args(elements: list[Element], fonts: Path, work: Path, first_input: int) -> tuple[list[str], str, str]:
    inputs, parts = [], []
    last = "[0:v]"
    for k, el in enumerate(elements):
        png = work / f"txt_{k:03d}.png"
        X, Y = render(el, fonts, png)
        d = max(0.2, el.t1 - el.t0)
        inputs += ["-loop", "1", "-t", f"{d:.3f}", "-i", str(png)]
        idx = first_input + k
        fd = min(el.fade, d / 3)
        parts.append(f"[{idx}:v]format=rgba,fade=t=in:st=0:d={fd:.2f}:alpha=1,fade=t=out:st={d - fd:.3f}:d={fd:.2f}:alpha=1,"
                     f"setpts=PTS-STARTPTS+{el.t0:.3f}/TB[t{k}]")
        parts.append(f"{last}[t{k}]overlay={X}:{Y}:eof_action=pass[o{k}]")
        last = f"[o{k}]"
    return inputs, ";".join(parts), last
