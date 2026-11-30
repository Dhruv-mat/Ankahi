"""Text layer for the demo video: glass-style cards, captions and labels rendered with PIL (Inter), overlaid by ffmpeg.

Each element is a small RGBA PNG placed at (x, y) between t0 and t1 with 0.35 s alpha fades. Design: pure black
background, frosted-glass panels (translucent fill, thin light border, soft top highlight, rounded corners), left-aligned
editorial layout with a teal eyebrow label, cream headline and softer body text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

CREAM = (243, 235, 226)
TEAL = (111, 183, 174)
MUTED = (243, 235, 226, 150)


def _font(fonts: Path, weight: str, size: int, devanagari: bool = False) -> ImageFont.FreeTypeFont:
    if devanagari:
        return ImageFont.truetype("C:/Windows/Fonts/Nirmala.ttc", size, index=1 if weight in ("SemiBold", "Bold") else 0)
    return ImageFont.truetype(str(fonts / f"Inter-{weight}.ttf"), size)


@dataclass
class Run:
    text: str
    size: int
    weight: str = "Regular"
    color: tuple = CREAM
    tracking: float = 0.0  # extra px between letters (used for eyebrow labels)
    gap_after: int = 14
    deva: bool = False


@dataclass
class Element:
    t0: float
    t1: float
    runs: list[Run]
    x: int | None = None  # left edge (None = centred horizontally)
    y: int | None = None  # top edge (None = vertically centred); negative = distance of the BOTTOM from the frame bottom
    align: str = "left"
    max_w: int = 1500
    pad: tuple[int, int] = (56, 44)
    radius: int = 30
    glass: bool = True
    fill_a: int = 34
    chip_dot: bool = False
    fade: float = 0.35
    png: Path | None = field(default=None)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, tracking: float) -> list[str]:
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if _width(draw, t, font, tracking) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _width(draw, text, font, tracking) -> float:
    if not tracking:
        return draw.textlength(text, font=font)
    return sum(draw.textlength(c, font=font) for c in text) + tracking * max(0, len(text) - 1)


def _draw_text(draw, xy, text, font, fill, tracking):
    x, y = xy
    if not tracking:
        draw.text((x, y), text, font=font, fill=fill)
        return
    for c in text:
        draw.text((x, y), c, font=font, fill=fill)
        x += draw.textlength(c, font=font) + tracking


def render(el: Element, fonts: Path, out: Path, W: int = 1920, H: int = 1080) -> tuple[int, int]:
    """Render one element to a tight RGBA PNG; returns its (x, y) position on the frame."""
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    blocks = []  # (lines, font, run)
    content_w = 0
    content_h = 0
    for r in el.runs:
        f = _font(fonts, r.weight, r.size, r.deva)
        lines = _wrap(probe, r.text, f, el.max_w, r.tracking)
        lh = round(r.size * 1.28)
        blocks.append((lines, f, r, lh))
        content_w = max(content_w, max(_width(probe, ln, f, r.tracking) for ln in lines))
        content_h += lh * len(lines) + r.gap_after
    content_h -= blocks[-1][2].gap_after if blocks else 0
    px, py = el.pad
    if el.chip_dot:
        px_left = px + 26
    else:
        px_left = px
    w = int(content_w + px_left + px)
    h = int(content_h + 2 * py)
    m = 40  # room for the soft shadow
    im = Image.new("RGBA", (w + 2 * m, h + 2 * m), (0, 0, 0, 0))
    if el.glass:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([m, m + 8, m + w, m + h + 8], el.radius, fill=(0, 0, 0, 150))
        im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(18)))
        glass = Image.new("RGBA", im.size, (0, 0, 0, 0))
        g = ImageDraw.Draw(glass)
        g.rounded_rectangle([m, m, m + w, m + h], el.radius, fill=(255, 255, 255, el.fill_a))
        # soft top highlight (glass sheen)
        hl = Image.new("RGBA", im.size, (0, 0, 0, 0))
        hd = ImageDraw.Draw(hl)
        for i in range(h // 2):
            a = int(26 * (1 - i / (h / 2)) ** 2)
            hd.line([(m, m + i), (m + w, m + i)], fill=(255, 255, 255, a))
        mask = Image.new("L", im.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle([m, m, m + w, m + h], el.radius, fill=255)
        hl.putalpha(Image.composite(hl.getchannel("A"), Image.new("L", im.size, 0), mask))
        glass = Image.alpha_composite(glass, hl)
        g = ImageDraw.Draw(glass)
        g.rounded_rectangle([m, m, m + w, m + h], el.radius, outline=(255, 255, 255, 46), width=2)
        im = Image.alpha_composite(im, glass)
    d = ImageDraw.Draw(im)
    if el.chip_dot:
        cy = m + h // 2
        d.ellipse([m + px - 2, cy - 7, m + px + 12, cy + 7], fill=TEAL + (255,))
    y = m + py
    for lines, f, r, lh in blocks:
        col = r.color if len(r.color) == 4 else r.color + (255,)
        for ln in lines:
            lw = _width(d, ln, f, r.tracking)
            if el.align == "center":
                x = m + (w - lw) / 2
            else:
                x = m + px_left
            asc = f.getbbox("Hg")[1]
            _draw_text(d, (x, y - asc * 0.15), ln, f, col, r.tracking)
            y += lh
        y += r.gap_after
    im.save(out)
    X = (W - w) // 2 - m if el.x is None else el.x - m
    if el.y is None:
        Y = (H - h) // 2 - m
    elif el.y < 0:
        Y = H + el.y - h - m
    else:
        Y = el.y - m
    return X, Y


def overlay_args(elements: list[Element], fonts: Path, work: Path, first_input: int) -> tuple[list[str], str, str]:
    """ffmpeg inputs + filter chain overlaying all elements onto [0:v]; returns (inputs, chain, last_label)."""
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
