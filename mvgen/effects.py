"""画面处理：Ken Burns 运镜、节拍脉冲、闪白、暗角、颗粒、字幕。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def cover_resize(im: Image.Image, size: tuple[int, int]) -> Image.Image:
    """等比缩放并居中裁剪，填满目标尺寸（不拉伸变形）。"""
    tw, th = size
    w, h = im.size
    s = max(tw / w, th / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    im = im.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - tw) // 2, (nh - th) // 2
    return im.crop((left, top, left + tw, top + th))


def _ease(p: float) -> float:
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


class KenBurns:
    """把一张静图变成一段缓慢推拉摇的镜头。"""

    def __init__(self, path: str | Path, out_size: tuple[int, int], oversample: float = 1.28):
        self.out = out_size
        src = Image.open(path).convert("RGB")
        self.img = cover_resize(src, (int(out_size[0] * oversample), int(out_size[1] * oversample)))
        self.W, self.H = self.img.size

    def frame(self, progress: float, motion: str, jitter: float = 0.0) -> Image.Image:
        p = _ease(progress)
        z0, z1, dx0, dx1, dy0, dy1 = {
            "zoom_in":  (1.00, 1.16, 0.0, 0.0, 0.0, 0.0),
            "zoom_out": (1.16, 1.00, 0.0, 0.0, 0.0, 0.0),
            "pan_lr":   (1.12, 1.12, -1.0, 1.0, 0.0, 0.0),
            "pan_rl":   (1.12, 1.12, 1.0, -1.0, 0.0, 0.0),
            "tilt_up":  (1.12, 1.12, 0.0, 0.0, 1.0, -1.0),
            "tilt_down": (1.12, 1.12, 0.0, 0.0, -1.0, 1.0),
        }.get(motion, (1.00, 1.14, 0.0, 0.0, 0.0, 0.0))

        s = z0 + (z1 - z0) * p
        w, h = self.W / s, self.H / s
        dx = (dx0 + (dx1 - dx0) * p + jitter) * (self.W - w) / 2
        dy = (dy0 + (dy1 - dy0) * p) * (self.H - h) / 2
        cx, cy = self.W / 2 + dx, self.H / 2 + dy

        x0 = min(max(cx - w / 2, 0), self.W - w)
        y0 = min(max(cy - h / 2, 0), self.H - h)
        crop = self.img.crop((int(x0), int(y0), int(x0 + w), int(y0 + h)))
        return crop.resize(self.out, Image.LANCZOS)


def zoom_center(img: Image.Image, amount: float) -> Image.Image:
    """整体居中放大（节拍脉冲用），amount 很小（0.01~0.04）。"""
    if amount < 0.004:
        return img
    w, h = img.size
    nw, nh = int(w * (1 + amount)), int(h * (1 + amount))
    big = img.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - w) // 2, (nh - h) // 2
    return big.crop((left, top, left + w, top + h))


def make_vignette(size: tuple[int, int], strength: float = 0.34) -> np.ndarray:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2) / np.sqrt(2)
    mask = 1.0 - strength * np.clip((r - 0.42) / 0.58, 0, 1) ** 1.6
    return mask[..., None].astype(np.float32)


def make_grain(size: tuple[int, int], frames: int = 8, amount: float = 4.0) -> list[np.ndarray]:
    rng = np.random.default_rng(1234)
    w, h = size
    return [rng.normal(0, amount, (h, w, 1)).astype(np.float32) for _ in range(frames)]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        trial = cur + ch
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def draw_lyric(base: Image.Image, text: str, alpha: float, font) -> Image.Image:
    """底部居中歌词，带描边 + 半透明底衬，alpha 控制淡入淡出。"""
    if alpha <= 0.01 or not text.strip():
        return base
    img = base.convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = img.size
    lines = wrap_text(d, text, font, int(w * 0.78))
    lh = int(font.size * 1.42)
    total_h = lh * len(lines)
    y = int(h * 0.88) - total_h // 2

    a = int(255 * alpha)
    pad = int(font.size * 0.45)
    d.rounded_rectangle(
        [(int(w * 0.5) - int(w * 0.40), y - pad),
         (int(w * 0.5) + int(w * 0.40), y + total_h + pad - int(font.size * 0.25))],
        radius=int(font.size * 0.4), fill=(0, 0, 0, int(110 * alpha)),
    )
    for i, line in enumerate(lines):
        tw = d.textlength(line, font=font)
        d.text((w / 2 - tw / 2, y + i * lh), line, font=font,
               fill=(255, 255, 255, a),
               stroke_width=max(2, font.size // 14),
               stroke_fill=(0, 0, 0, int(200 * alpha)))
    return Image.alpha_composite(img, layer).convert("RGB")
