"""渲染：低分辨率像素画布逐帧合成 → 最近邻放大 → ffmpeg 编码 + 混音。

三个要点：
1. 字幕在**低分辨率画布上**绘制再做二值化，所以放大后是方块像素字，不是清晰字体。
2. 场景切换用**块状溶解**（8px 方块按随机顺序换上新画面），比淡入淡出更像 8bit 转场。
3. 音频用原文件直接 mux，不重采样、不转码音频流以外的内容。
"""
from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pixelart import Scene
from .scenes import SceneSpec, build_spec, dress_stages, fallback_specs, spec_seed

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class Slot:
    start: float
    end: float
    spec: SceneSpec


# ---------------------------------------------------------------- 时间轴
def build_timeline(lines, duration: float, beat) -> list[Slot]:
    """把歌词行变成"哪段时间显示哪个场景"。没有歌词就按拍轮换意象。"""
    if not lines:
        beat_len = 60.0 / max(beat.bpm, 1e-6)
        seg = beat_len * 8
        n = max(1, int(math.ceil(duration / seg)))
        specs = fallback_specs(n)
        return [Slot(i * seg, min(duration, (i + 1) * seg), specs[i]) for i in range(n)]

    slots: list[Slot] = []
    seen: dict[str, int] = {}
    prev_end = 0.0
    for i, ln in enumerate(lines):
        text = ln.text.strip()
        if not text:
            continue
        # 同一句重复出现（副歌）：换一个构图变体，避免二次出现时画面一模一样
        v = seen.get(text, 0)
        seen[text] = v + 1
        spec = build_spec(text, variant=v)
        start = max(0.0, ln.start)
        end = max(start + 0.4, ln.end)
        if i == 0 and start > 0.5:
            start = 0.0          # 前奏直接用它开场，不切成两段相同场景
        slots.append(Slot(start, end, spec))
        prev_end = end

    # 没写明场景的句子，按所在段落补天空/地点（不然整首歌一个景）
    mids = [(s.start + s.end) / 2 for s in slots]
    for slot, spec in zip(slots, dress_stages([s.spec for s in slots], mids, duration)):
        slot.spec = spec

    # 行间空隙归上一行，末句延到结尾
    for i in range(len(slots) - 1):
        slots[i].end = max(slots[i].end, min(slots[i + 1].start, duration))
    if slots:
        slots[-1].end = duration
    return slots


def scale_timeline(lines, duration: float, beat):
    """无时间轴的纯文本歌词：按字数估演唱时长，并把它对齐到拍点上。"""
    beat_len = 60.0 / max(beat.bpm, 1e-6)
    t = 0.0
    out = []
    for text in lines:
        n = len(text)
        beats = max(2, int(math.ceil(n / 4.2 / beat_len)))   # 约 4.2 字/秒
        end = t + beats * beat_len
        out.append((t, end, text))
        t = end
    if t <= 0:
        return out
    k = duration / t
    return [(a * k, b * k, s) for a, b, s in out]


# ---------------------------------------------------------------- 像素字幕
def wrap_pixel(text: str, font: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if font.getlength(cur + ch) > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines[:2] if len(lines) <= 2 else [lines[0], "".join(lines[1:])]


def draw_pixel_lyric(img: Image.Image, text: str,
                     font: ImageFont.FreeTypeFont,
                     color: tuple[int, int, int],
                     outline: tuple[int, int, int]) -> None:
    """在小画布上画字 → 阈值二值化 → 以纯色 paste。保证没有半透明边缘。"""
    W, H = img.size
    rows = wrap_pixel(text, font, W * 0.92)
    if not rows:
        return

    lh = int(font.size * 1.32)
    total_h = lh * len(rows)
    y0 = int(H * 0.90) - total_h

    outer = Image.new("L", (W, H), 0)
    inner = Image.new("L", (W, H), 0)
    d_out, d_in = ImageDraw.Draw(outer), ImageDraw.Draw(inner)
    for i, row in enumerate(rows):
        w = font.getlength(row)
        x = (W - w) / 2
        y = y0 + i * lh
        d_out.text((x, y), row, font=font, fill=255, stroke_width=1, stroke_fill=255)
        d_in.text((x, y), row, font=font, fill=255)

    m_out = np.where(np.asarray(outer) > 90, 255, 0).astype(np.uint8)
    m_in = np.where(np.asarray(inner) > 90, 255, 0).astype(np.uint8)
    img.paste(outline, (0, 0), Image.fromarray(m_out, "L"))
    img.paste(color, (0, 0), Image.fromarray(m_in, "L"))


# ---------------------------------------------------------------- 转场
def block_dissolve(a: Image.Image, b: Image.Image, p: float, block: int,
                   seed: int) -> Image.Image:
    """按方块随机顺序把 a 换成 b，p=1 全换。"""
    ax, bx = np.asarray(a), np.asarray(b)
    h, w = ax.shape[:2]
    gh, gw = h // block + 1, w // block + 1
    m = np.random.default_rng(seed).random((gh, gw)) < p
    mask = np.repeat(np.repeat(m, block, axis=0), block, axis=1)[:h, :w]
    return Image.fromarray(np.where(mask[..., None], bx, ax))


# ---------------------------------------------------------------- 编码
def pick_encoder(size: tuple[int, int], fps: int) -> tuple[str, list[str]]:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True).stdout
    except Exception:
        out = ""
    if "libx264" in out:
        return "libx264", ["-preset", "veryfast", "-crf", "20"]
    if "libopenh264" in out:
        mbps = max(2.0, size[0] * size[1] * fps * 0.09 / 1e6)
        return "libopenh264", ["-b:v", f"{mbps:.1f}M"]
    if "h264_nvenc" in out:
        return "h264_nvenc", ["-preset", "p4", "-cq", "22"]
    return "mpeg4", ["-q:v", "3"]


def internal_size(w: int, h: int, px_h: int | None) -> tuple[int, int]:
    px_h = px_h or max(96, h // 4)
    px_h = max(72, min(px_h, h))
    px_w = max(64, int(round(px_h * w / h)))
    return px_w, px_h


def render(slots: list[Slot], audio: Path, out: Path, size: tuple[int, int],
           fps: int, duration: float, beat,
           lyrics=None, palette: str | None = None,
           px_h: int | None = None, show_lyrics: bool = True,
           fade_in: float = 0.5, fade_out: float = 1.4,
           progress=None) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("未找到 ffmpeg")

    w, h = size
    iw, ih = internal_size(w, h, px_h)
    total = max(1, int(round(duration * fps)))
    trans = 0.14                      # 转场时长（秒）
    block = max(4, iw // 40)

    scenes: dict[str, Scene] = {}
    for s in slots:
        if s.spec.key not in scenes:
            scenes[s.spec.key] = Scene(s.spec, iw, ih, palette)

    font = load_font(max(9, int(ih * 0.074)))
    pal = next(iter(scenes.values())).P
    text_col, out_col = pal["text"], pal["outline"]

    out.parent.mkdir(parents=True, exist_ok=True)
    enc, enc_args = pick_encoder(size, fps)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", enc, *enc_args, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    si = 0
    beats = beat.beats
    strengths = beat.strengths
    last_pct = -1
    fade_mask = None

    try:
        for i in range(total):
            t = i / fps
            while si + 1 < len(slots) and t >= slots[si].end:
                si += 1
            slot = slots[si]

            # 节拍能量：取最近一拍，按指数衰减
            energy = 0.0
            k = int(np.searchsorted(beats, t, side="right")) - 1
            if 0 <= k < len(beats):
                dt = t - beats[k]
                if dt < 0.35:
                    energy = float(strengths[k]) * math.exp(-dt / 0.12)

            # 底部频谱条在字幕下面挤成一排色块，成片里关掉更干净
            cur = scenes[slot.spec.key].render(t, energy, bars=False)

            # 进入本场景的前 trans 秒：和上一个场景做块状溶解
            if si > 0 and (t - slot.start) < trans:
                prev = scenes[slots[si - 1].spec.key].render(t, energy, bars=False)
                cur = block_dissolve(prev, cur, (t - slot.start) / trans,
                                     block, seed=spec_seed(slot.spec) & 0xFFFF)

            # 字幕（在小画布上，随后一起放大 → 天然像素字）
            if show_lyrics and lyrics:
                from mvgen.lyrics import pick
                txt, alpha = pick(lyrics, t)
                if txt and alpha > 0.05:
                    draw_pixel_lyric(cur, txt, font, text_col, out_col)

            frame = cur.resize(size, Image.NEAREST)

            arr = np.asarray(frame, dtype=np.float32)
            g = 1.0
            if fade_in > 0 and t < fade_in:
                g = min(g, t / fade_in)
            if fade_out > 0 and t > duration - fade_out:
                g = min(g, max(0.0, (duration - t) / fade_out))
            if g < 1.0:
                arr *= g
            proc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())

            if progress and total > 1:
                pct = int(i * 100 / total)
                if pct != last_pct and pct % 10 == 0:
                    last_pct = pct
                    progress(pct)

        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "ignore")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg 编码失败（code {rc}）：{err[-600:]}")
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg 管道中断：{err[-600:]}")
    finally:
        if proc.poll() is None:
            proc.kill()

    return out
