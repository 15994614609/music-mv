"""渲染：逐帧用 Pillow 合成画面，通过管道喂给 ffmpeg 编码 + 混音。"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .beats import BeatInfo
from .effects import (KenBurns, draw_lyric, load_font, make_grain,
                      make_vignette, zoom_center)
from .lyrics import LyricLine, pick
from .plan import Shot

STYLES = {
    "cinematic": dict(vignette=0.34, grain=4.0, flash=0.50, pulse=0.020, beat_pulse=0.012),
    "pulse":     dict(vignette=0.22, grain=2.5, flash=0.72, pulse=0.034, beat_pulse=0.020),
    "minimal":   dict(vignette=0.12, grain=0.0, flash=0.00, pulse=0.010, beat_pulse=0.006),
}


def parse_size(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().split("x")
        w, h = int(w), int(h)
    except Exception:
        raise SystemExit("尺寸格式应为 宽x高，例如 1920x1080")
    if w < 320 or h < 240 or w % 2 or h % 2:
        raise SystemExit("尺寸需 ≥320x240 且为偶数")
    return w, h


def _pick_encoder(size: tuple[int, int], fps: int) -> tuple[str, list[str]]:
    """按可用编码器自动降级：libx264 → libopenh264 → mpeg4。"""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True).stdout
    except Exception:
        out = ""
    if "libx264" in out:
        return "libx264", ["-preset", "veryfast", "-crf", "19"]
    if "libopenh264" in out:
        mbps = max(2.0, size[0] * size[1] * fps * 0.10 / 1e6)
        return "libopenh264", ["-b:v", f"{mbps:.1f}M"]
    if "h264_nvenc" in out:
        return "h264_nvenc", ["-preset", "p4", "-cq", "21"]
    return "mpeg4", ["-q:v", "3"]


def render(shots: list[Shot], audio: Path, out: Path, size: tuple[int, int],
           fps: int, duration: float, beat: BeatInfo,
           lyrics: list[LyricLine] | None = None,
           style: str = "cinematic",
           fade_in: float = 0.7, fade_out: float = 1.6,
           progress=None) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("未找到 ffmpeg")

    cfg = STYLES.get(style, STYLES["cinematic"])
    w, h = size
    total = max(1, int(round(duration * fps)))

    cache: dict[str, KenBurns] = {}
    for s in shots:
        key = str(s.image)
        if key not in cache:
            cache[key] = KenBurns(s.image, size)

    vig = make_vignette(size, cfg["vignette"]) if cfg["vignette"] > 0 else None
    grains = make_grain(size, 8, cfg["grain"]) if cfg["grain"] > 0 else None
    font = load_font(max(24, int(h * 0.043)))

    out.parent.mkdir(parents=True, exist_ok=True)
    enc, enc_args = _pick_encoder(size, fps)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", enc, *enc_args, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    si = 0
    rng = np.random.default_rng(99)
    beats = beat.beats
    last_pct = -1

    try:
        for i in range(total):
            t = i / fps
            while si + 1 < len(shots) and t >= shots[si].end:
                si += 1
            shot = shots[si]
            dur = max(shot.duration, 1e-3)
            p = min(1.0, max(0.0, (t - shot.start) / dur))

            frame = cache[str(shot.image)].frame(p, shot.motion)

            # ---- 节拍脉冲 ----
            amp = 0.0
            k = int(np.searchsorted(beats, t, side="right")) - 1
            if 0 <= k < len(beats):
                dt = t - beats[k]
                if dt < 0.22:
                    amp += cfg["beat_pulse"] * float(beat.strengths[k]) * np.exp(-dt / 0.075)
            amp += cfg["pulse"] * np.exp(-max(0.0, t - shot.start) / 0.10) if t - shot.start < 0.3 else 0.0
            if amp > 0.004:
                frame = zoom_center(frame, float(min(amp, 0.06)))

            arr = np.asarray(frame, dtype=np.float32)

            # ---- 暗角 + 颗粒 ----
            if vig is not None:
                arr *= vig
            if grains is not None:
                arr += grains[i % len(grains)]

            # ---- 切镜闪白 ----
            if cfg["flash"] > 0 and t - shot.start < 0.16:
                a = cfg["flash"] * np.exp(-(t - shot.start) / 0.045)
                if not shot.is_beat_cut:
                    a *= 0.55
                if a > 0.01:
                    arr = arr * (1 - a) + 255.0 * a

            # ---- 首尾淡入淡出 ----
            g = 1.0
            if fade_in > 0 and t < fade_in:
                g = min(g, t / fade_in)
            if fade_out > 0 and t > duration - fade_out:
                g = min(g, max(0.0, (duration - t) / fade_out))
            if g < 1.0:
                arr *= g

            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

            # ---- 歌词 ----
            if lyrics:
                txt, alpha = pick(lyrics, t)
                if alpha > 0.01:
                    img = draw_lyric(img, txt, alpha, font)

            proc.stdin.write(img.tobytes())

            if progress and total > 1:
                pct = int(i * 100 / total)
                if pct != last_pct and pct % 5 == 0:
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


def probe_duration(path: Path) -> float:
    from .audio import duration
    return duration(path)
