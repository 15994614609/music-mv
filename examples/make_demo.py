"""生成演示素材：一段 120 BPM 的测试音乐 + 6 张封面图 + 示例歌词。

用法：python examples/make_demo.py
生成到 examples/demo_assets/，然后用：
    python -m mvgen -a examples/demo_assets/demo_song.mp3 \
        -i examples/demo_assets/covers -l examples/demo_assets/demo.lrc \
        -o examples/demo_mv.mp4 -s 1280x720
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
OUT = HERE / "demo_assets"
SR = 44100
BPM = 120
BARS = 20
BEAT = 60.0 / BPM
DUR = BAR = BEAT * 4 * BARS


def env(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = np.exp(-t / max(decay, 1e-4))
    return a * d


def kick() -> np.ndarray:
    n = int(0.30 * SR)
    t = np.arange(n) / SR
    f = 110 * np.exp(-t / 0.035) + 45
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.11)


def snare(rng) -> np.ndarray:
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    # 简易带通：一阶差分压低频 + 轻微平滑
    noise = np.diff(noise, prepend=0.0) * 0.6 + noise * 0.4
    body = np.sin(2 * np.pi * 190 * t) * 0.5
    return (noise * 0.8 + body) * env(n, 0.001, 0.055)


def hat(rng) -> np.ndarray:
    n = int(0.06 * SR)
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0)
    return noise * env(n, 0.0005, 0.010) * 0.5


def build_song() -> np.ndarray:
    rng = np.random.default_rng(2024)
    total = int(DUR * SR) + SR
    buf = np.zeros(total, dtype=np.float32)
    k, s, h = kick(), snare(rng), hat(rng)

    def add(sig, at):
        i = int(at * SR)
        n = min(sig.size, total - i)
        buf[i:i + n] += sig[:n].astype(np.float32)

    # 鼓组
    for bar in range(BARS):
        for beat in range(4):
            t = bar * BEAT * 4 + beat * BEAT
            add(k, t)
            if beat in (1, 3):
                add(s, t)
            for half in (0, 0.5):
                add(h, t + half * BEAT)

    # 和弦 pad + 简单旋律
    chords = [(220.0, 261.63, 329.63), (196.0, 246.94, 293.66),
              (174.61, 220.0, 261.63), (196.0, 246.94, 293.66)]
    for bar in range(BARS):
        t0 = bar * BEAT * 4
        n = int(BEAT * 4 * SR)
        tt = np.arange(n) / SR
        e = np.clip(tt / 0.25, 0, 1) * np.exp(-tt / 2.2)
        chord = np.zeros(n, dtype=np.float32)
        for f in chords[bar % 4]:
            chord += np.sin(2 * np.pi * f * tt).astype(np.float32) * 0.13
        add(chord * e.astype(np.float32), t0)

        # 旋律：每小节 4 个音
        scale = [440.0, 523.25, 587.33, 659.25, 783.99]
        for b in range(4):
            f = scale[(bar * 3 + b * 2) % len(scale)] / 2
            nt = int(BEAT * 0.8 * SR)
            ttt = np.arange(nt) / SR
            sig = np.sin(2 * np.pi * f * ttt) * env(nt, 0.01, 0.16) * 0.18
            add(sig.astype(np.float32), t0 + b * BEAT)

    buf = buf[: int(DUR * SR)]
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = (buf / peak * 0.9).astype(np.float32)
    # 首尾 0.8s 淡入淡出
    f = int(0.8 * SR)
    buf[:f] *= np.linspace(0, 1, f, dtype=np.float32)
    buf[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return buf


def make_covers(n: int = 6, size=(1600, 900)) -> list[Path]:
    """抽象视觉底图，三种构图轮换，让切镜时有画面反差：

    0 中心光环（径向渐变 + 同心圆）
    1 斜向色块（大三角 + 边框）
    2 扫描条纹（水平细线 + 亮带）
    """
    OUT.mkdir(parents=True, exist_ok=True)
    folder = OUT / "covers"
    folder.mkdir(exist_ok=True)
    palettes = [
        ((8, 10, 26), (236, 72, 110), (255, 170, 200)),
        ((5, 26, 28), (45, 212, 191), (150, 255, 240)),
        ((30, 10, 6), (249, 115, 22), (255, 205, 120)),
        ((12, 8, 30), (139, 92, 246), (200, 180, 255)),
        ((6, 16, 34), (56, 189, 248), (170, 225, 255)),
        ((26, 8, 18), (236, 72, 153), (255, 180, 210)),
    ]
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    paths = []
    for i in range(n):
        c0, c1, c2 = palettes[i % len(palettes)]
        rng = np.random.default_rng(500 + i)
        kind = i % 3

        fx = w * rng.uniform(0.18, 0.82)
        fy = h * rng.uniform(0.18, 0.72)
        d = np.sqrt((xx - fx) ** 2 + (yy - fy) ** 2) / (0.58 * max(w, h))
        t = np.clip(d, 0, 1)[..., None] ** 0.85
        base = np.array(c1, dtype=np.float32) * (1 - t) + np.array(c0, dtype=np.float32) * t
        glow = np.exp(-(d ** 2) * 2.4)[..., None]
        base = base * (0.52 + 0.48 * glow) + np.array(c2, dtype=np.float32) * glow * 0.20
        base = np.clip(base, 0, 255)
        img = Image.fromarray(base.astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(1.6))

        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dl = ImageDraw.Draw(layer)
        solid = tuple(int(v) for v in c2)

        if kind == 0:
            cx0, cy0 = int(fx), int(fy)
            for k in range(int(rng.integers(4, 7))):
                rad = int((0.09 + 0.10 * k) * max(w, h) * rng.uniform(0.85, 1.15))
                a = int(125 - 16 * k)
                if a <= 8:
                    break
                dl.ellipse([cx0 - rad, cy0 - rad, cx0 + rad, cy0 + rad],
                           outline=solid + (a,), width=int(rng.integers(2, 4)))

        elif kind == 1:
            # 斜向大三角色块
            sk = rng.uniform(0.25, 0.55)
            pts = [(0, h), (w * sk, h), (0, h * rng.uniform(0.15, 0.5))]
            dl.polygon(pts, fill=tuple(int(v) for v in c1) + (70,))
            dl.line(pts + [pts[0]], fill=solid + (150,), width=3)
            sk2 = rng.uniform(0.55, 0.9)
            pts2 = [(w, 0), (w * sk2, 0), (w, h * rng.uniform(0.4, 0.85))]
            dl.polygon(pts2, fill=solid + (55,))
            dl.line(pts2 + [pts2[0]], fill=solid + (120,), width=2)
            for _ in range(3):
                x0 = int(rng.integers(0, w))
                dl.line([(x0, h), (x0 + int(h * 0.5), 0)],
                        fill=(255, 255, 255, int(rng.integers(14, 30))), width=1)

        else:
            # 扫描条纹
            step = int(rng.integers(16, 26))
            for y in range(0, h, step):
                a = int(rng.integers(8, 20))
                dl.line([(0, y), (w, y)], fill=(255, 255, 255, a), width=1)
            band_y = int(h * rng.uniform(0.3, 0.7))
            band = Image.new("RGBA", (w, int(h * 0.10)), solid + (60,))
            layer.alpha_composite(band, (0, band_y))
            dl.line([(0, band_y), (w, band_y)], fill=solid + (170,), width=2)

        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

        d2 = ImageDraw.Draw(img, "RGBA")
        step = int(rng.integers(70, 120))
        for x in range(0, w, step):
            d2.line([(x, 0), (x, h)], fill=(255, 255, 255, 8), width=1)

        # 底部压暗，给字幕留干净区域
        grad = np.linspace(0, 1, int(h * 0.35), dtype=np.float32) ** 2
        arr = np.asarray(img, dtype=np.float32)
        arr[-grad.size:] *= (1 - 0.45 * grad)[:, None, None]
        arr += rng.normal(0, 2.6, arr.shape).astype(np.float32) * np.array([1, 0.95, 1.08], np.float32)

        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        p = folder / f"cover_{i + 1:02d}.jpg"
        img.save(p, quality=92, optimize=True)
        paths.append(p)

    for old in folder.glob("cover_*.png"):
        old.unlink()
    return paths


def make_lyrics() -> Path:
    lines = [
        (2.0, "夜色把城市调成了静音"),
        (6.0, "霓虹在车窗上一格一格地走"),
        (10.0, "我数着心跳 一二三四"),
        (14.0, "踩在鼓点上 谁也不回头"),
        (18.0, "风穿过立交桥的缝隙"),
        (22.0, "把你的名字吹得很轻"),
        (26.0, "这一路 灯一盏盏亮起"),
        (30.0, "像替我 记得来的方向"),
        (34.0, "再快一点 再亮一点"),
        (38.0, "让今晚 不留下空白"),
    ]
    p = OUT / "demo.lrc"
    body = "\n".join(f"[{int(t // 60):02d}:{t % 60:05.2f}]{s}" for t, s in lines)
    p.write_text("[ti:夜色行进]\n[ar:mvgen demo]\n" + body + "\n", encoding="utf-8")
    return p


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("合成音乐 ...")
    song = build_song()
    wav = OUT / "demo_song.wav"
    from scipy.io import wavfile
    wavfile.write(wav, SR, (song * 32767).astype(np.int16))

    mp3 = OUT / "demo_song.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                    "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3)], check=True)
    wav.unlink(missing_ok=True)
    print(f"  -> {mp3}  ({mp3.stat().st_size / 1024:.0f} KB)")

    print("生成封面 ...")
    covers = make_covers()
    print(f"  -> {len(covers)} 张，{covers[0].parent}")

    lrc = make_lyrics()
    print(f"  -> {lrc}")
    print(f"素材就绪，时长 {DUR:.0f}s，{BPM} BPM")
    return 0


if __name__ == "__main__":
    sys.exit(main())
