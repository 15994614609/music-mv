"""像素画引擎：在低分辨率画布上逐像素绘制场景，最后最近邻放大。

设计原则：
1. **只用固定调色板里的颜色**，不做 alpha 混合、不做抗锯齿——
   这样出来的就是真像素画，不是"低清照片"。
2. **分静态层 + 动态层**：天空/山/楼/海这些一次画好（base），
   每帧只重画星星闪烁、波光、雨雪、人物、频谱条。
3. **构图由歌词决定**：地点选地平线高度和远景，物件决定中景有什么，
   天气决定粒子，人物词决定要不要画小人剪影。
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .scenes import DAWN, DAY, DUSK, NIGHT, SceneSpec, spec_seed


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float):
    """两个调色板色之间取中间值，用来做"同一色系里再分一档"的过渡色。"""
    return tuple(int(round(a[i] * (1 - t) + b[i] * t)) for i in range(3))


def _p(**kw):
    """把 hex 字符串批量转 RGB，列表也转。"""
    out = {}
    for k, v in kw.items():
        out[k] = [rgb(x) for x in v] if isinstance(v, list) else rgb(v)
    return out


# ---------------------------------------------------------------- 调色板
# 每个天空类型一套 12~18 色。颜色数量少、层次分明是像素风的关键。

PALETTES: dict[str, dict] = {
    NIGHT: _p(
        sky=["#080a1c", "#0d1128", "#131836", "#1a2145", "#232b55", "#2d3766"],
        sun="#e6e9f7", glow="#3a4372",
        far="#141833", mid="#0b0e20", near="#04050c",
        water=["#1b2450", "#141b3c", "#0e1329"],
        light="#f6d47c", accent="#5fe0cf",
        text="#ffffff", outline="#050510",
        extra=["#8f9bd4", "#c9d2f5"],
        skin="#c9a692", hair="#171021", sand="#35304a",
    ),
    DUSK: _p(
        sky=["#211741", "#33214c", "#4c2a55", "#70355a", "#9e4453", "#d0644a"],
        sun="#ffd07a", glow="#f08a45",
        far="#2a1c3c", mid="#180f24", near="#08050f",
        water=["#3b2a52", "#2b1f3e", "#1d1529"],
        light="#ffd07a", accent="#ff7d9c",
        text="#fffaf2", outline="#0a0610",
        extra=["#b46a7c", "#e39a6e"],
        skin="#f0c49b", hair="#241522", sand="#5b3f4b",
    ),
    DAWN: _p(
        sky=["#2b2452", "#43356b", "#634780", "#8d5d87", "#bd7d8a", "#e8a894"],
        sun="#fff4c8", glow="#ffc79a",
        far="#3a2f52", mid="#231c33", near="#0d0913",
        water=["#4a3c62", "#372c4a", "#251d33"],
        light="#fff0b8", accent="#9fe8d8",
        text="#ffffff", outline="#0b0812",
        extra=["#c98f9a", "#f0c0a8"],
        skin="#f7d3b4", hair="#2a1c2a", sand="#8f6f66",
    ),
    DAY: _p(
        sky=["#2b78c8", "#3f8dd6", "#57a3e2", "#74b9ec", "#95cdf3", "#bcdef9"],
        sun="#fffbd0", glow="#ffe9a0",
        far="#5b8fb8", mid="#3d6f96", near="#1d3b52",
        water=["#2f7fb8", "#256a9c", "#1b5480"],
        light="#fff8c8", accent="#ff8a5c",
        text="#ffffff", outline="#0a2233",
        extra=["#a8d4f0", "#e8f6ff"],
        skin="#f5c9a0", hair="#2b1c1a", sand="#c9ad86",
    ),
}

# 风格变体：整体替换色值，保留结构
PALETTES["gameboy"] = _p(
    sky=["#0b2410", "#123318", "#1a4520", "#245a28", "#306b30"],
    sun="#9bbc0f", glow="#4a7a20",
    far="#0f2e12", mid="#0a1f0c", near="#050f06",
    water=["#1a4520", "#123318"],
    light="#8bac0f", accent="#9bbc0f",
    text="#d8f0a0", outline="#050f06",
    extra=["#4a7a20", "#6b9a28"],
    skin="#8bac0f", hair="#0b2410", sand="#2f4a20",
)

PALETTES["mono"] = _p(
    sky=["#0c0c0c", "#161616", "#222222", "#313131", "#424242", "#555555"],
    sun="#e8e8e8", glow="#4a4a4a",
    far="#242424", mid="#181818", near="#080808",
    water=["#2a2a2a", "#1e1e1e", "#141414"],
    light="#dddddd", accent="#ffffff",
    text="#ffffff", outline="#000000",
    extra=["#6a6a6a", "#8a8a8a"],
    skin="#cfcfcf", hair="#101010", sand="#3a3a3a",
)

PALETTES["neon"] = _p(
    sky=["#0b0324", "#140736", "#1f0c4e", "#2d1066", "#3f1580", "#551a99"],
    sun="#ff5ec4", glow="#7a2ae0",
    far="#1d0b3e", mid="#120628", near="#07020f",
    water=["#2a0f5c", "#1d0840", "#13052b"],
    light="#00f0ff", accent="#ff2e9a",
    text="#ffffff", outline="#100024",
    extra=["#a35bff", "#ff9ae0"],
    skin="#ffd4e6", hair="#2a0f4a", sand="#3a1c5c",
)

PALETTE_NAMES = tuple(PALETTES.keys())


def horizon_ratio(place: str) -> float:
    return {
        "sea": 0.58, "road": 0.58, "field": 0.66, "forest": 0.66,
        "mountain": 0.68, "city": 0.74, "station": 0.72, "room": 0.72,
    }.get(place, 0.66)


class Scene:
    """一句歌词对应一个 Scene。base 只画一次，每帧只叠动态元素。"""

    def __init__(self, spec: SceneSpec, W: int, H: int, palette: str | None = None):
        self.spec = spec
        self.W, self.H = W, H
        self.P = PALETTES.get(palette) or PALETTES[spec.sky]
        self.rng = np.random.default_rng(spec_seed(spec))
        self.hor = int(round(H * horizon_ratio(spec.place)))
        self.seed = spec_seed(spec)

        self.stars: list[tuple[int, int, int]] = []
        self.windows: list[tuple[int, int, bool]] = []
        self.waves: list[tuple[int, int, int]] = []
        self.cel_x: int | None = None
        self.cel_r = 0
        self.drops: list[tuple[float, float, float]] = []
        self.flakes: list[tuple[float, float, float]] = []

        self.base = self._build()

    # ------------------------------------------------------------ 静态层
    def _build(self) -> Image.Image:
        img = Image.new("RGB", (self.W, self.H), self.P["sky"][-1])
        d = ImageDraw.Draw(img)
        self._sky(d)
        self._celestial(d)
        self._skyline(d)
        self._ground(d)
        self._midground(d)
        return img

    def _sky(self, d: ImageDraw.ImageDraw) -> None:
        bands = self.P["sky"]
        n, W, hor = len(bands), self.W, self.hor
        edges = [int(round(i * hor / n)) for i in range(n + 1)]
        for i in range(n):
            d.rectangle([0, edges[i], W - 1, edges[i + 1]], fill=bands[i])
        # 色带交界用 50% 棋盘格抖动：比"插几个尖点"干净，是像素画渐变的标准手法
        for i in range(1, n):
            y = edges[i]
            up, dn = bands[i - 1], bands[i]
            for x in range(W):
                if (x + y) & 1:
                    d.point((x, y - 1), fill=dn)
                else:
                    d.point((x, y), fill=up)

        if "cloud" in self.spec.weather:
            for _ in range(int(self.rng.integers(3, 6))):
                self._cloud(d)
        if "fog" in self.spec.weather:
            for i in range(4):
                y = int(hor * (0.45 + 0.12 * i))
                d.rectangle([0, y, self.W - 1, y + 2], fill=self.P["extra"][0])

    def _cloud(self, d: ImageDraw.ImageDraw) -> None:
        W, hor = self.W, self.hor
        cw = int(self.rng.integers(int(W * 0.12), int(W * 0.26)))
        ch = max(3, int(cw * 0.18))
        x = int(self.rng.integers(-cw // 2, W - cw // 2))
        y = int(self.rng.integers(int(hor * 0.12), int(hor * 0.6)))
        col = self.P["extra"][1] if len(self.P["extra"]) > 1 else self.P["extra"][0]
        d.rectangle([x + cw // 4, y, x + cw * 3 // 4, y + ch], fill=col)
        d.rectangle([x, y + ch // 2, x + cw, y + ch], fill=col)

    def _celestial(self, d: ImageDraw.ImageDraw) -> None:
        objs = self.spec.objs
        kind = "moon" if "moon" in objs else ("sun" if "sun" in objs else "")
        if not kind:
            return
        W, H, hor = self.W, self.H, self.hor
        r = max(3, int(H * 0.075))
        cx = int(W * self.rng.uniform(0.18, 0.78))
        cy = int(hor * (0.20 if kind == "moon" else 0.28))
        self.cel_x, self.cel_r = cx, r

        # 光晕：一圈圈向外淡出，用实心圆叠加深浅变化。
        # 早先用 3 圈描边，放大后像靶心，改成渐进色阶才像"发光"。
        bands = self.P["sky"]
        idx = min(len(bands) - 1, int(cy / max(1, hor) * len(bands)))
        skyc = bands[idx]
        outer = int(round(r * 2.2))
        for rr in range(outer, r, -1):
            k = (rr - r) / max(1.0, outer - r)
            col = blend(self.P["sun"], skyc, 0.55 + 0.42 * k)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=col)

        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=self.P["sun"])
        if kind == "moon":
            # 满月 + 几处淡淡的环形山。早先做月牙是"再挖一个圆"，
            # 小尺寸下会挖成一个空心圈（像甜甜圈），满月反而最干净。
            crater = blend(self.P["sun"], skyc, 0.28)
            for _ in range(3):
                rr2 = max(1, int(r * self.rng.uniform(0.12, 0.22)))
                ox = int(self.rng.integers(-r + rr2, r - rr2))
                oy = int(self.rng.integers(-r + rr2, r - rr2))
                d.ellipse([cx + ox - rr2, cy + oy - rr2,
                           cx + ox + rr2, cy + oy + rr2], fill=crater)

    def _skyline(self, d: ImageDraw.ImageDraw) -> None:
        place, W, hor = self.spec.place, self.W, self.hor
        if "star" in self.spec.objs:
            self._stars(d)
        if place in ("city", "station"):
            self._city(d)
        elif place == "mountain":
            self._mountains(d, self.P["far"], 0.26, 24)
            self._mountains(d, self.P["mid"], 0.13, 30)
        elif place == "forest":
            self._mountains(d, self.P["far"], 0.10, 26)
            self._trees(d, self.P["mid"], 0.16)
            self._trees(d, self.P["near"], 0.24)
        else:
            self._mountains(d, self.P["far"], 0.09, 30)

    def _stars(self, d: ImageDraw.ImageDraw) -> None:
        W, hor = self.W, self.hor
        n = int(W * hor / 900)
        for _ in range(n):
            x = int(self.rng.integers(0, W))
            y = int(self.rng.integers(0, max(2, int(hor * 0.92))))
            s = int(self.rng.integers(1, 100))
            self.stars.append((x, y, s))
            if s > 96:
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
                    d.point((x + dx, y + dy), fill=self.P["extra"][1])
            else:
                d.point((x, y), fill=self.P["extra"][0] if s > 55 else self.P["sky"][-1])

    def _city(self, d: ImageDraw.ImageDraw) -> None:
        W, hor = self.W, self.hor
        for layer, (col, hmax, wmin) in enumerate((
            (self.P["far"], 0.26, 6), (self.P["mid"], 0.38, 9),
        )):
            x = -int(self.rng.integers(0, 10))
            while x < W:
                bw = int(self.rng.integers(wmin, wmin * 2 + 6))
                bh = int(self.rng.integers(int(self.H * hmax * 0.32),
                                           int(self.H * hmax)))
                top = hor - bh
                d.rectangle([x, top, x + bw, hor], fill=col)
                # 屋顶细节
                if self.rng.random() < 0.35 and bw > 10:
                    d.rectangle([x + bw // 2 - 1, top - 3, x + bw // 2, top], fill=col)
                if self.rng.random() < 0.25 and bw > 12:
                    d.rectangle([x + 1, top - 2, x + bw // 3, top], fill=col)
                # 窗户：格子 + 稀疏点亮
                for wy in range(top + 4, hor - 3, 6):
                    for wx in range(x + 3, x + bw - 2, 5):
                        lit = self.rng.random() < (0.22 if layer == 0 else 0.15)
                        if lit:
                            d.point((wx, wy), fill=self.P["light"])
                            self.windows.append((wx, wy, True))
                x += bw + int(self.rng.integers(1, 5))

    def _mountains(self, d: ImageDraw.ImageDraw, col, height_ratio: float,
                   step_max: int) -> None:
        W, hor, H = self.W, self.hor, self.H
        pts = [(0, hor)]
        x = 0
        while x < W:
            x += int(self.rng.integers(max(6, step_max // 3), step_max + 1))
            h = height_ratio * (0.35 + 0.65 * self.rng.random())
            h *= 0.75 + 0.35 * math.sin(x * 0.02 + self.rng.random() * 2)
            peak = hor - int(H * max(0.02, h))
            pts.append((min(x, W), peak))
        pts.append((W, hor))
        pts.append((W, H))
        pts.append((0, H))
        d.polygon(pts, fill=col)

    def _trees(self, d: ImageDraw.ImageDraw, col, height_ratio: float) -> None:
        W, hor, H = self.W, self.hor, self.H
        x = -2
        while x < W:
            th = int(H * height_ratio * (0.6 + 0.6 * self.rng.random()))
            tw = max(4, th // 2)
            d.polygon([(x, hor), (x + tw // 2, hor - th), (x + tw, hor)], fill=col)
            x += tw + int(self.rng.integers(1, 5))

    def _ground(self, d: ImageDraw.ImageDraw) -> None:
        place, W, H, hor = self.spec.place, self.W, self.H, self.hor
        if place == "sea":
            water = self.P["water"]
            gh = max(4, H - hor)
            for i, c in enumerate(water):
                y0 = hor + int(i * gh / len(water))
                y1 = hor + int((i + 1) * gh / len(water))
                d.rectangle([0, y0, W - 1, y1], fill=c)
            # 地平线：一道亮线，海天分界清楚
            d.rectangle([0, hor - 1, W - 1, hor], fill=self.P["extra"][0])
            # 横向波纹：越近越疏，形成透视。
            # 早先所有波纹都用 water[0]（和天空色几乎一样），海看着像一块布；
            # 现在亮波用 extra 混出来，近处再压暗，水面才有起伏。
            y = hor + 2
            gap = 3
            while y < H:
                k = (y - hor) / max(1, H - hor)
                x0 = int(self.rng.integers(-10, W))
                ln = int(self.rng.integers(W // 9, W // 2))
                r = self.rng.random()
                if r < 0.30:
                    col = blend(self.P["extra"][1], water[0], 0.40 + 0.40 * k)
                elif r < 0.66:
                    col = blend(water[0], self.P["extra"][0], 0.30)
                else:
                    col = blend(water[0], water[min(2, len(water) - 1)], 0.5)
                d.line([(max(0, x0), y), (min(W - 1, x0 + ln), y)], fill=col)
                y += max(2, gap)
                gap = int(gap * 1.13) + 1
            # 倒影：月亮/太阳在水面拉出一条抖动光带，海才不像一块布
            if self.cel_x is not None and hor > 0:
                cx = self.cel_x
                for y in range(hor + 1, H, 2):
                    k = (y - hor) / max(1, H - hor)
                    if self.rng.random() < 0.18:
                        continue          # 断几格，免得倒影变成一把梯子
                    seg = int(2 + 11 * (k ** 1.4) * self.rng.uniform(0.5, 1.3))
                    off = int(self.rng.integers(-8, 9) * k)
                    col = blend(self.P["sun"], water[min(1, len(water) - 1)],
                                0.30 + 0.55 * k)
                    d.rectangle([cx + off - seg, y, cx + off + seg, y], fill=col)
            # 近岸沙滩：没有它，人物会像站在水面上
            beach = blend(self.P["sand"], self.P["near"], 0.22)
            top = H - max(8, int(H * 0.18))
            pts = [(0, H), (0, top)]
            bx = 0
            while bx < W:
                bx += int(self.rng.integers(4, 11))
                pts.append((min(bx, W - 1), top + int(self.rng.integers(-2, 3))))
            pts += [(W - 1, top), (W - 1, H)]
            d.polygon(pts, fill=beach)
            d.line([(0, top), (W - 1, top)],
                   fill=blend(self.P["extra"][1], beach, 0.35))   # 浪线
            d.line([(0, top + 2), (W - 1, top + 2)],
                   fill=blend(beach, self.P["extra"][0], 0.30))   # 湿沙

            # 波光点：按帧闪烁（存起来）
            for _ in range(int(W / 6)):
                yy = int(self.rng.integers(hor + 2, H - 1))
                xx = int(self.rng.integers(0, W))
                self.waves.append((xx, yy, int(self.rng.integers(3, 9))))
        elif place == "road":
            # 两侧地面压暗、路面稍亮 → 才有"路"，否则一片黑像洞
            d.rectangle([0, hor, W - 1, H - 1], fill=self.P["near"])
            cx = W / 2
            half_bottom = W * 0.50
            half_top = W * 0.075
            road = [(cx - half_top, hor), (cx + half_top, hor),
                    (cx + half_bottom, H), (cx - half_bottom, H)]
            d.polygon(road, fill=blend(self.P["near"], self.P["mid"], 0.75))
            # 路面横向接缝，越近越宽（透视）
            yy = hor + 1.0
            gap = 2.0
            while yy < H:
                d.line([(0, int(yy)), (W - 1, int(yy))], fill=self.P["near"])
                yy += gap
                gap *= 1.38
            # 两侧路肩线
            d.line([(cx - half_top, hor), (cx - half_bottom, H)],
                   fill=self.P["extra"][0])
            d.line([(cx + half_top, hor), (cx + half_bottom, H)],
                   fill=self.P["extra"][0])
            # 左右车道分割虚线
            for side in (-1, 1):
                for k in range(6):
                    p0 = k / 6.0
                    p1 = p0 + 0.06
                    xs = [cx + side * (half_top + (half_bottom - half_top) * q)
                          for q in (p0, p1)]
                    ys = [hor + (H - hor) * q ** 1.8 for q in (p0, p1)]
                    d.line([(xs[0], ys[0]), (xs[1], ys[1])], fill=self.P["extra"][1])
        elif place == "room":
            d.rectangle([0, hor, W - 1, H - 1], fill=self.P["near"])
        else:
            d.rectangle([0, hor, W - 1, H - 1], fill=self.P["mid"])
            # 粗糙地面：稀疏短簇，越靠近观众越密
            for _ in range(int(W * 0.55)):
                y = int(hor + (H - hor) * (self.rng.random() ** 0.5))
                x = int(self.rng.integers(0, W))
                ln = int(self.rng.integers(1, 3))
                d.line([(x, min(H - 1, y)), (min(W - 1, x + ln), min(H - 1, y))],
                       fill=self.P["near"])

    def _midground(self, d: ImageDraw.ImageDraw) -> None:
        place, W, H, hor = self.spec.place, self.W, self.H, self.hor
        objs = self.spec.objs

        if place == "room":
            self._room_frame(d)

        if "lamp" in objs and place in ("city", "road", "station", "field"):
            self._lamp(d, int(W * 0.15), hor, 0.27)
            self._lamp(d, int(W * 0.85), hor, 0.27)

        if "boat" in objs and place == "sea":
            self._boat(d)
        if "train" in objs:
            self._train(d)
        elif "car" in objs and place in ("road", "city"):
            self._car(d)
        if "plane" in objs:
            self._plane(d)
        if "bird" in objs:
            self._birds(d)
        if "balloon" in objs:
            self._balloon(d)
        if "flower" in objs:
            self._flowers(d)

    def _room_frame(self, d: ImageDraw.ImageDraw) -> None:
        W, H = self.W, self.H
        col = self.P["near"]
        t = max(2, W // 60)
        d.rectangle([0, 0, t * 2, H], fill=col)
        d.rectangle([W - t * 2, 0, W, H], fill=col)
        d.rectangle([0, H - t * 3, W, H], fill=col)
        d.rectangle([0, 0, W, t * 2], fill=col)
        # 窗棂
        d.rectangle([W // 2 - 1, t * 2, W // 2 + 1, H - t * 3], fill=col)
        d.rectangle([t * 2, int(H * 0.42), W - t * 2, int(H * 0.42) + 2], fill=col)

    def _lamp(self, d: ImageDraw.ImageDraw, x: int, base: int, h: float) -> None:
        H = self.H
        pole_h = int(H * h)
        d.rectangle([x, base - pole_h, x + 1, base], fill=self.P["near"])
        d.rectangle([x - 3, base - pole_h - 2, x + 4, base - pole_h], fill=self.P["near"])
        # 光锥：两层三角，越往外越暗
        for wid, col in ((5, self.P["extra"][0]), (2, self.P["light"])):
            d.polygon([(x - 1, base - pole_h), (x + 2, base - pole_h),
                       (x + 2 + wid, base), (x - 1 - wid, base)], fill=col)

    def _boat(self, d: ImageDraw.ImageDraw) -> None:
        W, H = self.W, self.H
        y = int(self.hor + (H - self.hor) * 0.42)
        x = int(W * 0.58)
        d.polygon([(x - 10, y), (x + 12, y), (x + 8, y + 4), (x - 6, y + 4)],
                  fill=self.P["near"])
        d.rectangle([x - 1, y - 14, x, y], fill=self.P["near"])
        d.polygon([(x + 1, y - 13), (x + 9, y - 3), (x + 1, y - 3)],
                  fill=self.P["extra"][0])

    def _train(self, d: ImageDraw.ImageDraw) -> None:
        W, H = self.W, self.H
        y = int(self.hor - H * 0.06)
        d.rectangle([-2, y, int(W * 0.62), y + int(H * 0.11)], fill=self.P["near"])
        for x in range(2, int(W * 0.60), 9):
            d.rectangle([x, y + 3, x + 5, y + 5], fill=self.P["light"])
        d.rectangle([-2, y - 1, int(W * 0.62), y], fill=self.P["mid"])

    def _car(self, d: ImageDraw.ImageDraw) -> None:
        W, H = self.W, self.H
        y = int(self.hor + (H - self.hor) * 0.30)
        x = int(W * 0.72)
        d.rectangle([x, y - 5, x + 14, y], fill=self.P["near"])
        d.rectangle([x + 3, y - 8, x + 11, y - 5], fill=self.P["near"])
        d.point((x + 1, y - 3), fill=self.P["accent"])
        d.point((x + 13, y - 3), fill=self.P["light"])

    def _plane(self, d: ImageDraw.ImageDraw) -> None:
        W = self.W
        x, y = int(W * 0.72), int(self.hor * 0.22)
        d.point((x, y), fill=self.P["extra"][1])
        d.line([(x - 3, y + 1), (x, y)], fill=self.P["extra"][1])
        d.line([(x, y), (x + 3, y + 1)], fill=self.P["extra"][1])
        d.point((x - 4, y + 2), fill=self.P["accent"])

    def _birds(self, d: ImageDraw.ImageDraw) -> None:
        W = self.W
        for _ in range(int(self.rng.integers(3, 6))):
            x = int(self.rng.integers(int(W * 0.2), int(W * 0.85)))
            y = int(self.rng.integers(int(self.hor * 0.15), int(self.hor * 0.55)))
            d.line([(x - 2, y), (x, y - 1)], fill=self.P["near"])
            d.line([(x, y - 1), (x + 2, y)], fill=self.P["near"])

    def _balloon(self, d: ImageDraw.ImageDraw) -> None:
        W, H = self.W, self.H
        x, y = int(W * 0.30), int(H * 0.22)
        d.ellipse([x - 5, y - 6, x + 5, y + 4], fill=self.P["accent"])
        d.rectangle([x - 2, y + 5, x + 2, y + 7], fill=self.P["near"])

    def _flowers(self, d: ImageDraw.ImageDraw) -> None:
        W, H, hor = self.W, self.H, self.hor
        for _ in range(int(W / 5)):
            x = int(self.rng.integers(0, W))
            y = int(self.rng.integers(hor + 3, H))
            d.point((x, y), fill=self.P["accent"])
            d.point((x, y + 1), fill=self.P["near"])

    # ------------------------------------------------------------ 动态层
    def render(self, t: float, energy: float, bars: bool = True) -> Image.Image:
        """t：秒；energy：0~1 节拍强度（已含衰减）。"""
        img = self.base.copy()
        d = ImageDraw.Draw(img)
        P, W, H, hor = self.P, self.W, self.H, self.hor
        spec = self.spec

        # 星星闪烁：部分星随拍变亮
        for x, y, s in self.stars:
            if s > 55 and energy > 0.55 and (x * 7 + y * 13) % 11 < 4:
                d.point((x, y), fill=P["extra"][1])
            elif s < 20 and (x + y) % 7 == 0:
                d.point((x, y), fill=P["sky"][-1])

        # 海面波光：固定位置随机闪烁，像反光
        if spec.place == "sea":
            for x, y, ln in self.waves:
                if (y * 3 + int(t * 5)) % 7 == 0:
                    d.line([(x, y), (min(W - 1, x + ln), y)], fill=P["light"])

        # 窗户：整点闪烁
        if self.windows and self.spec.place in ("city", "station"):
            step = int(t * 2)
            for i, (x, y, _) in enumerate(self.windows):
                if (i * 37 + step) % 23 == 0:
                    d.point((x, y), fill=P["sky"][1])

        # 路面虚线：向观察者移动，产生前进感
        if spec.place == "road":
            cx = W / 2
            speed = 0.55
            for k in range(7):
                p = ((t * speed + k * 0.143) % 1.0)
                y = hor + (H - hor) * (p ** 2.2)
                w = 1 + p * 2.2
                d.rectangle([cx - w / 2, y, cx + w / 2, y + 1 + p * 2], fill=P["light"])

        # 人物（有脸的角色，不是纯剪影）
        if spec.cast:
            self._cast(d, t, energy)

        # 天气粒子
        if "rain" in spec.weather:
            self._rain(d, t)
        if "snow" in spec.weather:
            self._snow(d, t)
        if "thunder" in spec.weather and int(t * 3) % 17 == 0:
            d.rectangle([0, 0, W - 1, hor], fill=P["extra"][0])

        # 烟花：强拍时在天空炸开
        if "firework" in spec.objs or (energy > 0.75 and spec.sky == NIGHT):
            self._firework(d, t, energy)

        # 频谱条
        if bars:
            self._bars(d, t, energy)

        return img

    # ------------------------------------------------------------ 人物
    def _cast(self, d: ImageDraw.ImageDraw, t: float, energy: float) -> None:
        """按歌词人数摆位：单人靠一侧（不压字幕），双人并肩。"""
        W, H, hor = self.W, self.H, self.hor
        n = max(1, self.spec.cast)
        if self.spec.place == "sea":
            ground = int(H * 0.93)          # 站在近岸沙滩
            th = H * 0.40
        else:
            ground = int(hor + (H - hor) * 0.56)
            th = H * 0.40
        if n >= 2:
            spots = [(W * 0.33, th), (W * 0.67, th * 0.94)]
        else:
            xr = 0.28 if self.spec.variant % 2 == 0 else 0.72
            spots = [(W * xr, th)]
        # 唱到"人山人海"就把远处人群画出来，否则一个人站在城市里很空
        if any(w in self.spec.text for w in ("人山人海", "人海", "人群")):
            self._crowd(d, ground)
        for i, (cx, h) in enumerate(spots[:n]):
            self._figure(d, int(cx), ground, int(h), t, i)

    def _crowd(self, d: ImageDraw.ImageDraw, ground: int) -> None:
        """远处的人：3 像素宽的小剪影，站成几簇，用来做"人多"的底。

        早先按随机高度撒点，看着像地上的碎片；人必须站在同一条街上。
        """
        W, H, hor = self.W, self.H, self.hor
        col = blend(self.P["near"], self.P["mid"], 0.30)
        rng = np.random.default_rng(self.seed ^ 0x51C0)
        street = hor + int((H - hor) * 0.26)
        for _ in range(4):
            cx0 = int(rng.integers(int(W * 0.06), int(W * 0.90)))
            for _ in range(int(rng.integers(2, 4))):
                x = cx0 + int(rng.integers(-9, 10))
                if not 2 <= x < W - 4:
                    continue
                h = int(rng.integers(12, 18))
                y = street + int(rng.integers(0, 3))
                d.rectangle([x, y - h, x + 3, y], fill=col)              # 身
                d.rectangle([x + 1, y - h - 3, x + 3, y - h - 1], fill=col)  # 头
                d.point((x + 2, y - h + 1), fill=blend(col, self.P["sky"][2], 0.35))

    def _figure(self, d: ImageDraw.ImageDraw, cx: int, foot: int,
                th: int, t: float, idx: int) -> None:
        """一个有头有脸的像素人：头发/眼睛/鼻子/嘴/衣服/手脚分开画。

        比例按 1:6.5 头身配：头宽 ≈ 身高/5.5，眼睛 2x2，
        这样在 320x180 的画布上放大 4 倍仍看得出是在"看镜头"。
        """
        P = self.P
        skin, hair = P["skin"], P["hair"]
        outline = blend(P["near"], P["sky"][0], 0.35)
        garment = blend(P["near"], P["accent"], 0.42)
        pants = blend(P["near"], garment, 0.55)
        light = P["light"]

        # 走动 / 呼吸：腿交替 + 整体 1px 起伏，静止时也有"活着"的感觉
        text = self.spec.text
        walking = any(w in text for w in ("走", "路", "远方", "未来", "等待", "遇见", "倒退"))
        step = int(t * 2.0) % 2 if walking else 0
        bob = int(round(math.sin(t * 1.6 + idx)))

        hw = max(9, int(round(th * 0.18))) | 1       # 头宽
        hh = int(round(hw * 1.08))                    # 头高
        torso_h = int(round(th * 0.33))
        leg_h = int(round(th * 0.24))
        shoe_h = max(1, int(round(th * 0.04)))
        shoulder_w = int(round(hw * 1.55)) | 1
        waist_w = max(5, int(round(shoulder_w * 0.86))) | 1

        foot_y = foot + bob
        shoe_top = foot_y - shoe_h
        hip = shoe_top - leg_h
        shoulder = hip - torso_h
        head_bot = shoulder - max(1, int(round(th * 0.015)))
        head_top = head_bot - hh

        # 脚下：海边给一圈湿沙反光（他站在沙滩上），其余是影子
        if self.spec.place == "sea":
            rip = blend(P["near"], P["extra"][1], 0.20)
            d.ellipse([cx - shoulder_w * 0.75, foot - 1,
                       cx + shoulder_w * 0.75, foot + 2], fill=rip)
            d.ellipse([cx - shoulder_w * 0.40, foot - 1,
                       cx + shoulder_w * 0.40, foot + 1], fill=blend(rip, P["light"], 0.25))
        else:
            d.ellipse([cx - shoulder_w * 0.55, foot - 1,
                       cx + shoulder_w * 0.55, foot + 2],
                      fill=blend(P["near"], P["mid"], 0.5))

        left = cx - shoulder_w // 2
        right = cx + shoulder_w // 2

        # 腿 + 鞋
        leg_w = max(3, int(round(shoulder_w * 0.26)))
        gap = max(1, int(round(shoulder_w * 0.08)))
        for x0, ext in ((cx - gap // 2 - leg_w, step), (cx + gap // 2 + 1, 1 - step)):
            d.rectangle([x0 - 1, hip, x0 + leg_w, shoe_top + ext], fill=outline)
            d.rectangle([x0, hip, x0 + leg_w - 1, shoe_top + ext], fill=pants)
            d.rectangle([x0 - 1, shoe_top + ext, x0 + leg_w, foot_y + ext], fill=blend(outline, P["mid"], 0.35))

        # 手臂：比躯干深一档 + 1px 缝，甩胳膊时才不会糊成一整块
        arm_w = max(2, int(round(shoulder_w * 0.17)))
        for side, ax in ((-1, left - arm_w), (1, right)):
            d.rectangle([ax - 1, shoulder, ax + arm_w, hip + 2], fill=outline)
            d.rectangle([ax, shoulder + 1, ax + arm_w - 1, hip + 1], fill=blend(garment, outline, 0.35))
            d.rectangle([ax, hip + 1, ax + arm_w - 1, hip + 2], fill=skin)

        # 躯干：肩宽腰窄的梯形
        d.polygon([(left - 1, shoulder - 1), (right + 1, shoulder - 1),
                   (cx + waist_w // 2 + 1, hip + 1), (cx - waist_w // 2 - 1, hip + 1)],
                  fill=outline)
        d.polygon([(left, shoulder), (right, shoulder),
                   (cx + waist_w // 2, hip), (cx - waist_w // 2, hip)], fill=garment)
        # V 领：露出一点脖子，头和身子才分得开
        d.polygon([(cx - hw // 4, shoulder), (cx + hw // 4, shoulder),
                   (cx, shoulder + max(2, torso_h // 5))], fill=blend(skin, hair, 0.30))

        # 脖子
        d.rectangle([cx - 2, head_bot - 1, cx + 2, shoulder], fill=blend(skin, hair, 0.22))

        # 头：描边用"肤色压暗"而不是纯黑，否则头会像戴了个头盔
        d.rounded_rectangle([cx - hw // 2 - 1, head_top - 1,
                             cx + hw // 2 + 1, head_bot + 1],
                            radius=max(2, hw // 3), fill=blend(skin, hair, 0.55))
        d.rounded_rectangle([cx - hw // 2, head_top, cx + hw // 2, head_bot],
                            radius=max(2, hw // 3), fill=skin)

        # 头发：顶盖 + 鬓角；双人时右边那位留长发，一眼能分出两个人
        long_hair = self.spec.person_kind in ("her", "girl") or (self.spec.cast >= 2 and idx == 1)
        cap = head_top + max(2, int(round(hh * 0.28)))
        d.rectangle([cx - hw // 2 - 1, head_top - 1, cx + hw // 2 + 1, cap], fill=hair)
        d.rectangle([cx - hw // 2 - 1, head_top - 1, cx - hw // 2, head_top + int(hh * 0.62)], fill=hair)
        d.rectangle([cx + hw // 2, head_top - 1, cx + hw // 2 + 1, head_top + int(hh * 0.62)], fill=hair)
        if long_hair:
            d.rectangle([cx - hw // 2 - 2, head_top, cx - hw // 2 - 1, shoulder - 2], fill=hair)
            d.rectangle([cx + hw // 2 + 1, head_top, cx + hw // 2 + 2, shoulder - 2], fill=hair)
        # 刘海留一道侧分缝，露出额头
        d.rectangle([cx + hw // 6, head_top + max(1, hh // 6), cx + hw // 4, cap], fill=skin)
        # 发顶天光
        d.line([(cx - hw // 4, head_top), (cx + hw // 4, head_top)],
               fill=blend(hair, light, 0.35))

        # 五官
        eye_y = head_top + int(hh * 0.50)
        ex = max(2, int(hw * 0.27))
        eye_col = blend(hair, skin, 0.08)
        face = self.spec.face
        for sx in (-ex, ex):
            if face == "smile":
                d.rectangle([cx + sx - 1, eye_y, cx + sx, eye_y], fill=eye_col)   # 弯眼
                d.point((cx + sx - 2 if sx < 0 else cx + sx + 1, eye_y - 1), fill=eye_col)
            else:
                d.rectangle([cx + sx - 1, eye_y, cx + sx, eye_y + 1], fill=eye_col)
                d.point((cx + sx - 1, eye_y - 2), fill=blend(hair, skin, 0.45))   # 眉
        if self.spec.mood == "tear" and face == "sad":
            d.point((cx + ex - 1, eye_y + 2), fill=P["extra"][0])

        # 鼻子：一个像素，有它脸才立起来
        d.point((cx, eye_y + max(2, hh // 5)), fill=blend(skin, hair, 0.22))

        mouth_y = head_top + hh - max(3, hh // 4)
        mw = max(3, hw // 3)
        mouth = blend(skin, hair, 0.72)
        d.rectangle([cx - mw // 2, mouth_y, cx - mw // 2 + mw - 1, mouth_y], fill=mouth)
        if face == "smile":
            d.point((cx - mw // 2 - 1, mouth_y - 1), fill=mouth)
            d.point((cx - mw // 2 + mw, mouth_y - 1), fill=mouth)
            d.point((cx - hw // 3, mouth_y - 2), fill=blend(P["accent"], skin, 0.55))  # 一点血色
            d.point((cx + hw // 3, mouth_y - 2), fill=blend(P["accent"], skin, 0.55))
        elif face == "sad":
            d.point((cx - mw // 2 - 1, mouth_y + 1), fill=mouth)
            d.point((cx - mw // 2 + mw, mouth_y + 1), fill=mouth)

    def _rain(self, d: ImageDraw.ImageDraw, t: float) -> None:
        W, H, P = self.W, self.H, self.P
        if not self.drops:
            for _ in range(int(W / 5)):
                self.drops.append((self.rng.random() * W,
                                   self.rng.random(),
                                   self.rng.uniform(220, 340)))
        for x0, ph, sp in self.drops:
            y = ((ph * H) + t * sp) % (H + 20) - 10
            x = (x0 - y * 0.28) % W
            d.line([(x, y), (x + 1, y + 5)],
                   fill=P["extra"][1] if int(ph * 9) % 3 else P["extra"][0])

    def _snow(self, d: ImageDraw.ImageDraw, t: float) -> None:
        W, H, P = self.W, self.H, self.P
        if not self.flakes:
            for _ in range(int(W / 9)):
                self.flakes.append((self.rng.random() * W,
                                    self.rng.random(),
                                    self.rng.uniform(16, 34)))
        for x0, ph, sp in self.flakes:
            y = ((ph * H) + t * sp) % (H + 6) - 3
            x = (x0 + 6 * math.sin(t * 0.9 + ph * 6)) % W
            d.point((x, y), fill=P["text"] if int(ph * 10) % 3 else P["extra"][1])

    def _firework(self, d: ImageDraw.ImageDraw, t: float, energy: float) -> None:
        period = 1.7
        k = int(t / period)
        age = t - k * period
        if age > 1.0 or energy < 0.45:
            return
        rng = np.random.default_rng(self.seed + k)
        cx = int(rng.integers(int(self.W * 0.15), int(self.W * 0.85)))
        cy = int(rng.integers(int(self.hor * 0.12), int(self.hor * 0.55)))
        r = age * self.H * 0.28
        n = 18
        for i in range(n):
            a = i * 2 * math.pi / n
            x = cx + r * math.cos(a)
            y = cy + r * math.sin(a) * 0.85 + age * age * 6
            if 0 <= x < self.W and 0 <= y < self.H:
                col = self.P["accent"] if i % 2 else self.P["light"]
                d.point((x, y), fill=col)

    def _bars(self, d: ImageDraw.ImageDraw, t: float, energy: float) -> None:
        W, H, P = self.W, self.H, self.P
        bh = max(8, int(H * 0.085))
        n = 20
        bw = max(2, W // n)
        for i in range(n):
            # 三个不同频率的正弦叠加，避免整排一起动
            v = (0.5 + 0.30 * math.sin(t * 4.7 + i * 0.9)
                 + 0.22 * math.sin(t * 11.3 + i * 2.1))
            v = min(1.0, max(0.06, v * (0.32 + 0.62 * energy)))
            h = max(1, int(bh * v))
            x = i * bw
            body = blend(P["accent"], P["near"], 0.55)
            d.rectangle([x, H - 1 - h, x + bw - 2, H - 1], fill=body)
            if h > 3:
                d.rectangle([x, H - 1 - h, x + bw - 2, H - 1 - h],
                            fill=blend(P["light"], P["mid"], 0.35))
        d.line([(0, H - 1), (W - 1, H - 1)], fill=P["mid"])
