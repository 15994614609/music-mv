"""歌词解析：支持 .lrc（带时间标签）和 .srt（字幕）。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LyricLine:
    start: float
    end: float
    text: str


_LRC = re.compile(r"\[(\d{1,2}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_SRT = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def parse_lrc(text: str) -> list[LyricLine]:
    out: list[tuple[float, str]] = []
    for raw in text.splitlines():
        tags = list(_LRC.finditer(raw))
        if not tags:
            continue
        body = _LRC.sub("", raw).strip()
        if not body:
            continue
        for m in tags:
            mm, ss = int(m.group(1)), float(m.group(2).replace(":", "."))
            out.append((mm * 60 + ss, body))
    out.sort(key=lambda x: x[0])
    lines: list[LyricLine] = []
    for i, (t, s) in enumerate(out):
        end = out[i + 1][0] if i + 1 < len(out) else t + 5.0
        lines.append(LyricLine(t, max(end, t + 0.6), s))
    return lines


def parse_srt(text: str) -> list[LyricLine]:
    lines: list[LyricLine] = []
    blocks = re.split(r"\n\s*\n", text.strip())
    for blk in blocks:
        m = _SRT.search(blk)
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / (10 ** len(str(g[3])))
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / (10 ** len(str(g[7])))
        body = _SRT.sub("", blk).strip()
        body = re.sub(r"^\d+\s*\n", "", body).strip()
        body = re.sub(r"<[^>]+>", "", body)
        if body:
            lines.append(LyricLine(start, max(end, start + 0.4), body))
    return lines


def parse_lyrics(path: str | Path) -> list[LyricLine]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"歌词文件不存在：{p}")
    text = p.read_text(encoding="utf-8-sig", errors="ignore")
    if p.suffix.lower() == ".srt" or "-->" in text:
        return parse_srt(text)
    return parse_lrc(text)


def pick(lines: list[LyricLine], t: float) -> tuple[str, float]:
    """返回 (当前歌词, 透明度)。进出各 0.25 秒淡入淡出。"""
    for ln in lines:
        if ln.start <= t < ln.end:
            fade = 0.28
            a = min(1.0, (t - ln.start) / fade, max(0.0, (ln.end - t) / fade))
            return ln.text, max(0.0, min(1.0, a))
    return "", 0.0
