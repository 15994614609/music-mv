"""命令行入口：python -m pixmv"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import __version__
from .pixelart import PALETTE_NAMES
from .render import build_timeline, render, scale_timeline
from .scenes import build_spec

PUNCT = "，。！？；：、,.!?;:"


def split_sentences(text: str) -> list[str]:
    """把无时间轴的纯文本歌词切成句子：先按行，超长的再按标点切。"""
    out: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("//"):
            continue
        if len(s) <= 22:
            out.append(s)
            continue
        buf = ""
        for ch in s:
            buf += ch
            if ch in PUNCT and len(buf) >= 8:
                out.append(buf.strip(PUNCT))
                buf = ""
        if buf.strip(PUNCT):
            out.append(buf.strip(PUNCT))
    return [s for s in (x.strip() for x in out) if s]


def load_lyrics(path: Path):
    """返回 (歌词行列表, 是否需要按拍自动配时)。"""
    from mvgen.lyrics import LyricLine, parse_lyrics

    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    timed = bool(re.search(r"\[\d{1,2}:\d{1,2}", text)) or "-->" in text
    if timed:
        lines = parse_lyrics(path)
        if lines:
            return lines, False
    sents = split_sentences(text)
    return sents, True


def parse_size(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().split("x")
        w, h = int(w), int(h)
    except Exception:
        raise SystemExit("尺寸格式应为 宽x高，例如 1280x720")
    if w < 320 or h < 240 or w % 2 or h % 2:
        raise SystemExit("尺寸需 ≥320x240 且为偶数")
    return w, h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pixmv",
        description="把一首带歌词的歌生成像素风音乐视频（画面随歌词变化）",
    )
    ap.add_argument("-a", "--audio", required=True, help="音频文件（mp3/wav/m4a/flac 均可）")
    ap.add_argument("-l", "--lyrics", help="歌词文件：.lrc / .srt / .txt（txt 自动按拍配时）")
    ap.add_argument("-o", "--out", default="pixel_mv.mp4", help="输出 mp4 路径")
    ap.add_argument("-s", "--size", default="1280x720", help="输出分辨率，默认 1280x720")
    ap.add_argument("--px", type=int, help="内部像素画布高度，默认输出高度/4（数值越小像素越粗）")
    ap.add_argument("--palette", choices=PALETTE_NAMES, help="强制调色板：night/dusk/dawn/day/gameboy/mono/neon")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--bpm", type=float, help="手动指定 BPM（自动检测不准时用）")
    ap.add_argument("--no-lyrics", action="store_true", help="不显示字幕（画面仍按歌词切场景）")
    ap.add_argument("--dry-run", action="store_true", help="只打印分镜规划，不渲染")
    ap.add_argument("--version", action="version", version=f"pixmv {__version__}")
    args = ap.parse_args(argv)

    from mvgen.audio import duration, load_audio
    from mvgen.beats import track_beats
    from mvgen.lyrics import LyricLine

    audio = Path(args.audio)
    if not audio.exists():
        raise SystemExit(f"音频文件不存在：{audio}")

    size = parse_size(args.size)
    print(f"· 读取音频 {audio.name}")
    y = load_audio(audio)
    dur = duration(audio)

    print("· 检测节拍")
    beat = track_beats(y, bpm_hint=args.bpm)
    print(f"  BPM = {beat.bpm:.1f}，共 {len(beat)} 拍，时长 {dur:.1f} 秒")

    lines = None
    if args.lyrics:
        lp = Path(args.lyrics)
        if not lp.exists():
            raise SystemExit(f"歌词文件不存在：{lp}")
        data, raw_mode = load_lyrics(lp)
        if raw_mode:
            triples = scale_timeline(data, dur, beat)
            lines = [LyricLine(a, b, s) for a, b, s in triples]
            print(f"· 歌词无时间轴，已按 {beat.bpm:.0f} BPM 自动分配 {len(lines)} 句")
        else:
            lines = data
            print(f"· 读取歌词 {len(lines)} 句")
    else:
        print("· 未提供歌词，纯音乐模式（画面按意象轮换）")

    slots = build_timeline(lines, dur, beat)

    if args.dry_run:
        print("\n分镜规划：")
        print(f"{'起':>7} {'止':>7}  {'时长':>5}  歌词 / 场景")
        for s in slots:
            sp = s.spec
            tag = f"{sp.sky}/{sp.place}"
            if sp.objs:
                tag += "/" + "+".join(sp.objs)
            if sp.weather:
                tag += "/" + "+".join(sp.weather)
            txt = (sp.text or "-")[:22]
            print(f"{s.start:7.2f} {s.end:7.2f}  {s.end - s.start:5.2f}  {txt}\n"
                  f"{'':22}→ {tag}{'  [人物]' if sp.person else ''}")
        return 0

    iw_px = args.px or max(96, size[1] // 4)
    print(f"· 像素画布 {iw_px}p（输出 {size[0]}x{size[1]}，{size[0] // max(1, round(size[1] / iw_px))}x 放大）")
    print(f"· 渲染 {dur:.1f} 秒 @ {args.fps}fps")

    def prog(p):
        print(f"  {p}%", flush=True)

    out = render(
        slots, audio, Path(args.out), size, args.fps, dur, beat,
        lyrics=lines, palette=args.palette, px_h=args.px,
        show_lyrics=not args.no_lyrics, progress=prog,
    )
    mb = out.stat().st_size / 1e6
    print(f"\n完成：{out}  ({mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
