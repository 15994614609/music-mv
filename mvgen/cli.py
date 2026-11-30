"""命令行入口：python -m mvgen --audio song.mp3 --images ./pics --out mv.mp4"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .audio import load_audio
from .beats import track_beats
from .lyrics import parse_lyrics
from .plan import list_images, plan_shots
from .render import STYLES, parse_size, render


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mvgen",
        description="音乐 MV 生成器：按节拍自动切镜头、加运镜与歌词，输出 mp4。",
    )
    p.add_argument("--audio", "-a", required=True, help="音频文件（mp3/wav/m4a/flac 均可）")
    p.add_argument("--images", "-i", nargs="+", required=True, help="图片文件或目录，可多个")
    p.add_argument("--lyrics", "-l", help="歌词文件（.lrc 或 .srt），可选")
    p.add_argument("--out", "-o", default="mv.mp4", help="输出文件，默认 mv.mp4")
    p.add_argument("--size", "-s", default="1920x1080", help="分辨率，默认 1920x1080")
    p.add_argument("--fps", type=int, default=30, help="帧率，默认 30")
    p.add_argument("--bpm", type=float, help="手动指定 BPM（自动检测不准时用）")
    p.add_argument("--beats-per-shot", type=int, help="每个镜头占几拍，默认自动")
    p.add_argument("--style", choices=list(STYLES), default="cinematic",
                   help="画面风格：cinematic / pulse / minimal")
    p.add_argument("--seed", type=int, default=7, help="随机种子，决定运镜与选图")
    p.add_argument("--dry-run", action="store_true", help="只分析节拍并打印分镜，不渲染")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()

    audio_path = Path(args.audio)
    print(f"[1/4] 解码音频 {audio_path.name} ...")
    y = load_audio(audio_path)
    sr = 22050
    dur = len(y) / sr
    print(f"      时长 {dur:.1f}s")

    print("[2/4] 检测节拍 ...")
    beat = track_beats(y, sr, bpm_hint=args.bpm)
    print(f"      BPM ≈ {beat.bpm:.1f}，共 {len(beat)} 拍，平均拍长 {60 / beat.bpm:.3f}s")

    images = list_images(args.images)
    shots = plan_shots(beat, images, dur, args.beats_per_shot, args.seed)
    print(f"[3/4] 分镜：{len(shots)} 个镜头 / {len(images)} 张图，"
          f"平均镜头 {sum(s.duration for s in shots) / len(shots):.2f}s")

    if args.dry_run:
        for k, s in enumerate(shots, 1):
            print(f"      #{k:02d} {s.start:6.2f}-{s.end:6.2f}s  {s.image.name}  {s.motion}")
        return 0

    lyrics = None
    if args.lyrics:
        lyrics = parse_lyrics(args.lyrics)
        print(f"      歌词 {len(lyrics)} 行")

    out = Path(args.out)
    size = parse_size(args.size)
    print(f"[4/4] 渲染 {size[0]}x{size[1]}@{args.fps}fps → {out}")

    last = {"p": -5}

    def show(p: int):
        if p - last["p"] >= 5:
            last["p"] = p
            print(f"      {p:3d}%  ({time.time() - t0:.0f}s)", flush=True)

    render(shots, audio_path, out, size, args.fps, dur, beat,
           lyrics=lyrics, style=args.style, progress=show)

    mb = out.stat().st_size / 1024 / 1024
    print(f"完成：{out}（{mb:.1f} MB，耗时 {time.time() - t0:.1f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
