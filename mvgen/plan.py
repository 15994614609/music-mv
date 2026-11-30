"""分镜规划：把节拍切成镜头，给每个镜头分配画面与运镜。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .beats import BeatInfo

MOTIONS = ("zoom_in", "zoom_out", "pan_lr", "pan_rl", "tilt_up", "tilt_down")


@dataclass
class Shot:
    start: float          # 秒
    end: float
    image: Path
    motion: str
    seed: int             # 该镜头的随机种子（起点偏移等）
    is_beat_cut: bool     # 是否落在重拍上（用于决定闪白强度）

    @property
    def duration(self) -> float:
        return self.end - self.start


def list_images(paths: list[str] | None = None, folder: str | Path | None = None) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    imgs: list[Path] = []
    if folder:
        imgs.extend(sorted(p for p in Path(folder).iterdir()
                           if p.suffix.lower() in exts and p.is_file()))
    if paths:
        for p in paths:
            q = Path(p)
            if q.is_dir():
                imgs.extend(sorted(x for x in q.iterdir()
                                   if x.suffix.lower() in exts and x.is_file()))
            elif q.suffix.lower() in exts:
                imgs.append(q)
    # 去重且保序
    seen, out = set(), []
    for p in imgs:
        k = str(p.resolve())
        if k not in seen:
            seen.add(k)
            out.append(p)
    if not out:
        raise ValueError("没有找到可用图片（支持 jpg/png/webp/bmp）")
    return out


def choose_beats_per_shot(bpm: float, n_images: int, duration: float,
                          fixed: int | None = None) -> int:
    """挑一个让镜头时长落在 2~6 秒的拍数，且尽量用满素材。"""
    if fixed:
        return max(1, int(fixed))
    beat_len = 60.0 / max(bpm, 1e-6)
    target = duration / max(n_images, 1)          # 每张图平均能分到多久
    target = min(max(target, 2.0), 4.5)           # MV 的镜头宜短，卡点更明显
    best, best_err = 4, 1e9
    for bps in (2, 4, 8, 12, 16):
        shot_len = bps * beat_len
        if shot_len < 1.0 or shot_len > 6.0:
            continue
        err = abs(shot_len - target)
        if err < best_err:
            best, best_err = bps, err
    return best


def plan_shots(beat: BeatInfo, images: list[Path], duration: float,
               beats_per_shot: int | None = None,
               rng_seed: int = 7) -> list[Shot]:
    bps = choose_beats_per_shot(beat.bpm, len(images), duration, beats_per_shot)
    btimes, bstr = beat.beats, beat.strengths

    # 切口索引：从第 0 拍起每 bps 拍一个
    cuts = list(range(0, len(btimes), bps)) + [len(btimes)]
    rng = np.random.default_rng(rng_seed)

    shots: list[Shot] = []
    prev_img = -1
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        start = float(btimes[a]) if a < len(btimes) else shots[-1].end if shots else 0.0
        end = float(btimes[b]) if b < len(btimes) else duration
        if end - start < 0.35:
            continue

        # 图片：顺序轮转，避免同一张连着出现
        idx = i % len(images)
        if idx == prev_img and len(images) > 1:
            idx = (idx + 1) % len(images)
        prev_img = idx

        strength = float(bstr[a]) if a < len(bstr) else 0.5
        shots.append(Shot(start=start, end=end, image=images[idx],
                          motion=str(rng.choice(MOTIONS)),
                          seed=int(rng.integers(1, 10 ** 6)),
                          is_beat_cut=strength > 0.65))

    # 音乐开头若第一个拍点晚于 0，用第一张图补一段
    if shots and shots[0].start > 0.15:
        shots[0].start = 0.0
    if shots:
        shots[-1].end = max(shots[-1].end, duration)
    return shots
