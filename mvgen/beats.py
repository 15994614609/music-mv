"""节拍检测：频谱通量 onset 包络 → 自相关估 BPM → 梳状滤波定相位。

不依赖 librosa，只用 numpy/scipy，够用且安装轻。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import stft


@dataclass
class BeatInfo:
    bpm: float
    beats: np.ndarray        # 每个拍点的秒数
    strengths: np.ndarray    # 每拍的强度（0~1，用于判断重拍）
    fps: float               # 包络帧率
    envelope: np.ndarray     # onset 强度包络（可视化/调试用）

    def __len__(self) -> int:
        return len(self.beats)


def onset_envelope(y: np.ndarray, sr: int, hop: int = 512, n_fft: int = 2048):
    """对数幅度谱的谱通量（spectral flux），只累加能量上升的部分。"""
    f, t, Z = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                    window="hann", boundary=None, padded=False)
    mag = np.log1p(np.abs(Z) * 10.0)
    diff = np.diff(mag, axis=1)
    flux = np.sum(np.maximum(diff, 0.0), axis=0)
    if flux.size == 0:
        return np.zeros(1), sr / hop

    # 去趋势 + 归一化，抵消整段响度差异
    flux = flux - np.convolve(flux, np.ones(31) / 31, mode="same")
    flux = np.maximum(flux, 0)
    std = float(np.std(flux)) or 1.0
    flux = (flux - flux.mean()) / std
    return flux, sr / hop


def _score_phase(env: np.ndarray, period: float, phases: np.ndarray) -> np.ndarray:
    """给定拍长（帧），对每个候选相位算『落在拍点上的包络平均值』。"""
    n = env.size
    grid = np.arange(n, dtype=float)
    out = np.empty(phases.size)
    for i, ph in enumerate(phases):
        pos = np.arange(ph, n - 1, period)
        if pos.size < 3:
            out[i] = -1e9
            continue
        vals = np.interp(pos, grid, env)
        out[i] = float(np.mean(np.clip(vals, 0, None)))
    return out


def estimate_tempo(env: np.ndarray, fps: float,
                   bpm_min: float = 60.0, bpm_max: float = 180.0):
    """自相关粗估 BPM（并处理倍/半速歧义），再用梳状滤波细调 + 定相位。"""
    x = env - env.mean()
    ac = np.correlate(x, x, mode="full")[x.size - 1:]
    ac = ac / (ac[0] + 1e-9)

    lag_lo = int(np.floor(fps * 60.0 / bpm_max))
    lag_hi = int(np.ceil(fps * 60.0 / bpm_min))
    lag_hi = min(lag_hi, ac.size - 2)
    if lag_hi <= lag_lo + 2:
        return 120.0, 0.0

    seg = ac[lag_lo:lag_hi]
    # 取若干个峰，避免只盯一个噪声峰
    cand = []
    for i in range(1, seg.size - 1):
        if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]:
            cand.append((seg[i], lag_lo + i))
    if not cand:
        cand = [(float(np.max(seg)), lag_lo + int(np.argmax(seg)))]
    cand.sort(reverse=True)
    best_lag = cand[0][1]

    # 半速歧义：如果两倍拍长处更强，取两倍（更接近常见的 90~150 BPM 体感）
    for mul in (2, 3):
        lag2 = best_lag * mul
        if lag2 < lag_hi:
            lo, hi = int(lag2 * 0.97), int(lag2 * 1.03) + 1
            hi = min(hi, ac.size - 1)
            if hi > lo and np.max(ac[lo:hi]) > ac[best_lag] * 0.92:
                best_lag = lo + int(np.argmax(ac[lo:hi]))
                break

    bpm0 = 60.0 * fps / best_lag

    # 在 bpm0 附近细扫，同时扫相位，取总分最高
    best = (-1e18, bpm0, 0.0)
    for bpm in np.arange(max(bpm_min, bpm0 * 0.94), min(bpm_max, bpm0 * 1.06) + 1e-9, 0.25):
        period = 60.0 * fps / bpm
        phases = np.linspace(0, period, 48, endpoint=False)
        sc = _score_phase(env, period, phases)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), float(bpm), float(phases[j]))

    return best[1], best[2]


def track_beats(y: np.ndarray, sr: int = 22050, bpm_hint: float | None = None) -> BeatInfo:
    env, fps = onset_envelope(y, sr)
    if bpm_hint:
        bpm = float(bpm_hint)
        period = 60.0 * fps / bpm
        phases = np.linspace(0, period, 64, endpoint=False)
        ph = float(phases[int(np.argmax(_score_phase(env, period, phases)))])
    else:
        bpm, ph = estimate_tempo(env, fps)

    period = 60.0 * fps / bpm
    dur = y.size / sr
    times = []
    i = 0
    while True:
        t = (ph + i * period) / fps
        if t > dur:
            break
        if t >= 0:
            times.append(t)
        i += 1

    beats = np.array(times, dtype=float)
    strengths = np.zeros_like(beats)
    grid = np.arange(env.size, dtype=float)
    for k, t in enumerate(beats):
        f0 = int(t * fps)
        lo, hi = max(0, f0 - 3), min(env.size, f0 + 4)
        strengths[k] = float(np.max(env[lo:hi])) if hi > lo else 0.0
    if strengths.max() > 0:
        strengths = np.clip(strengths / np.percentile(strengths, 92), 0, 1)

    return BeatInfo(bpm=bpm, beats=beats, strengths=strengths, fps=fps, envelope=env)
