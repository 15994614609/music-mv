"""音频读取：统一用 ffmpeg 解码，避免依赖 libsndfile 对 mp3/m4a 的兼容问题。"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


class AudioError(RuntimeError):
    pass


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioError("未找到 ffmpeg，请先安装（macOS: brew install ffmpeg / Ubuntu: apt install ffmpeg）")
    return exe


def load_audio(path: str | Path, sr: int = 22050) -> np.ndarray:
    """把任意格式音频解码成单声道 float32，取值范围 [-1, 1]。"""
    path = Path(path)
    if not path.exists():
        raise AudioError(f"音频文件不存在：{path}")

    cmd = [
        _ffmpeg(), "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "ignore").strip()[:400]
        raise AudioError(f"ffmpeg 解码失败：{msg}")

    y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if y.size == 0:
        raise AudioError("解码结果为空，检查音频文件是否损坏")
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / max(peak, 1e-9) * 0.98
    return y


def duration(path: str | Path) -> float:
    """用 ffprobe 读时长（秒）。"""
    probe = shutil.which("ffprobe")
    if not probe:
        raise AudioError("未找到 ffprobe")
    out = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise AudioError("无法读取音频时长")
