"""pixmv —— 上传一首带歌词的歌，生成像素风音乐视频。

用法：
    python -m pixmv -a 歌.mp3 -l 词.lrc -o 输出.mp4
"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许从仓库根以外的目录调用：把仓库根加入 sys.path，好让 mvgen 可导入
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

__version__ = "0.1.0"
__all__ = ["render", "scenes", "pixelart"]
