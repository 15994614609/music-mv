"""把一首歌 + 一组图片，自动生成卡点的音乐视频（Music Video）。

核心思路：先分析音频拿到节拍，再把画面按拍切开，每个镜头加缓慢运镜，
在拍点上叠脉冲和闪光，最后用 ffmpeg 编码成 mp4。

零深度学习依赖，纯 CPU 即可跑。1280x720 的成片速度约 1.5 倍实时。
"""
from .beats import BeatInfo, track_beats
from .lyrics import parse_lyrics
from .plan import Shot, list_images, plan_shots
from .render import render

__version__ = "0.1.0"
__all__ = ["BeatInfo", "track_beats", "Shot", "list_images", "plan_shots",
           "render", "parse_lyrics", "__version__"]
