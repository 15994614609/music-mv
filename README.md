# mvgen · 音乐 MV 生成器

给一首歌和一组图片，自动生成**卡点**的音乐视频：镜头跟着鼓点切，画面缓慢推拉摇，拍点上叠脉冲和闪光，歌词按时间轴淡入淡出。

纯 CPU、零深度学习依赖，三条命令出片。

![preview](assets/preview/frame_3.jpg)
![preview](assets/preview/frame_12.jpg)
![preview](assets/preview/frame_26.jpg)

> 上面三帧来自仓库自带的演示成片（40 秒 / 120 BPM / 1280×720），用 `examples/` 里的脚本一键复现。

---

## 特性

| 能力 | 说明 |
|---|---|
| **自动测速** | 频谱通量 + 自相关 + 梳状滤波，无需手填 BPM，实测 120 BPM 的曲子测出 119.9 |
| **按拍切镜** | 镜头边界落在拍点上，镜头长度按 BPM 与素材数量自适应（默认 2~4.5 秒） |
| **6 种运镜** | 推近 / 拉远 / 左右摇 / 上下摇，带缓动，静态图也有呼吸感 |
| **节拍脉冲** | 每拍的画面轻微放大再回弹，重拍幅度更大——这是「卡点感」的主要来源 |
| **切镜闪白** | 切口处一两帧过曝，重拍切点更亮 |
| **歌词字幕** | 支持 `.lrc` / `.srt`，自动换行、描边、半透明底衬、进出淡入淡出 |
| **三种风格** | `cinematic`（电影感，暗角重）/ `pulse`（电子，脉冲强）/ `minimal`（干净） |
| **编码器自适应** | 优先 `libx264`，没有则降级 `libopenh264` / `nvenc` / `mpeg4`，装什么用什么 |

## 环境要求

- Python 3.9+
- **ffmpeg**（必须，命令行能直接调用）
- 三件套：`numpy`、`scipy`、`Pillow`

```bash
# macOS
brew install ffmpeg
# Ubuntu / Debian
sudo apt install ffmpeg
```

## 安装

```bash
git clone <本仓库地址>
cd music-mv          # 仓库名可能是 "-"，按实际目录调整
pip install -r requirements.txt
```

不需要 `pip install .`，直接在项目根目录用 `python -m mvgen` 即可。

## 30 秒上手

```bash
# 1. 生成演示素材（一段 40 秒 120BPM 的测试音乐 + 6 张封面 + 歌词）
python examples/make_demo.py

# 2. 出片
python -m mvgen \
  -a examples/demo_assets/demo_song.mp3 \
  -i examples/demo_assets/covers \
  -l examples/demo_assets/demo.lrc \
  -o examples/demo_mv.mp4 \
  -s 1280x720

# 3. 只想看分镜、不渲染（很快，用来调参数）
python -m mvgen -a song.mp3 -i ./pics --dry-run
```

换成你自己的素材，只需要改 `-a`（音频）和 `-i`（图片目录）：

```bash
python -m mvgen -a ~/Music/mysong.flac -i ~/Pictures/album -o my_mv.mp4 -s 1920x1080
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `-a, --audio` | 必填 | 音频文件，mp3/wav/m4a/flac 都行（走 ffmpeg 解码） |
| `-i, --images` | 必填 | 图片文件或目录，可传多个；支持 jpg/png/webp/bmp |
| `-l, --lyrics` | 无 | 歌词 `.lrc` 或 `.srt` |
| `-o, --out` | `mv.mp4` | 输出路径 |
| `-s, --size` | `1920x1080` | 分辨率，必须偶数 |
| `--fps` | `30` | 帧率 |
| `--bpm` | 自动 | 手动指定 BPM，自动检测不准时用 |
| `--beats-per-shot` | 自动 | 每个镜头占几拍（2/4/8/16） |
| `--style` | `cinematic` | `cinematic` / `pulse` / `minimal` |
| `--seed` | `7` | 随机种子，决定运镜方向与选图顺序，换个数字就是另一版 |
| `--dry-run` | — | 只打印分镜表，不渲染 |

## 工作原理

```
音频 ──ffmpeg──▶ 单声道 PCM
                    │
                    ├─ STFT ─▶ 对数幅度谱 ─▶ 谱通量 ─▶ onset 包络（43 帧/秒）
                    │                                        │
                    │                          自相关估 BPM ─┤
                    │                          梳状滤波定相位┤
                    ▼                                        ▼
                 时长 ─────────────────────────────▶ 拍点序列 + 每拍强度
                                                             │
图片 ──cover 缩放──▶ Ken Burns 缓存 ──┐                       │
                                      ├─▶ 按拍切镜 ◀──────────┘
歌词 .lrc ──解析──▶ 时间轴 ───────────┘        │
                                              ▼
                         逐帧：运镜 → 节拍脉冲 → 暗角/颗粒 → 闪白 → 淡入淡出 → 字幕
                                              │
                                              ▼
                                    rawvideo 管道 ──▶ ffmpeg（H.264 + AAC）
```

几个实现上的取舍：

**为什么不用 librosa。** librosa 会拖进 numba、soundfile 等一串编译型依赖，装起来慢、在部分环境还会失败。这里用 `scipy.signal.stft` 算谱通量，再用自相关 + 梳状滤波定 BPM 和相位，代码不到 150 行，对流行乐的鼓点足够准。

**为什么不用 moviepy。** moviepy 逐帧合成再编码，中间要落临时文件，速度慢且不好控制画质参数。这里直接把 RGB 字节写进 ffmpeg 的 stdin，省掉磁盘 IO，也能自由指定编码器。

**为什么镜头长度要限制在 2~4.5 秒。** 太短像幻灯片闪烁，太长会失去卡点感。实际取「每张图平均能分到的时长」并夹在这个区间，再吸附到整数拍（2/4/8 拍），保证切口永远落在拍上。

## 调优建议

| 现象 | 怎么调 |
|---|---|
| BPM 测出来是实际的两倍/一半 | 用 `--bpm 128` 手动指定；或先 `--dry-run` 看拍点是否对得上 |
| 镜头切得太快/太慢 | `--beats-per-shot 8`（慢一倍）或 `4`（快一倍） |
| 想要更强烈的卡点 | `--style pulse`，脉冲和闪白都会加强 |
| 画面太暗 | `--style minimal`（暗角最轻），或换更亮的图 |
| 素材太少、循环重复明显 | 多准备几张图；程序会顺序轮转且避免相邻重复 |
| 字幕挡住了画面重点 | 换构图把主体放中上部的图；字幕固定在底部 88% 处 |

## 歌词格式

`.lrc`（推荐，最省事）：

```
[00:02.00]夜色把城市调成了静音
[00:06.00]霓虹在车窗上一格一格地走
```

`.srt` 也支持，带 `-->` 时间轴的标准字幕文件即可。

## 目录结构

```
mvgen/
  audio.py      ffmpeg 解码、时长探测
  beats.py      onset 包络、BPM 估计、拍点跟踪
  plan.py       按拍切镜、图片分配、运镜选择
  effects.py    Ken Burns、脉冲、暗角、颗粒、字幕绘制
  lyrics.py     LRC / SRT 解析
  render.py     逐帧渲染 + ffmpeg 管道编码
  cli.py        命令行
examples/
  make_demo.py  一键生成演示素材
```

## 常见问题

**Q：报 `未找到 ffmpeg`。**
装 ffmpeg 并确认终端里 `ffmpeg -version` 有输出；Windows 需要把 ffmpeg 加进 PATH。

**Q：中文歌词显示成方框。**
程序会依次找 Noto Sans CJK、苹方、微软雅黑。Linux 上如果都没有，装一下：`sudo apt install fonts-noto-cjk`。

**Q：渲染很慢。**
1080p30 大约 1.2~1.5 倍实时（40 秒片子约 1 分钟）。想更快就降分辨率或用 `--fps 24`。

**Q：能加转场（叠化、wipe）吗？**
当前是硬切 + 闪白（这是卡点 MV 的主流做法）。要叠化的话，在 `render.py` 的镜头边界处对前后两帧做加权混合即可，改二十行左右。

## License

MIT
