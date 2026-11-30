"""歌词 → 像素场景：把一句歌词翻译成"天空 / 地点 / 物件 / 天气 / 人物"标签。

这是"画面跟着歌词变"的全部逻辑：不做 AI 绘图，也不联网——
用一张中文关键词表把歌词里的意象抽出来，再交给 pixelart 画成像素画。
所以画面是可解释、可复现的：改词典就能改画面。

词典匹配规则：同一类别里按词长倒序匹配，先命中的生效
（"深夜"比"夜"优先，避免把"深夜"识别成普通的"夜"）。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace

NIGHT, DUSK, DAWN, DAY = "night", "dusk", "dawn", "day"

# ---------------------------------------------------------------- 词典
# 每项：(关键词, 值)。同类内越靠前越优先，所以长词放在前面。

_SKY: list[tuple[str, str]] = [
    ("深更半夜", NIGHT), ("凌晨", NIGHT), ("深夜", NIGHT), ("午夜", NIGHT),
    ("夜晚", NIGHT), ("夜里", NIGHT), ("黑夜", NIGHT), ("星空", NIGHT), ("夜色", NIGHT),
    ("夜里", NIGHT), ("半夜", NIGHT), ("夜", NIGHT), ("黑", NIGHT), ("night", NIGHT),
    ("黄昏", DUSK), ("日落", DUSK), ("夕阳", DUSK), ("傍晚", DUSK),
    ("晚霞", DUSK), ("落日", DUSK), ("天色", DUSK), ("dusk", DUSK),
    ("清晨", DAWN), ("黎明", DAWN), ("日出", DAWN), ("天亮", DAWN),
    ("朝阳", DAWN), ("早晨", DAWN), ("早上", DAWN), ("dawn", DAWN),
    ("白天", DAY), ("阳光", DAY), ("晴天", DAY), ("正午", DAY),
    ("午后", DAY), ("夏日", DAY), ("晴", DAY), ("day", DAY),
]

_PLACE: list[tuple[str, str]] = [
    ("地铁站", "station"), ("站台", "station"), ("车站", "station"), ("机场", "station"),
    ("火车站", "station"), ("月台", "station"),
    ("人山人海", "city"), ("人海", "city"), ("大城市", "city"), ("城市", "city"), ("街上", "city"), ("街角", "city"),
    ("街头", "city"), ("街道", "city"), ("马路", "city"), ("高楼", "city"),
    ("霓虹", "city"), ("天台", "city"), ("楼顶", "city"), ("city", "city"),
    ("海边", "sea"), ("海岸", "sea"), ("沙滩", "sea"), ("大海", "sea"),
    ("海浪", "sea"), ("水面", "sea"), ("湖面", "sea"), ("水中", "sea"),
    ("水波", "sea"), ("湖水", "sea"), ("江水", "sea"), ("潮", "sea"),
    ("海", "sea"), ("河", "sea"), ("湖", "sea"), ("港湾", "sea"),
    ("山顶", "mountain"), ("山谷", "mountain"), ("雪山", "mountain"),
    ("山", "mountain"), ("峰", "mountain"), ("mountain", "mountain"),
    ("森林", "forest"), ("树林", "forest"), ("树", "forest"), ("林间", "forest"),
    ("公路", "road"), ("高速", "road"), ("国道", "road"), ("路上", "road"),
    ("公路", "road"), ("路", "road"), ("road", "road"),
    ("旷野", "field"), ("田野", "field"), ("草原", "field"), ("沙漠", "field"),
    ("麦田", "field"), ("原野", "field"), ("田野", "field"),
    ("房间", "room"), ("窗台", "room"), ("窗前", "room"), ("屋顶", "room"),
    ("床上", "room"), ("房里", "room"), ("room", "room"),
]

_OBJECT: list[tuple[str, str]] = [
    ("霓虹灯", "neon"), ("路灯", "lamp"), ("信号灯", "lamp"), ("灯", "lamp"),
    ("车", "car"), ("汽车", "car"), ("公交", "car"),
    ("火车", "train"), ("列车", "train"), ("地铁", "train"),
    ("船", "boat"), ("帆", "boat"), ("飞机", "plane"),
    ("烟花", "firework"), ("烟火", "firework"),
    ("花", "flower"), ("气球", "balloon"), ("鸟", "bird"),
    ("月亮", "moon"), ("月", "moon"), ("月牙", "moon"),
    ("太阳", "sun"), ("阳光", "sun"),
    ("星", "star"), ("银河", "star"), ("星海", "star"),
]

_WEATHER: list[tuple[str, str]] = [
    ("下雨", "rain"), ("暴雨", "rain"), ("大雨", "rain"), ("小雨", "rain"),
    ("雨", "rain"), ("rain", "rain"),
    ("下雪", "snow"), ("大雪", "snow"), ("雪花", "snow"), ("雪", "snow"),
    ("雾", "fog"), ("霾", "fog"), ("云", "cloud"), ("cloud", "cloud"),
    ("雷", "thunder"), ("闪电", "thunder"), ("风", "wind"), ("wind", "wind"),
]

_MOOD: list[tuple[str, str]] = [
    ("回忆", "memory"), ("记得", "memory"), ("从前", "memory"), ("过去", "memory"),
    ("孤单", "alone"), ("寂寞", "alone"), ("一个人", "alone"), ("孤独", "alone"),
    ("自由", "free"), ("飞", "fly"), ("梦", "dream"), ("远方", "far"),
    ("想念", "miss"), ("思念", "miss"), ("想", "miss"),
    ("泪", "tear"), ("哭", "tear"), ("笑", "smile"), ("暖", "warm"), ("冷", "cold"),
    ("光", "light"), ("亮", "light"),
]

# 出现这些词才画人物剪影：人物是"画面主体"，不能每句都出现
_PERSON: list[tuple[str, str]] = [
    ("我们", "we"), ("少年", "boy"), ("女孩", "girl"), ("男孩", "boy"),
    ("孩子", "kid"), ("她", "her"), ("他", "him"), ("你", "you"), ("我", "me"),
]

_ALL = {
    "sky": _SKY, "place": _PLACE, "obj": _OBJECT,
    "weather": _WEATHER, "mood": _MOOD, "person": _PERSON,
}


def _match(text: str, table: list[tuple[str, str]]) -> list[str]:
    """返回该类别命中的全部值（去重、保持出现顺序）。"""
    low = text.lower()
    hits: list[tuple[int, str]] = []
    for word, val in table:
        pos = low.find(word)
        if pos >= 0:
            hits.append((pos, val))
    hits.sort(key=lambda x: x[0])
    out: list[str] = []
    for _, v in hits:
        if v not in out:
            out.append(v)
    return out


@dataclass(frozen=True)
class SceneSpec:
    sky: str = DUSK
    place: str = "field"
    objs: tuple[str, ...] = ()
    weather: tuple[str, ...] = ()
    person: bool = False
    person_kind: str = ""
    cast: int = 0          # 画面里有几个人：0 空镜 / 1 单人 / 2 双人
    face: str = "calm"     # 表情：calm / smile / sad
    mood: str = ""
    text: str = ""
    variant: int = 0
    # 歌词里是否"明说了"天空/地点：没说明的由分段调度来铺，避免全片一个景
    explicit_sky: bool = False
    explicit_place: bool = False

    @property
    def key(self) -> str:
        """缓存指纹：同样的场景类型 + 同样的构图变体 → 复用同一张底图。"""
        return "|".join([
            self.sky, self.place, ",".join(self.objs),
            ",".join(self.weather), str(self.person), self.person_kind,
            str(self.cast), self.face,
            self.mood, str(self.variant),
        ])


def build_spec(text: str, variant: int = 0) -> SceneSpec:
    """把一句歌词解析成场景规格。"""
    clean = re.sub(r"[\[\]（）()【】]", " ", text)

    sky_hits = _match(clean, _SKY)
    place_hits = _match(clean, _PLACE)
    objs = _match(clean, _OBJECT)
    weather = _match(clean, _WEATHER)
    mood_hits = _match(clean, _MOOD)
    person_hits = _match(clean, _PERSON)

    # 人数与表情：歌词里有"我们"就两个人（对唱/并肩），只有"我/你"就一个人。
    # 表情跟着词走——唱"笑"不该哭，"寂寞"也不该笑。
    cast = 0
    if person_hits:
        cast = 2 if "we" in person_hits else 1
    elif len(clean.strip()) >= 5:
        # 情歌里大半句子是"对着某个人唱"，没写人称也给一个人，画面才不空；
        # 只有"特别的人"这种 4 字标题句留空镜当封面。
        cast = 1
    if not cast and any(w in clean for w in ("一个人", "独自", "自己", "影子")):
        cast = 1
    face = "calm"
    if any(w in clean for w in ("笑", "幸福", "快乐", "甜蜜", "温暖")):
        face = "smile"
    elif any(w in clean for w in ("泪", "哭", "寂寞", "孤单", "孤独", "心疼", "难舍", "失败")):
        face = "sad"

    # 只有歌词里真写了"夜/海/街"这类名词才算明说；心情词不直接换景，
    # 否则一句一换景会闪成幻灯片（"心疼"和"寂寞"不该各给一个画面）。
    sky = sky_hits[0] if sky_hits else ""
    explicit_sky = bool(sky)
    if not sky:
        # 没写时段时按意象推断：有星/月 → 夜，有太阳 → 白天
        if "star" in objs or "moon" in objs:
            sky = NIGHT
        elif "sun" in objs:
            sky = DAY
        else:
            sky = DUSK

    place = place_hits[0] if place_hits else ""
    explicit_place = bool(place)
    if not place:
        # 没写地点时按物件推断
        if "train" in objs or "car" in objs:
            place = "road"
        elif "boat" in objs:
            place = "sea"
        elif "bird" in objs or "flower" in objs:
            place = "field"
        else:
            place = "field"

    # 天空里天然存在的东西不再重复画成"物件"
    objs = [o for o in objs if o not in ("sun", "moon", "star")]
    if sky == NIGHT:
        objs = ["moon"] + objs + ["star"] if "moon" not in objs else objs + ["star"]
    elif sky in (DAWN, DAY) and "sun" not in objs:
        objs = objs + ["sun"]

    # 雾/云本身占天空，不叠加雨雪
    if "fog" in weather or "cloud" in weather:
        weather = [w for w in weather if w not in ("rain", "snow")]

    # 语义反转：说了"雨停/放晴"，就不该再画雨
    if any(w in clean for w in ("雨停", "雨过", "放晴", "转晴", "雨住")):
        weather = [w for w in weather if w != "rain"]
        if "sun" not in objs and sky == DUSK:
            sky = DAWN
    if "雪停" in clean:
        weather = [w for w in weather if w != "snow"]

    return SceneSpec(
        sky=sky,
        place=place,
        objs=tuple(dict.fromkeys(objs))[:4],
        weather=tuple(dict.fromkeys(weather))[:2],
        person=bool(person_hits),
        person_kind=person_hits[0] if person_hits else "",
        cast=cast,
        face=face,
        mood=mood_hits[0] if mood_hits else "",
        text=text,
        variant=variant,
        explicit_sky=explicit_sky,
        explicit_place=explicit_place,
    )


# ---------------------------------------------------------------- 分段调度
# 一段"叙事弧"：整首歌按时间切成若干段，没写明场景的句子套用当前段的景，
# 这样画面会跟着主歌/副歌推进，而不是 4 分钟盯着一片黄昏旷野。
_STAGE_ARC: list[tuple[str, str]] = [
    (DUSK, "field"),    # 前奏 + 主歌一开头：开阔黄昏
    (DUSK, "road"),     # 主歌一推进：路
    (NIGHT, "city"),    # 副歌一：城市夜色
    (NIGHT, "city"),
    (DAWN, "sea"),      # 主歌二：天亮了，海
    (DAWN, "sea"),
    (DAY, "field"),     # 副歌二：白昼旷野
    (DAY, "field"),
    (DUSK, "sea"),      # 桥段：黄昏的海
    (NIGHT, "city"),    # 最后副歌：回到城市夜色
    (NIGHT, "city"),
    (DAWN, "field"),    # 尾奏：清晨
]


def dress_stages(specs: list[SceneSpec], mids: list[float], duration: float,
                 stages: int | None = None) -> list[SceneSpec]:
    """给"没写场景"的句子补上所在段落的天空/地点。

    specs 与 mids（每句在时间轴上的中点，秒）一一对应，duration 为总时长。
    明写了天空/地点的句子保持不变——歌词说了海就是海。
    """
    n = len(specs)
    if n == 0:
        return specs
    total = len(_STAGE_ARC) if stages is None else max(1, stages)
    out: list[SceneSpec] = []
    for i, s in enumerate(specs):
        frac = (mids[i] if i < len(mids) else 0.0) / max(duration, 1e-6)
        idx = max(0, min(total - 1, int(frac * total)))
        arc_sky, arc_place = _STAGE_ARC[idx % len(_STAGE_ARC)]
        sky = s.sky if s.explicit_sky else arc_sky
        place = s.place if s.explicit_place else arc_place
        if not s.explicit_sky:
            # 天空换了，靠"夜里才有月亮星星"这类物件也得跟着换
            objs = tuple(o for o in s.objs if o not in ("moon", "star", "sun"))
            if sky == NIGHT:
                objs = ("moon",) + objs + ("star",)
            elif sky in (DAWN, DAY):
                objs = objs + ("sun",)
        else:
            objs = s.objs
        out.append(replace(s, sky=sky, place=place, objs=objs))
    return out


def spec_seed(spec: SceneSpec) -> int:
    """由场景指纹算稳定 seed：同一场景每次渲染出的楼群/星星位置都一样。"""
    h = hashlib.md5(spec.key.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def fallback_specs(n: int) -> list[SceneSpec]:
    """没有歌词时的纯音乐画面：几个意象轮换，避免一条画面看到底。"""
    pool = [
        "深夜的城市 灯火在远处亮着",
        "海边的风 吹过没有人的沙滩",
        "公路一直向前 伸进黄昏里",
        "星空很安静 山脊是黑色的",
        "清晨的雾 慢慢散开",
    ]
    return [build_spec(pool[i % len(pool)], variant=i // len(pool)) for i in range(n)]
