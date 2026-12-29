"""Role-aware, catalogue-driven validation for scale-lexicon instructions.

The validator separates four roles instead of scanning for target words:

* the pattern noun is the object of a drawing verb (``drawn`` role);
* the asset noun owns the marked square (``asset`` role);
* the size belongs to the drawn object, not to the square or the asset;
* the position belongs to the marked square.

Names in ``catalog.json`` are matched as whole noun phrases first.  This is
important for forms such as ``wine bottle`` (a category) versus ``bottle``
(an asset), and for the same-form decorations ``apple`` on ``apple`` or a
``square`` inside the marked ``square``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Optional

from ._catalog import (
    ASSET_ALTS,
    ASSET_SURFACES,
    ASSET_ALL_RE,
    ASSETS,
    CATEGORIES,
    CATEGORY_ALTS,
    CATEGORY_ALL_RE,
    CATEGORY_SURFACES,
    POSITIONS,
    SIZES,
    normalize_text,
)

# The offline package is an optional sibling.  Import it without altering
# sys.path, and keep a small built-in fallback for a copied scalelex tree.
try:  # pragma: no cover - which branch runs depends on how labels is imported
    from offline.armplot.intent import check_intent as _offline_check_intent
except Exception:  # pragma: no cover
    try:
        from ..offline.armplot.intent import check_intent as _offline_check_intent
    except Exception:  # pragma: no cover
        _offline_check_intent = None


# Public, stable reason codes.  Tests and callers should generally only
# require an empty/non-empty list, but stable codes make diagnostics easier.
ERR_LANG = "lang:unsupported"
ERR_TEXT = "text:empty"
ERR_TARGET_MAPPING = "target:not_a_mapping"
ERR_UNKNOWN_ASSET = "target:unknown_asset"
ERR_UNKNOWN_CATEGORY = "target:unknown_category"
ERR_INVALID_SIZE = "target:invalid_size"
ERR_INVALID_POSITION = "target:invalid_position"
ERR_CATEGORY_ROLE = "role:category_missing_or_misplaced"
ERR_ASSET_ROLE = "role:asset_missing_or_misplaced"
ERR_FRAME = "frame:missing_marked_square"
ERR_SIZE_MISSING = "size:missing"
ERR_SIZE_MISMATCH = "size:mismatch"
ERR_SIZE_AMBIGUOUS = "size:ambiguous"
ERR_POSITION_MISSING = "position:missing"
ERR_POSITION_MISMATCH = "position:mismatch"
ERR_POSITION_AMBIGUOUS = "position:ambiguous"
ERR_COLOR = "constraint:extra_color"
ERR_TOOL = "constraint:extra_tool"
ERR_MATERIAL = "constraint:extra_material"
ERR_STYLE = "constraint:extra_style"
ERR_COUNT = "constraint:extra_count"
ERR_ROTATION = "constraint:extra_rotation"
ERR_META = "constraint:extra_meta"
ERR_EXTRA_CATEGORY = "constraint:extra_category"
ERR_EXTRA_FRAME = "constraint:extra_frame_or_task"

_SUPPORTED_LANGS = ("en", "zh")
_ZH_SIZE_WORDS = {"small": "小号", "medium": "中号", "large": "大号"}
_ZH_POSITION_WORDS = {
    "lower left": "左下角",
    "bottom center": "底部中央",
    "lower right": "右下角",
    "middle left": "左侧中部",
    "center": "正中央",
    "middle right": "右侧中部",
    "upper left": "左上角",
    "top center": "顶部中央",
    "upper right": "右上角",
}


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _add(errors: list[str], code: Optional[str]) -> None:
    if code and code not in errors:
        errors.append(code)


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _overlap_any(span: tuple[int, int], spans: Sequence[tuple[int, int]]) -> bool:
    return any(_overlap(span, other) for other in spans)


def _mask_spans(text: str, spans: Sequence[tuple[int, int]]) -> str:
    """Replace allowed spans with a non-word sentinel, preserving offsets."""
    chars = list(text)
    for start, end in spans:
        for index in range(max(0, start), min(len(chars), end)):
            if not chars[index].isspace():
                chars[index] = "\ue000"
    return "".join(chars)


@dataclass(frozen=True)
class _DrawHit:
    start: int
    end: int
    verb_start: int
    verb_end: int
    surface: str
    keys: frozenset
    pre_size: Optional[str] = None
    kind: str = "direct"


@dataclass(frozen=True)
class _AssetHit:
    start: int
    end: int
    surface: str
    keys: frozenset


@dataclass(frozen=True)
class _Frame:
    start: int
    end: int
    strong: bool


# ---------------------------------------------------------------------------
# Size lexicon
# ---------------------------------------------------------------------------

_EN_SIZE_SPECS = {
    "small": (
        r"small(?:\s+(?:sized|size))?",
        r"tiny",
        r"little",
        r"miniature",
        r"mini",
        r"compact",
        r"petite",
    ),
    "medium": (
        r"medium(?:\s+(?:sized|size))?",
        r"middle\s+sized",
        r"mid\s+sized",
        r"mid\s+size",
        r"midsize",
        r"moderate",
    ),
    "large": (
        r"large(?:\s+(?:sized|size))?",
        r"big(?:\s+sized)?",
        r"full\s+sized",
        r"full\s+size",
        r"oversized",
        r"giant",
        r"jumbo",
        r"huge",
    ),
}
_EN_SIZE_ENTRIES = [
    (value, pattern)
    for value, patterns in _EN_SIZE_SPECS.items()
    for pattern in patterns
]
_EN_SIZE_ENTRIES.sort(key=lambda item: (-len(item[1]), item[1]))
_EN_SIZE_ALT = "(?:" + "|".join(pattern for _, pattern in _EN_SIZE_ENTRIES) + ")"
_EN_SIZE_CLASSIFIERS = [
    (value, re.compile(r"^(?:" + pattern + r")$"))
    for value, pattern in _EN_SIZE_ENTRIES
]

_ZH_SIZE_TERMS = {
    "small": ("小号", "小尺寸", "小型", "迷你型", "迷你", "小巧", "小小"),
    "medium": (
        "中号尺寸",
        "中等尺寸",
        "中等大小",
        "中号大小",
        "中尺寸",
        "中型",
        "中号",
        "中等",
    ),
    "large": ("大号尺寸", "大尺寸", "超大号", "超大", "大号", "大型", "巨型", "大大"),
}
_ZH_SIZE_TERMS_BY_WORD = {
    term: value for value, terms in _ZH_SIZE_TERMS.items() for term in terms
}
_ZH_SIZE_ALT = "(?:" + "|".join(
    re.escape(term)
    for term in sorted(_ZH_SIZE_TERMS_BY_WORD, key=lambda term: (-len(term), term))
) + ")"


def _classify_size(surface: Optional[str], lang: str) -> Optional[str]:
    if not surface:
        return None
    value = normalize_text(surface)
    if lang == "zh":
        return _ZH_SIZE_TERMS_BY_WORD.get(value)
    for canonical, rx in _EN_SIZE_CLASSIFIERS:
        if rx.fullmatch(value):
            return canonical
    return None


# ---------------------------------------------------------------------------
# Drawing verbs and the drawn-object slot
# ---------------------------------------------------------------------------

_EN_DRAW_VERBS = r"(?:draw(?:ing)?|sketch(?:ing)?|doodling|doodle|illustrat(?:e|ing)|paint(?:ing)?)"
_ZH_DRAW_VERBS = r"(?:绘制|描画|勾画|手绘|绘画|绘图|描摹|画)"
_ZH_CLASSIFIERS = (
    "条|个|只|颗|朵|棵|道|张|座|把|架|辆|本|杯|块|枚|串|片|根|头|匹|艘|台|支|"
    "幅|件|对|双|群|束|排|组|株|顶|场|阵|部|册|盏|面|扇|口|间|栋|轮|层|份|次|遍|批|堆|套"
)
_ZH_Q = (
    r"(?:(?:[一二两三四五六七八九十百千万亿0-9]+\s*)?(?:"
    + _ZH_CLASSIFIERS
    + r")\s*)?"
)

_EN_CAT_GROUP = r"(?P<cat>(?<![a-z0-9])(?:" + CATEGORY_ALTS["en"] + r")(?![a-z0-9]))"
_EN_ASSET_GROUP = r"(?P<asset>(?<![a-z0-9])(?:" + ASSET_ALTS["en"] + r")(?![a-z0-9]))"

_EN_DIRECT_DRAW_RE = re.compile(
    r"\b(?P<verb>"
    + _EN_DRAW_VERBS
    + r")\s+(?:(?:me|us|for\s+me|for\s+us)\s+)?"
    + r"(?:(?:a|an|the|this|that|one)\s+)?"
    + r"(?:(?P<pre_size>"
    + _EN_SIZE_ALT
    + r")\s+)?"
    + _EN_CAT_GROUP
)
_EN_FRONTED_DRAW_RE = re.compile(
    r"(?<![a-z0-9])(?:(?:a|an|the)\s+)?"
    + r"(?:(?P<pre_size>"
    + _EN_SIZE_ALT
    + r")\s+)?"
    + _EN_CAT_GROUP
    + r"\s+(?:is|was)\s+(?:what|the\s+(?:pattern|shape|thing|object|image|drawing|figure|picture))\b"
    + r"[^.!?;]{0,120}?\b(?P<verb>"
    + _EN_DRAW_VERBS
    + r")\b"
)
_EN_CLEFT_DRAW_RE = re.compile(
    r"\bit(?:'s|\s+is)\s+(?:(?:a|an|the)\s+)?"
    + r"(?:(?P<pre_size>"
    + _EN_SIZE_ALT
    + r")\s+)?"
    + _EN_CAT_GROUP
    + r"\s+(?:that|which)\s+[^.!?;]{0,110}?\b(?P<verb>"
    + _EN_DRAW_VERBS
    + r")\b"
)

_ZH_DIRECT_DRAW_RE = re.compile(
    r"(?P<verb>"
    + _ZH_DRAW_VERBS
    + r")\s*(?:好|出|上|下|了)?\s*(?:(?:这|那)\s*)?"
    + _ZH_Q
    + r"(?:(?P<pre_size>"
    + _ZH_SIZE_ALT
    + r")\s*的?\s*)?"
    + r"(?P<cat>"
    + CATEGORY_ALTS["zh"]
    + r")"
)
_ZH_BA_DRAW_RE = re.compile(
    r"(?:把|将)\s*(?:(?:这|那)\s*)?"
    + _ZH_Q
    + r"(?:(?P<pre_size>"
    + _ZH_SIZE_ALT
    + r")\s*的?\s*)?"
    + r"(?P<cat>"
    + CATEGORY_ALTS["zh"]
    + r")\s*[，,]?\s*(?:(?:给|来)\s*)?(?P<verb>"
    + _ZH_DRAW_VERBS
    + r")"
)
_ZH_TOPIC_DRAW_RE = re.compile(
    r"(?:^|[。！？；!?;，,：:\n]\s*)(?:(?:这|那)\s*)?"
    + _ZH_Q
    + r"(?:(?P<pre_size>"
    + _ZH_SIZE_ALT
    + r")\s*的?\s*)?"
    + r"(?P<cat>"
    + CATEGORY_ALTS["zh"]
    + r")\s*[，,]?\s*(?:(?:就|请|麻烦|劳驾|可以|要|得|来|然后|再|先|现在|接下来|下面|帮我|帮忙)\s*)+"
    + r"(?P<verb>"
    + _ZH_DRAW_VERBS
    + r")\s*(?:在|到|于|成|上|下|出)"
)


# ---------------------------------------------------------------------------
# Marked-square expressions
# ---------------------------------------------------------------------------

_EN_FRAME_ADJ_PATTERN = (
    r"(?:marked(?:\s+out)?|reference|indicated|designated|target|blank|positioning|guide|"
    r"given|specified|printed|drawn|outlined|shown|assigned|cut\s+out|labeled|labelled|"
    r"highlighted|defined|selected)"
)
_EN_FRAME_NOUN_PATTERN = r"(?:square|box|frame|patch|area|region|grid)"
_EN_STRONG_FRAME_RE = re.compile(
    r"(?<![a-z0-9])(?:(?:"
    + _EN_FRAME_ADJ_PATTERN
    + r")\s+){1,2}(?:"
    + r"(?:square(?:\s+(?:frame|box|area|region|patch|grid|marker|guide|outline))?)"
    + r"|(?:box|frame|patch|area|region|grid)"
    + r")(?![a-z0-9])"
    + r"|(?<![a-z0-9])square\s+(?:frame|box|area|region|patch|grid|marker|guide|outline)(?![a-z0-9])"
)
_EN_WEAK_FRAME_RE = re.compile(r"(?<![a-z0-9])(?:square|box)(?![a-z0-9])")

_ZH_FRAME_MOD = (
    r"(?:标出(?:的)?|标有(?:的)?|标记(?:的)?|标注(?:的)?|指定(?:的)?|给定(?:的)?|"
    r"目标(?:的)?|参考(?:的)?|空白(?:的)?|定位(?:的)?|画出(?:的)?|绘制(?:的)?|"
    r"印有(?:的)?|印着(?:的)?|印刷(?:的)?)"
)
_ZH_FRAME_ALL_NOUNS = (
    "正方形区域",
    "方形区域",
    "定位方框",
    "正方形框",
    "标记区域",
    "方形框",
    "定位框",
    "参考框",
    "标记框",
    "参考区",
    "方格图",
    "标记区",
    "正方形",
    "方形",
    "方块",
    "方框",
    "方格",
    "格子",
)
_ZH_FRAME_INHERENT_NOUNS = tuple(
    term for term in _ZH_FRAME_ALL_NOUNS if term not in ("正方形", "方形")
)
_ZH_FRAME_ALL_NOUN_ALT = "|".join(
    re.escape(term)
    for term in sorted(_ZH_FRAME_ALL_NOUNS, key=lambda term: (-len(term), term))
)
_ZH_FRAME_INHERENT_ALT = "|".join(
    re.escape(term)
    for term in sorted(_ZH_FRAME_INHERENT_NOUNS, key=lambda term: (-len(term), term))
)
_ZH_STRONG_FRAME_RE = re.compile(
    r"(?:那个|这个)?\s*(?:"
    + _ZH_FRAME_MOD
    + r")\s*(?:那个|这个)?\s*(?:"
    + _ZH_FRAME_ALL_NOUN_ALT
    + r")|(?:"
    + _ZH_FRAME_INHERENT_ALT
    + r")"
)
_ZH_WEAK_FRAME_RE = re.compile(r"正方形|方形")


def _unique_frames(frames: Sequence[_Frame]) -> list[_Frame]:
    seen = {(frame.start, frame.end): frame for frame in frames}
    return sorted(seen.values(), key=lambda frame: (frame.start, frame.end))


def _frame_clusters(frames: Sequence[_Frame]) -> list[tuple[int, int]]:
    """Merge overlapping frame expressions (e.g. 'reference square frame')."""
    merged: list[list[int]] = []
    for frame in sorted(frames, key=lambda item: (item.start, item.end)):
        if merged and frame.start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], frame.end)
        else:
            merged.append([frame.start, frame.end])
    return [(start, end) for start, end in merged]


def _find_strong_frames(text: str, lang: str) -> list[_Frame]:
    rx = _EN_STRONG_FRAME_RE if lang == "en" else _ZH_STRONG_FRAME_RE
    return _unique_frames(
        _Frame(match.start(), match.end(), True) for match in rx.finditer(text)
    )


def _find_weak_frames(
    text: str, lang: str, strong: Sequence[_Frame], draws: Sequence[_DrawHit]
) -> list[_Frame]:
    blocked = [(frame.start, frame.end) for frame in strong] + [
        (hit.start, hit.end) for hit in draws
    ]
    rx = _EN_WEAK_FRAME_RE if lang == "en" else _ZH_WEAK_FRAME_RE
    frames = []
    for match in rx.finditer(text):
        spa = match.span()
        if not _overlap_any(spa, blocked):
            frames.append(_Frame(spa[0], spa[1], False))
    return _unique_frames(frames)


# ---------------------------------------------------------------------------
# Asset and drawn-object mentions
# ---------------------------------------------------------------------------


def _find_asset_mentions(text: str, lang: str) -> list[_AssetHit]:
    hits = []
    for match in ASSET_ALL_RE[lang].finditer(text):
        surface = match.group("asset").casefold()
        hits.append(
            _AssetHit(
                match.start("asset"),
                match.end("asset"),
                surface,
                frozenset(ASSET_SURFACES[lang].get(surface, ())),
            )
        )
    return hits


def _find_drawn_hits(
    text: str, lang: str, strong_frames: Sequence[_Frame]
) -> list[_DrawHit]:
    hits: dict[tuple, _DrawHit] = {}
    if lang == "en":
        patterns = (
            (_EN_DIRECT_DRAW_RE, "direct"),
            (_EN_FRONTED_DRAW_RE, "fronted"),
            (_EN_CLEFT_DRAW_RE, "cleft"),
        )
    else:
        patterns = (
            (_ZH_DIRECT_DRAW_RE, "direct"),
            (_ZH_BA_DRAW_RE, "ba"),
            (_ZH_TOPIC_DRAW_RE, "topic"),
        )
    for pattern, kind in patterns:
        for match in pattern.finditer(text):
            surface = match.group("cat").casefold()
            keys = frozenset(CATEGORY_SURFACES[lang].get(surface, ()))
            pre_size = _classify_size(match.groupdict().get("pre_size"), lang)
            hit = _DrawHit(
                match.start("cat"),
                match.end("cat"),
                match.start("verb"),
                match.end("verb"),
                surface,
                keys,
                pre_size,
                kind,
            )
            hits[(hit.start, hit.end, hit.verb_start, hit.verb_end, kind)] = hit
    result = list(hits.values())
    if lang == "zh":
        strong_spans = [(frame.start, frame.end) for frame in strong_frames]
        result = [
            hit
            for hit in result
            if not (hit.kind == "topic" and _overlap_any((hit.start, hit.end), strong_spans))
        ]
    result.sort(key=lambda hit: (hit.start, hit.end, hit.verb_start))
    return result


_EN_ASSET_OBJECT_RE = re.compile(
    r"\b(?P<verb>"
    + _EN_DRAW_VERBS
    + r")\s+(?:(?:me|us|for\s+me|for\s+us)\s+)?"
    + r"(?:(?:a|an|the|this|that|one)\s+)?"
    + r"(?:(?:"
    + _EN_SIZE_ALT
    + r")\s+)?"
    + _EN_ASSET_GROUP
)
_ZH_ASSET_OBJECT_RE = re.compile(
    r"(?P<verb>"
    + _ZH_DRAW_VERBS
    + r")\s*(?:好|出|上|下|了)?\s*(?:(?:这|那)\s*)?"
    + _ZH_Q
    + r"(?:(?:"
    + _ZH_SIZE_ALT
    + r")\s*的?\s*)?"
    + r"(?P<asset>"
    + ASSET_ALTS["zh"]
    + r")"
)
_ZH_BA_ASSET_RE = re.compile(
    r"(?:把|将)\s*(?:(?:这|那)\s*)?"
    + _ZH_Q
    + r"(?:(?:"
    + _ZH_SIZE_ALT
    + r")\s*的?\s*)?"
    + r"(?P<asset>"
    + ASSET_ALTS["zh"]
    + r")\s*[，,]?\s*(?:(?:给|来)\s*)?(?:"
    + _ZH_DRAW_VERBS
    + r")"
)
_ZH_TOPIC_ASSET_RE = re.compile(
    r"(?:^|[。！？；!?;，,：:\n]\s*)(?:(?:这|那)\s*)?"
    + _ZH_Q
    + r"(?:(?:"
    + _ZH_SIZE_ALT
    + r")\s*的?\s*)?"
    + r"(?P<asset>"
    + ASSET_ALTS["zh"]
    + r")\s*[，,]?\s*(?:(?:就|请|麻烦|劳驾|可以|要|得|来|然后|再|先|现在|接下来|下面|帮我|帮忙)\s*)+(?:"
    + _ZH_DRAW_VERBS
    + r")\s*(?:在|到|于|成|上|下|出)"
)


def _asset_object_spans(text: str, lang: str) -> list[tuple[int, int]]:
    if lang == "en":
        return [match.span("asset") for match in _EN_ASSET_OBJECT_RE.finditer(text)]
    spans = []
    for pattern in (_ZH_ASSET_OBJECT_RE, _ZH_BA_ASSET_RE, _ZH_TOPIC_ASSET_RE):
        spans.extend(match.span("asset") for match in pattern.finditer(text))
    return spans


# ---------------------------------------------------------------------------
# Linking the target asset to the reference frame
# ---------------------------------------------------------------------------

_EN_ASSET_TO_FRAME_BETWEEN_RE = re.compile(
    r"^\s*,?\s*(?:'s|s'|')?\s*(?:(?:(?:"
    + _EN_FRAME_ADJ_PATTERN
    + r")|(?:"
    + _EN_SIZE_ALT
    + r"))\s+)*$"
)
_EN_FRAME_TO_ASSET_BETWEEN_RE = re.compile(
    r"^\s*,?\s*(?:(?:that\s+is|which\s+is|is|was|has\s+been|located|positioned|placed|"
    r"situated|found|printed|drawn|marked|shown|indicated|outlined|defined|painted|written)\s+)*"
    r"(?:on|of|in|inside|within|at|for|onto|upon|from)\s+(?:the\s+|this\s+|that\s+)?"
    r"(?:(?:front|back|side|surface|top|bottom|left|right)\s+(?:of|side\s+of)\s+)?"
    r"(?:(?:"
    + _EN_SIZE_ALT
    + r")\s+)?\s*$"
)
_EN_LOCATIVE_PREFIX_RE = re.compile(
    r"(?:on|in|inside|within|for|at|onto|upon|of|from|near|around|against)\s+"
    r"(?:the\s+|this\s+|that\s+)?"
    r"(?:(?:front|back|side|surface|top|bottom|left|right)\s+(?:of|side\s+of)\s+)?"
    r"(?:(?:"
    + _EN_SIZE_ALT
    + r")\s+)?$"
)
_ZH_ASSET_TO_FRAME_BETWEEN_RE = re.compile(
    r"^\s*(?:(?:的|上|上面|上边|上部|表面|正面|背面|侧面|外壳|身上|里头|里面|里|内|中|"
    r"那个|这个|那|这|标出(?:的)?|标有(?:的)?|标记(?:的)?|标注(?:的)?|指定(?:的)?|"
    r"给定(?:的)?|参考(?:的)?|空白(?:的)?|定位(?:的)?|画出(?:的)?|绘制(?:的)?|"
    r"印有(?:的)?|印着(?:的)?|印刷(?:的)?)\s*)*$"
)
_ZH_FRAME_TO_ASSET_BETWEEN_RE = re.compile(
    r"^\s*[，,]?\s*(?:(?:在|位于|处于|印在|标在|画在|贴在|是|为|有)\s*)*(?:这个|那个|的)?\s*$"
)
_ZH_LOCATIVE_PREFIX_RE = re.compile(
    r"(?:在|于|位于|从|向|朝|到|往|印在|画在|标在|贴在|处于|靠)\s*$"
)

_SENTENCE_BREAKS = {"en": ".!?;\n", "zh": "。！？；!?;\n"}


def _sentence_start(text: str, position: int, lang: str) -> int:
    return max(text.rfind(char, 0, position) for char in _SENTENCE_BREAKS[lang]) + 1


def _same_sentence(text: str, first: int, second: int, lang: str) -> bool:
    if first > second:
        first, second = second, first
    between = text[first:second]
    return not any(char in between for char in _SENTENCE_BREAKS[lang])


def _asset_frame_linked(
    text: str,
    asset: _AssetHit,
    frame: _Frame,
    lang: str,
    contextual: bool = True,
) -> bool:
    asset_span = (asset.start, asset.end)
    frame_span = (frame.start, frame.end)
    if _overlap(asset_span, frame_span):
        return False
    if lang == "en":
        if asset.end <= frame.start:
            between = text[asset.end : frame.start]
            if _EN_ASSET_TO_FRAME_BETWEEN_RE.fullmatch(between):
                return True
        elif frame.end <= asset.start:
            between = text[frame.end : asset.start]
            if _EN_FRAME_TO_ASSET_BETWEEN_RE.fullmatch(between):
                return True
        if contextual and _same_sentence(text, asset.start, frame.start, lang):
            prefix = text[_sentence_start(text, asset.start, lang) : asset.start]
            if _EN_LOCATIVE_PREFIX_RE.search(prefix):
                return True
        return False
    if asset.end <= frame.start:
        between = text[asset.end : frame.start]
        if _ZH_ASSET_TO_FRAME_BETWEEN_RE.fullmatch(between):
            return True
    elif frame.end <= asset.start:
        between = text[frame.end : asset.start]
        if _ZH_FRAME_TO_ASSET_BETWEEN_RE.fullmatch(between):
            return True
    if contextual and _same_sentence(text, asset.start, frame.start, lang):
        prefix = text[_sentence_start(text, asset.start, lang) : asset.start]
        if _ZH_LOCATIVE_PREFIX_RE.search(prefix):
            return True
    return False


def _associate_frames(
    text: str,
    lang: str,
    candidates: Sequence[_Frame],
    usable_assets: Sequence[_AssetHit],
    target_asset: str,
    first_draw_start: Optional[int] = None,
) -> tuple[list[_Frame], bool, list[tuple[int, int]]]:
    target_frames: list[_Frame] = []
    wrong_owner = False
    linked_owner_spans: set[tuple[int, int]] = set()
    first_frame_start = min((frame.start for frame in candidates), default=None)
    for frame in candidates:
        linked = []
        for asset in usable_assets:
            # Broad locative binding ("on the bottle, ... a square") is used
            # for strong frames.  A weak frame gets it only when the asset
            # precedes the first frame-like phrase, or when that weak frame
            # is a fronted location before the first drawing verb.  A later
            # bare "square" cannot become a second frame just because "on
            # the bottle" occurred earlier in the same sentence.
            contextual = frame.strong or (
                first_frame_start is not None and asset.start < first_frame_start
            ) or (
                first_draw_start is not None and frame.start < first_draw_start
            )
            if _asset_frame_linked(text, asset, frame, lang, contextual):
                linked.append(asset)
        if not linked:
            continue
        if any(target_asset in asset.keys for asset in linked):
            target_frames.append(frame)
            linked_owner_spans.update((asset.start, asset.end) for asset in linked)
        if any(target_asset not in asset.keys for asset in linked):
            wrong_owner = True
    return _unique_frames(target_frames), wrong_owner, sorted(linked_owner_spans)


# ---------------------------------------------------------------------------
# Size evidence tied to the drawn object
# ---------------------------------------------------------------------------

_EN_POST_SIZE_RE = re.compile(
    r"^\s*(?:[,;]\s*)?(?:(?:at|in|of|with)\s+)?(?:a\s+|an\s+|the\s+)?"
    r"(?P<size>"
    + _EN_SIZE_ALT
    + r")\s+(?:size|scale)\b"
)
_EN_EXPLICIT_SIZE_RES = (
    re.compile(
        r"\b(?:size|scale)\s*(?:is|should\s+be|must\s+be|of|to|to\s+be|[:=])?\s*(?P<size>"
        + _EN_SIZE_ALT
        + r")\b"
    ),
    re.compile(
        r"\b(?:at|in|of|with|using|use|choose|pick)\s+(?:a\s+|an\s+|the\s+)?(?P<size>"
        + _EN_SIZE_ALT
        + r")\s+(?:size|scale)\b"
    ),
    re.compile(r"\b(?P<size>" + _EN_SIZE_ALT + r")\s+(?:size|scale)\b"),
)
_ZH_EXPLICIT_SIZE_RES = (
    re.compile(
        r"(?:大小|尺寸|规格)\s*(?:为|是|选|选定|定为|设定为|设为|取|用|[:：])?\s*(?P<size>"
        + _ZH_SIZE_ALT
        + r")\s*的?"
    ),
    re.compile(
        r"(?:画成|画得|做成|设为|定为|选为|取为|改为|采用|选用)\s*(?P<size>"
        + _ZH_SIZE_ALT
        + r")\s*的?"
    ),
    re.compile(r"(?P<size>" + _ZH_SIZE_ALT + r")\s*(?:的)?\s*(?:大小|尺寸|规格)"),
)


def _size_values(
    text: str,
    lang: str,
    target_hits: Sequence[_DrawHit],
    strong_frames: Sequence[_Frame],
) -> set[str]:
    values: set[str] = set()
    for hit in target_hits:
        if hit.pre_size:
            values.add(hit.pre_size)
    if lang == "en":
        for hit in target_hits:
            match = _EN_POST_SIZE_RE.match(text[hit.end :])
            if match:
                value = _classify_size(match.group("size"), lang)
                if value:
                    values.add(value)
        for rx in _EN_EXPLICIT_SIZE_RES:
            for match in rx.finditer(text):
                span = match.span()
                if _overlap_any(span, [(f.start, f.end) for f in strong_frames]):
                    continue
                if any(frame.end <= span[0] <= frame.end + 35 for frame in strong_frames):
                    continue
                value = _classify_size(match.group("size"), lang)
                if value:
                    values.add(value)
        return values
    for rx in _ZH_EXPLICIT_SIZE_RES:
        for match in rx.finditer(text):
            value = _classify_size(match.group("size"), lang)
            if value:
                values.add(value)
    return values


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

_EN_POSITION_RULES = (
    ("lower left", r"(?:lower|bottom)\s+left|left\s+bottom"),
    (
        "bottom center",
        r"(?:bottom|lower)\s+(?:center|centre|middle)|(?:center|centre)\s+(?:bottom|lower)",
    ),
    ("lower right", r"(?:lower|bottom)\s+right|right\s+bottom"),
    (
        "middle left",
        r"(?:middle|mid|center|centre)\s+left|left\s+(?:middle|center|centre)",
    ),
    ("center", r"center|centre|middle|centered|centred"),
    (
        "middle right",
        r"(?:middle|mid|center|centre)\s+right|right\s+(?:middle|center|centre)",
    ),
    ("upper left", r"(?:upper|top)\s+left|left\s+(?:upper|top)"),
    (
        "top center",
        r"(?:top|upper)\s+(?:center|centre|middle)|(?:center|centre)\s+(?:top|upper)|top\s+middle",
    ),
    ("upper right", r"(?:upper|top)\s+right|right\s+(?:upper|top)"),
)
_EN_POSITION_RES = [
    (value, re.compile(r"\b(?:" + pattern + r")\b"))
    for value, pattern in _EN_POSITION_RULES
]

_ZH_POSITION_RULES = {
    "lower left": (
        "左下角",
        "左下方",
        "左下侧",
        "左下端",
        "左下",
        "底部左侧",
        "底部左边",
        "下边左侧",
        "左边靠下",
    ),
    "bottom center": (
        "底部正中央",
        "底部中央",
        "底部正中",
        "底部中心",
        "底部中间",
        "下方正中央",
        "下方中央",
        "下方正中",
        "下方中心",
        "下方中间",
        "正下方",
        "中下方",
        "底部居中",
        "下方居中",
        "下边中央",
        "下边中间",
    ),
    "lower right": (
        "右下角",
        "右下方",
        "右下侧",
        "右下端",
        "右下",
        "底部右侧",
        "底部右边",
        "下边右侧",
    ),
    "middle left": (
        "左侧中部",
        "左侧中间",
        "左侧正中",
        "左侧中段",
        "左边中部",
        "左边中间",
        "左边正中",
        "左边中段",
        "左侧",
        "左边",
        "左部",
    ),
    "center": (
        "正中央",
        "正中",
        "正中间",
        "正中心",
        "中央位置",
        "中心位置",
        "中间位置",
        "正中央位置",
        "中央",
        "中心",
        "中间",
        "居中",
        "中央处",
        "中心处",
    ),
    "middle right": (
        "右侧中部",
        "右侧中间",
        "右侧正中",
        "右侧中段",
        "右边中部",
        "右边中间",
        "右边正中",
        "右边中段",
        "右侧",
        "右边",
        "右部",
    ),
    "upper left": (
        "左上角",
        "左上方",
        "左上侧",
        "左上端",
        "左上",
        "顶部左侧",
        "顶部左边",
        "上边左侧",
        "上部左侧",
    ),
    "top center": (
        "顶部正中央",
        "顶部中央",
        "顶部正中",
        "顶部中心",
        "顶部中间",
        "上方正中央",
        "上方中央",
        "上方正中",
        "上方中心",
        "上方中间",
        "正上方",
        "中上方",
        "顶部居中",
        "上方居中",
        "上边中央",
        "上边中间",
    ),
    "upper right": (
        "右上角",
        "右上方",
        "右上侧",
        "右上端",
        "右上",
        "顶部右侧",
        "顶部右边",
        "上边右侧",
        "上部右侧",
    ),
}


def _find_positions(text: str, lang: str) -> list[tuple[int, int, str]]:
    candidates: list[tuple[int, int, str]] = []
    if lang == "en":
        for value, rx in _EN_POSITION_RES:
            for match in rx.finditer(text):
                candidates.append((match.start(), match.end(), value))
    else:
        for value, terms in _ZH_POSITION_RULES.items():
            for term in terms:
                start = text.find(term)
                while start != -1:
                    candidates.append((start, start + len(term), value))
                    start = text.find(term, start + 1)
    candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0], item[2]))
    chosen: list[tuple[int, int, str]] = []
    for candidate in candidates:
        if any(_overlap(candidate[:2], other[:2]) for other in chosen):
            continue
        chosen.append(candidate)
    chosen.sort(key=lambda item: item[0])
    return chosen


# ---------------------------------------------------------------------------
# Extra constraint detectors (run on a span-masked text)
# ---------------------------------------------------------------------------

_EN_COLOR_RE = re.compile(
    r"(?<![a-z0-9])(?:red|blue|green|yellow|orange|purple|pink|black|white|gray|grey|"
    r"brown|gold|golden|silver|violet|beige|navy|turquoise|maroon|cyan|magenta|"
    r"colorful|colourful|multicolou?red|multicolored|rainbow)\b"
)
_ZH_COLOR_RE = re.compile(
    r"(?:红色?|蓝色?|绿色?|黄色?|橙色?|紫色?|粉色?|黑色?|白色?|灰色?|棕色?|金色?|银色?|"
    r"彩色|五彩|七彩|五颜六色|五光十色|颜色|色彩)"
)

_EN_TOOL_RE = re.compile(
    r"(?<![a-z0-9])(?:pen|pens|pencil|pencils|marker|markers|crayon|crayons|brush|brushes|"
    r"paintbrush|paintbrushes|paint\s+brush|paint\s+brushes|ink|inks|charcoal|chalk|pastel|pastels|"
    r"palette|palettes|ruler|rulers|compass|stencils|stencil|eraser|erasers|stylus|styluses|"
    r"highlighter|highlighters|ballpoint|ballpoints)\b"
)
_EN_MATERIAL_RE = re.compile(
    r"(?<![a-z0-9])(?:wood|wooden|metal|metallic|glass|plastic|paper|cardboard|fabric|cloth|"
    r"rubber|leather|ceramic|porcelain|stone|concrete|foil|cotton|wool|silk|canvas|linen|brass|"
    r"copper|steel|iron)\b"
    r"|\b(?:with|using|in|made\s+of)\s+(?:some\s+|the\s+|a\s+)?"
    r"(?:(?:red|blue|green|yellow|orange|purple|pink|black|white|gray|grey|brown|golden|silver)\s+)?"
    r"paint\b"
)
_ZH_TOOL_RE = re.compile(
    r"铅笔|钢笔|圆珠笔|记号笔|马克笔|毛笔|蜡笔|彩笔|签字笔|画笔|粉笔|炭笔|笔|橡皮|尺子|直尺|"
    r"三角尺|圆规|墨水|颜料|水彩|油画棒|画架|调色板|荧光笔|触控笔|手写笔|电子笔"
)
_ZH_MATERIAL_RE = re.compile(
    r"木头|木质|木制|实木|金属|铁制|钢制|铝制|塑料|玻璃|陶瓷|瓷器|纸质|纸制|纸张|卡纸|宣纸|"
    r"布料|布制|帆布|皮革|橡胶|羊毛|丝绸|棉布|石头|石制|混凝土|铜制|不锈钢"
)

_EN_STYLE_RE = re.compile(
    r"(?<![a-z0-9])(?:beautiful(?:ly)?|pretty|cute|adorable|realistic(?:ally)?|cartoon(?:ish|y)?|"
    r"simple|fancy|artistic(?:ally)?|stylish|detailed|minimalist|elegant(?:ly)?|graceful(?:ly)?|"
    r"carefully|cleanly|neat(?:ly)?|hand\s+drawn|freehand|abstract|childlike|professional(?:ly)?|"
    r"rough|smooth(?:ly)?|bold|thick|thin|colorful|colourful|decorative|elaborate|ornate|"
    r"polished|high\s+quality|well\s+drawn)\b"
    r"|\bpaint(?:ed|ing)?\s+(?:style|texture)\b"
)
_ZH_STYLE_RE = re.compile(
    r"漂亮|好看|美丽|美观|精美|精致|可爱|卡通|写实|逼真|简洁|复杂|华丽|整齐|工整|认真|仔细|"
    r"小心|细致|细腻|生动|流畅|干净|鲜艳|圆润|优雅|大方|朴素|优美|帅气|酷炫|专业|抽象|"
    r"清楚|清晰|简洁|装饰性|精美绝伦|手绘风格|卡通风格"
)

_EN_COUNT_RE = re.compile(
    r"(?<![a-z0-9])(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|hundred|dozen|several|multiple|"
    r"many|few|couple|pair|single|double|triple|both|twice|thrice)\b|\b\d+\b"
)
_ZH_COUNT_RE = re.compile(
    r"(?:[二两三四五六七八九十百千万亿0-9]+|[几多数]+)\s*(?:"
    + _ZH_CLASSIFIERS
    + r")"
)

_EN_ROTATION_RE = re.compile(
    r"(?<![a-z0-9])(?:rotat(?:e|ed|es|ing|ion)|tilt(?:ed|ing)?|upside\s+down|sideways|"
    r"clockwise|counterclockwise|counter\s+clockwise|flip(?:ped|ping)?|mirror(?:ed|ing)?|"
    r"reflect(?:ed|ing)?|angled?|diagonal(?:ly)?|slanted|skewed|inverted|vertical(?:ly)?|"
    r"horizontal(?:ly)?|upright(?:ly)?|up\s+straight|straight\s+up|flat)\b"
)
_ZH_ROTATION_RE = re.compile(
    r"旋转|倾斜|歪斜|倒置|倒过来|顺时针|逆时针|镜像|翻转|翻过来|斜着|斜向|斜放|竖直|垂直|"
    r"水平|对角线|横着|竖着|颠倒|歪着|直立|立直|正放|摆正|放正|平放|端正|不歪"
)

_EN_META_RE = re.compile(
    r"(?<![a-z0-9])(?:upright_patch_v1|patch\s*id|asset\s+id|category\s+id|metadata|"
    r"system\s+prompt|controller|trajectory|schema|json|metadata|score|ground\s+truth)\b"
)
_ZH_META_RE = re.compile(
    r"upright_patch_v1|patch_v1|元数据|系统提示|提示词|控制器|轨迹|协议|数据格式|编号|模式|json"
)

_EN_VAGUE_SIZE_RE = re.compile(
    r"(?<![a-z0-9])(?:smallish|biggish|largish|mediumish|middling|tinyish|"
    r"smaller|bigger|larger|smallest|biggest|largest)\b"
    r"|\b(?:a\s+bit|a\s+little|a\s+lot|slightly|somewhat|rather|quite|too|very|really|fairly|"
    r"kind\s+of|sort\s+of|more\s+or\s+less|roughly|about|around|approximately)\s+"
    r"(?:small|big|large|medium|tiny|huge)\b"
)
_ZH_VAGUE_SIZE_RE = re.compile(
    r"偏小|偏大|偏中|略小|略大|稍小|稍大|较大|较小|更大|更小|最大|最小|太大|太小|"
    r"小一点|大一点|小一些|大一些|差不多|适中|中偏大|中偏小"
)


def _extra_constraint_errors(masked: str, lang: str, full_text: str) -> list[str]:
    errors: list[str] = []
    if lang == "en":
        if _EN_COLOR_RE.search(masked):
            _add(errors, ERR_COLOR)
        if _EN_TOOL_RE.search(masked) or _EN_MATERIAL_RE.search(masked):
            if _EN_TOOL_RE.search(masked):
                _add(errors, ERR_TOOL)
            if _EN_MATERIAL_RE.search(masked):
                _add(errors, ERR_MATERIAL)
        if _EN_STYLE_RE.search(masked):
            _add(errors, ERR_STYLE)
        if _EN_COUNT_RE.search(masked):
            _add(errors, ERR_COUNT)
        if _EN_ROTATION_RE.search(masked):
            _add(errors, ERR_ROTATION)
        if _EN_META_RE.search(masked):
            _add(errors, ERR_META)
        if _EN_VAGUE_SIZE_RE.search(masked):
            _add(errors, ERR_SIZE_AMBIGUOUS)
        return errors
    # 明白 is a common politeness/meta word, not the colour white.
    clean = masked.replace("明白", "\ue000\ue000")
    if _ZH_COLOR_RE.search(clean):
        _add(errors, ERR_COLOR)
    if _ZH_TOOL_RE.search(clean):
        _add(errors, ERR_TOOL)
    if _ZH_MATERIAL_RE.search(clean):
        _add(errors, ERR_MATERIAL)
    if _ZH_STYLE_RE.search(clean):
        _add(errors, ERR_STYLE)
    if _ZH_COUNT_RE.search(clean):
        _add(errors, ERR_COUNT)
    if _ZH_ROTATION_RE.search(clean):
        _add(errors, ERR_ROTATION)
    if _ZH_META_RE.search(clean):
        _add(errors, ERR_META)
    if _ZH_VAGUE_SIZE_RE.search(clean):
        _add(errors, ERR_SIZE_AMBIGUOUS)
    return errors


# ---------------------------------------------------------------------------
# A compact fallback when the optional offline guard cannot be imported.
# ---------------------------------------------------------------------------


def _fallback_intent_errors(text: str, lang: str) -> list[str]:
    reasons: list[str] = []
    lowered = text.casefold()
    if lang == "en":
        if not re.search(r"\b(?:draw|sketch|doodle|illustrate|paint)", lowered):
            _add(reasons, "intent:missing_drawing_request")
        if re.search(r"\b(?:not|never|don't|doesn't|isn't|won't|can't|avoid|without)\b", lowered):
            _add(reasons, "intent:negated_or_prohibited")
        if re.search(r"\b(?:if\s+you\s+(?:draw|sketch|doodle|illustrate|paint)|suppose|assuming|imagine|what\s+if)\b", lowered):
            _add(reasons, "intent:hypothetical_or_conditional")
        if re.search(r"\bor\b", lowered):
            _add(reasons, "intent:alternative_task")
    else:
        if not re.search(_ZH_DRAW_VERBS, lowered):
            _add(reasons, "intent:missing_drawing_request")
        if re.search(r"不要|不得|不能|别|禁止|避免|不想|切勿|勿|没画|不画|别画", lowered):
            _add(reasons, "intent:negated_or_prohibited")
        if re.search(r"如果|假如|假设|要是|若.{0,4}画|设想|想象", lowered):
            _add(reasons, "intent:hypothetical_or_conditional")
        if re.search(r"或者|或是|还是|要么|二选一|任选", lowered):
            _add(reasons, "intent:alternative_task")
    return reasons


def _intent_errors(masked: str, lang: str) -> list[str]:
    if _offline_check_intent is not None:
        try:
            return list(_offline_check_intent(masked, lang))
        except Exception:  # pragma: no cover - defensive fallback
            pass
    return _fallback_intent_errors(masked, lang)


# ---------------------------------------------------------------------------
# Target validation and public API
# ---------------------------------------------------------------------------


def _target_errors(target: object) -> list[str]:
    if not isinstance(target, Mapping):
        return [ERR_TARGET_MAPPING]
    errors: list[str] = []
    if target.get("asset") not in ASSETS:
        errors.append(ERR_UNKNOWN_ASSET)
    if target.get("category") not in CATEGORIES:
        errors.append(ERR_UNKNOWN_CATEGORY)
    if target.get("size") not in SIZES:
        errors.append(ERR_INVALID_SIZE)
    if target.get("position") not in POSITIONS:
        errors.append(ERR_INVALID_POSITION)
    return errors


def validate(text: str, lang: str, target: Mapping) -> list[str]:
    """Return an empty list only for a role-correct, explicit draw request."""
    if lang not in _SUPPORTED_LANGS:
        return [ERR_LANG]
    if not isinstance(text, str) or not text.strip():
        return [ERR_TEXT]
    target_errors = _target_errors(target)
    if target_errors:
        return target_errors

    target_asset = target["asset"]
    target_category = target["category"]
    target_size = target["size"]
    target_position = target["position"]
    errors: list[str] = []
    norm = normalize_text(text)
    if not norm:
        return [ERR_TEXT]

    strong_frames = _find_strong_frames(norm, lang)
    draws = _find_drawn_hits(norm, lang, strong_frames)
    target_hits = [hit for hit in draws if target_category in hit.keys]
    if not target_hits:
        _add(errors, ERR_CATEGORY_ROLE)

    asset_mentions = _find_asset_mentions(norm, lang)
    object_asset_spans = _asset_object_spans(norm, lang)
    excluded_asset_spans = (
        [(hit.start, hit.end) for hit in draws]
        + object_asset_spans
    )
    usable_assets = [
        asset
        for asset in asset_mentions
        if not _overlap_any((asset.start, asset.end), excluded_asset_spans)
    ]
    weak_frames = _find_weak_frames(norm, lang, strong_frames, draws)
    candidates = _unique_frames(list(strong_frames) + list(weak_frames))
    first_draw_start = min((hit.verb_start for hit in draws), default=None)
    target_frames, wrong_owner, linked_owner_spans = _associate_frames(
        norm,
        lang,
        candidates,
        usable_assets,
        target_asset,
        first_draw_start=first_draw_start,
    )
    if not candidates:
        _add(errors, ERR_FRAME)
    if not target_frames:
        _add(errors, ERR_ASSET_ROLE)
    elif wrong_owner:
        _add(errors, ERR_ASSET_ROLE)
    target_frame_keys = {(frame.start, frame.end) for frame in target_frames}
    if any((frame.start, frame.end) not in target_frame_keys for frame in weak_frames):
        # A leftover bare "square"/"box" is another drawn shape or a second
        # frame request, not a harmless mention.
        _add(errors, ERR_EXTRA_FRAME)
    if len(_frame_clusters(strong_frames)) > 1 or len(_frame_clusters(target_frames)) > 1:
        # Two disjoint frame phrases ask for two frames, even if a locative
        # mention of the target asset happens to occur nearby.
        _add(errors, ERR_EXTRA_FRAME)

    size_values = _size_values(norm, lang, target_hits, strong_frames)
    if not size_values:
        _add(errors, ERR_SIZE_MISSING)
    else:
        if len(size_values) > 1:
            _add(errors, ERR_SIZE_AMBIGUOUS)
        if size_values != {target_size}:
            _add(errors, ERR_SIZE_MISMATCH)

    allowed_spans: list[tuple[int, int]] = []
    allowed_spans.extend((hit.start, hit.end) for hit in draws)
    allowed_spans.extend((asset.start, asset.end) for asset in asset_mentions)
    allowed_spans.extend((frame.start, frame.end) for frame in strong_frames)
    allowed_spans.extend((frame.start, frame.end) for frame in target_frames)
    masked = _mask_spans(norm, allowed_spans)

    positions = _find_positions(masked, lang)
    position_values = {value for _start, _end, value in positions}
    if not position_values:
        _add(errors, ERR_POSITION_MISSING)
    else:
        if len(position_values) > 1:
            _add(errors, ERR_POSITION_AMBIGUOUS)
        if position_values != {target_position}:
            _add(errors, ERR_POSITION_MISMATCH)

    for reason in _intent_errors(masked, lang):
        _add(errors, reason)
    for reason in _extra_constraint_errors(masked, lang, norm):
        _add(errors, reason)

    # Any category mention remaining after masking the drawn-object slot and
    # the reference-frame slot is an extra motif.  We deliberately do not
    # mask all occurrences of the target category: a second occurrence of
    # the same class is also an extra motif.  A category word that is merely
    # the asset name (e.g. asset apple vs category apple) is allowed only
    # when the whole match lies in the asset mention that owns the frame.
    extra_mask_spans = [(hit.start, hit.end) for hit in draws] + [
        (frame.start, frame.end) for frame in strong_frames
    ] + [(frame.start, frame.end) for frame in target_frames]
    masked_extra = _mask_spans(norm, extra_mask_spans)
    extra_categories: list[str] = []
    for match in _all_category_matches(masked_extra, lang):
        span = match.span("category")
        if any(start <= span[0] and span[1] <= end for start, end in linked_owner_spans):
            continue
        surface = match.group("category").casefold()
        extra_categories.append(surface)
    if extra_categories:
        _add(errors, ERR_EXTRA_CATEGORY)

    return errors


def _all_category_matches(text: str, lang: str):
    return CATEGORY_ALL_RE[lang].finditer(text)


def canonical(lang: str, target: Mapping) -> str:
    """Return a conservative, role-explicit fallback instruction."""
    if lang not in _SUPPORTED_LANGS:
        raise ValueError(f"unsupported language: {lang!r}")
    target_errors = _target_errors(target)
    if target_errors:
        raise ValueError("invalid target: " + ", ".join(target_errors))
    asset = ASSETS[target["asset"]]
    category = CATEGORIES[target["category"]]
    size = target["size"]
    position = target["position"]
    if lang == "en":
        return (
            f"Draw a {size} {category['en']} in the {position} of the marked square "
            f"on the {asset['en']}."
        )
    return (
        f"请在{asset['zh']}上标出的正方形{_ZH_POSITION_WORDS[position]}"
        f"画一{category['zh_classifier']}{_ZH_SIZE_WORDS[size]}的{category['zh']}。"
    )
