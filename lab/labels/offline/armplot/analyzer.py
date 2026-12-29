"""Independent, rule-based semantic analyzer for bilingual drawing requests.

This module is intentionally separate from the realizers in ``styles.py``.  It
does not generate text; it reads a candidate instruction, extracts explicit
size / position / category / asset mentions with evidence spans, checks local
orientation-reference anchoring, and reports forbidden or ambiguous wording.

It is a transparent finite-scope checker, not a general natural-language
understanding model and not a claim of human validation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import vocab
from .lexicon import CategoryEntry, CategoryLexicon


@dataclass(frozen=True)
class Evidence:
    value: str
    surface: str
    start: int
    end: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "value": self.value,
            "surface": self.surface,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class Issue:
    code: str
    surface: str
    start: int
    end: int
    detail: str = ""

    def to_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "code": self.code,
            "surface": self.surface,
            "start": self.start,
            "end": self.end,
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


def _unique(values: Iterable[str]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(values))


@dataclass
class Analysis:
    text: str
    lang: str
    sizes: List[Evidence]
    positions: List[Evidence]
    unanchored_positions: List[Evidence]
    categories: List[Evidence]
    assets: List[Evidence]
    issues: List[Issue]

    @property
    def size_values(self) -> Tuple[str, ...]:
        return _unique(item.value for item in self.sizes)

    @property
    def position_values(self) -> Tuple[str, ...]:
        return _unique(item.value for item in self.positions)

    @property
    def category_values(self) -> Tuple[str, ...]:
        return _unique(item.value for item in self.categories)

    @property
    def asset_values(self) -> Tuple[str, ...]:
        return _unique(item.value for item in self.assets)

    @property
    def issue_codes(self) -> Tuple[str, ...]:
        return tuple(sorted({issue.code for issue in self.issues}))

    def summary(self) -> Dict[str, object]:
        """JSON-serializable semantic summary used in rewrite audits."""
        return {
            "size": list(self.size_values),
            "position": list(self.position_values),
            "category": list(self.category_values),
            "asset": list(self.asset_values),
            "unanchored_positions": [item.to_dict() for item in self.unanchored_positions],
            "issues": [issue.to_dict() for issue in self.issues],
        }


# ---------------------------------------------------------------------------
# Text normalization and generic matching helpers
# ---------------------------------------------------------------------------


_PUNCT_TRANSLATION = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "–": "-",
        "—": "-",
        "−": "-",
        "‐": "-",
        "‑": "-",
    }
)


def normalize_text(text: str, lang: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).translate(_PUNCT_TRANSLATION)
    if lang == "en":
        normalized = normalized.lower()
    return normalized


def _select_non_overlapping(candidates: Sequence[Evidence]) -> List[Evidence]:
    """Prefer the longest match at overlaps, then return in text order."""
    ordered = sorted(
        candidates,
        key=lambda item: (-(item.end - item.start), item.start, item.value, item.surface),
    )
    chosen: List[Evidence] = []
    for candidate in ordered:
        if all(
            candidate.end <= existing.start or candidate.start >= existing.end
            for existing in chosen
        ):
            chosen.append(candidate)
    chosen.sort(key=lambda item: (item.start, item.end, item.value))
    return chosen


def _sentence_segment(text: str, start: int, end: int, boundaries: str) -> str:
    left = 0
    for index in range(start - 1, -1, -1):
        if text[index] in boundaries:
            left = index + 1
            break
    right = len(text)
    for index in range(end, len(text)):
        if text[index] in boundaries:
            right = index + 1
            break
    return text[left:right]


def _alias_fragment(alias: str, lang: str) -> str:
    normalized = unicodedata.normalize("NFKC", alias).strip()
    if lang == "en":
        normalized = normalized.lower()
    parts = normalized.split()
    if not parts:
        return ""
    escaped = [re.escape(part) for part in parts]
    separator = r"[\s-]+" if lang == "en" else r"\s+"
    body = separator.join(escaped)
    if lang == "en":
        if normalized[0].isalnum() or normalized[0] == "_":
            body = r"(?<![A-Za-z0-9])" + body
        if normalized[-1].isalnum() or normalized[-1] == "_":
            body = body + r"(?![A-Za-z0-9])"
    return body


def _find_categories(text: str, lang: str, lexicon: CategoryLexicon) -> List[Evidence]:
    candidates: List[Evidence] = []
    for entry in lexicon.entries():
        if lang == "en":
            aliases = set(entry.en_aliases)
            aliases.add(entry.en_noun)
            aliases.add(entry.canonical)
        else:
            aliases = set(entry.zh_aliases)
            aliases.add(entry.zh_noun)
            if entry.source in ("custom", "fallback"):
                aliases.add(entry.canonical)
        for alias in aliases:
            fragment = _alias_fragment(alias, lang)
            if not fragment:
                continue
            pattern = re.compile(fragment, re.IGNORECASE)
            for match in pattern.finditer(text):
                candidates.append(
                    Evidence(entry.canonical, match.group(0), match.start(), match.end())
                )
    return _select_non_overlapping(candidates)


def _find_assets(text: str, lang: str) -> List[Evidence]:
    candidates: List[Evidence] = []
    for asset, surfaces in vocab.ASSET_SURFACES.items():
        for alias in surfaces[lang]:
            fragment = _alias_fragment(alias, lang)
            pattern = re.compile(fragment, re.IGNORECASE)
            for match in pattern.finditer(text):
                candidates.append(Evidence(asset, match.group(0), match.start(), match.end()))
    return _select_non_overlapping(candidates)


# ---------------------------------------------------------------------------
# Size extraction
# ---------------------------------------------------------------------------

_EN_SIZE_TOKEN = (
    r"(?:small(?:[\s-]+sized)?|little|tiny|mini(?:ature)?|compact|petite|"
    r"medium(?:[\s-]+sized)?|moderate|middle[\s-]+sized|mid[\s-]+sized|"
    r"large(?:[\s-]+sized)?|big|huge|giant|jumbo|oversized)"
)

_EN_SIZE_DIRECT_RE = re.compile(
    r"(?<![a-z])(?:(?:a|an|the)\s+)?(?P<size>"
    + _EN_SIZE_TOKEN
    + r")\s+[\"“'‘]?$"
)

_EN_POST_SIZE_RE = re.compile(r"^\s+(?P<size>" + _EN_SIZE_TOKEN + r")(?![a-z])")

_EN_PRED_VERB_BEFORE_RE = re.compile(
    r"(?<![a-z])(?:make|keep|leave|draw|render|sketch|create)\s+"
    r"(?:(?:the|this|that|your|a|an)\s+)?[\"“'‘]?$"
)

_EN_PRED_AFTER_RE = re.compile(
    r"^[^.!?;]{0,70}?(?:should|must|needs?\s+to|has\s+to|is\s+to)\s+"
    r"(?:be\s+(?:drawn\s+|rendered\s+)?|come\s+out\s+)(?P<size>"
    + _EN_SIZE_TOKEN
    + r")(?![a-z])"
)

_EN_PRED_IS_RE = re.compile(
    r"^[^.!?;]{0,45}?\bis\s+(?P<size>" + _EN_SIZE_TOKEN + r")(?![a-z])"
)

_EN_SIZE_GLOBAL_RES = (
    re.compile(
        r"(?<![a-z])(?:at|in|of|with|using)\s+(?:a\s+|an\s+|the\s+)?(?P<size>"
        + _EN_SIZE_TOKEN
        + r")\s+(?:size|scale)(?![a-z])"
    ),
    re.compile(
        r"(?<![a-z])(?:use|choose|pick|select|target)\s+(?:a\s+|an\s+|the\s+)?(?P<size>"
        + _EN_SIZE_TOKEN
        + r")\s+(?:size|scale)(?![a-z])"
    ),
    re.compile(r"(?<![a-z])(?P<size>" + _EN_SIZE_TOKEN + r")\s+(?:in|of)\s+size(?![a-z])"),
    re.compile(
        r"(?<![a-z])(?:size|scale)\s*(?::|=|is|should\s+be|must\s+be)?\s*(?:a\s+|an\s+)?(?P<size>"
        + _EN_SIZE_TOKEN
        + r")(?![a-z])"
    ),
    re.compile(
        r"(?<![a-z])(?:drawn|rendered|made|sized|kept)\s+(?:as\s+)?(?P<size>"
        + _EN_SIZE_TOKEN
        + r")(?![a-z])"
    ),
)

_ZH_SIZE_TOKEN = (
    r"(?:小号|小型|小尺寸|小小的|小小|迷你(?:的)?|小巧(?:的)?|"
    r"中号|中型|中尺寸|中等(?:大小|尺寸)?|大号|大型|大尺寸|大大的|大大|"
    r"超大(?:的)?|巨型(?:的)?)"
)

_ZH_SIZE_DIRECT_RE = re.compile(
    r"(?P<size>" + _ZH_SIZE_TOKEN + r")(?:的)?[“\"'「『]?$"
)

_ZH_SIZE_GLOBAL_RES = (
    re.compile(
        r"(?:大小|尺寸|规格)\s*(?:定|设|选|取|改|用|是|为|成|[:：])?\s*(?:为|成)?\s*(?P<size>"
        + _ZH_SIZE_TOKEN
        + r")"
    ),
    re.compile(
        r"(?:画成|定为|设为|选为|取为|改为|保持为?|做成|改为|采用|选用|使用|选择|选取|画得|用)\s*(?P<size>"
        + _ZH_SIZE_TOKEN
        + r")"
    ),
    re.compile(
        r"(?:以|按)\s*(?P<size>"
        + _ZH_SIZE_TOKEN
        + r")(?:的)?(?:大小|尺寸|规格)?\s*(?:来)?(?:画|绘制)"
    ),
)

_ZH_REFERENCE_AFTER_SIZE_RE = re.compile(
    r"^的?(?:正方形|方格|方框|参考图|参考正方形|标记区|标记区域|标记框|贴片|区域)"
)


def _en_size_value(surface: str) -> Optional[str]:
    value = surface.strip().lower()
    if value.endswith("-sized"):
        value = value[:-6]
    elif value.endswith(" sized"):
        value = value[:-6]
    mapping = {
        "small": "small",
        "little": "small",
        "tiny": "small",
        "mini": "small",
        "miniature": "small",
        "compact": "small",
        "petite": "small",
        "medium": "medium",
        "moderate": "medium",
        "middle": "medium",
        "mid": "medium",
        "large": "large",
        "big": "large",
        "huge": "large",
        "giant": "large",
        "jumbo": "large",
        "oversized": "large",
    }
    return mapping.get(value)


def _zh_size_value(surface: str) -> Optional[str]:
    if surface.startswith("小") or surface.startswith("迷你") or surface.startswith("小巧"):
        return "small"
    if surface.startswith("中"):
        return "medium"
    if surface.startswith("大") or surface.startswith("超大") or surface.startswith("巨型"):
        return "large"
    return None


def _append_evidence(
    store: List[Evidence],
    seen: Set[Tuple[str, int, int]],
    value: Optional[str],
    surface: str,
    start: int,
    end: int,
) -> None:
    if value is None:
        return
    key = (value, start, end)
    if key in seen:
        return
    seen.add(key)
    store.append(Evidence(value=value, surface=surface, start=start, end=end))


def _english_sizes(text: str, categories: Sequence[Evidence]) -> List[Evidence]:
    evidence: List[Evidence] = []
    seen: Set[Tuple[str, int, int]] = set()

    for category in categories:
        prefix_start = max(0, category.start - 70)
        prefix = text[prefix_start:category.start]
        direct = _EN_SIZE_DIRECT_RE.search(prefix)
        if direct is not None:
            surface = direct.group("size")
            _append_evidence(
                evidence,
                seen,
                _en_size_value(surface),
                surface,
                prefix_start + direct.start("size"),
                prefix_start + direct.end("size"),
            )

        before = _EN_PRED_VERB_BEFORE_RE.search(prefix)
        if before is not None:
            tail = text[category.end:]
            post = _EN_POST_SIZE_RE.match(tail)
            if post is not None:
                surface = post.group("size")
                _append_evidence(
                    evidence,
                    seen,
                    _en_size_value(surface),
                    surface,
                    category.end + post.start("size"),
                    category.end + post.end("size"),
                )

        tail = text[category.end:]
        for pattern in (_EN_PRED_AFTER_RE, _EN_PRED_IS_RE):
            match = pattern.match(tail)
            if match is not None:
                surface = match.group("size")
                _append_evidence(
                    evidence,
                    seen,
                    _en_size_value(surface),
                    surface,
                    category.end + match.start("size"),
                    category.end + match.end("size"),
                )

    for pattern in _EN_SIZE_GLOBAL_RES:
        for match in pattern.finditer(text):
            surface = match.group("size")
            _append_evidence(
                evidence,
                seen,
                _en_size_value(surface),
                surface,
                match.start("size"),
                match.end("size"),
            )
    evidence.sort(key=lambda item: (item.start, item.end, item.value))
    return evidence


def _chinese_sizes(text: str, categories: Sequence[Evidence]) -> List[Evidence]:
    evidence: List[Evidence] = []
    seen: Set[Tuple[str, int, int]] = set()

    for category in categories:
        prefix_start = max(0, category.start - 28)
        prefix = text[prefix_start:category.start]
        direct = _ZH_SIZE_DIRECT_RE.search(prefix)
        if direct is not None:
            surface = direct.group("size")
            _append_evidence(
                evidence,
                seen,
                _zh_size_value(surface),
                surface,
                prefix_start + direct.start("size"),
                prefix_start + direct.end("size"),
            )

    for pattern in _ZH_SIZE_GLOBAL_RES:
        for match in pattern.finditer(text):
            surface = match.group("size")
            if _ZH_REFERENCE_AFTER_SIZE_RE.match(text[match.end("size") : match.end("size") + 12]):
                # e.g. "用小号的正方形": the size modifies the reference, not the motif.
                continue
            _append_evidence(
                evidence,
                seen,
                _zh_size_value(surface),
                surface,
                match.start("size"),
                match.end("size"),
            )
    evidence.sort(key=lambda item: (item.start, item.end, item.value))
    return evidence


# ---------------------------------------------------------------------------
# Position extraction and reference anchoring
# ---------------------------------------------------------------------------

_EN_BOUNDARIES = ".?!;\n"
_ZH_BOUNDARIES = "。！？；.!?;\n"

_EN_ANCHOR_RE = re.compile(
    r"(?<![a-z])(?:marked(?:\s+out)?\s+square|marked\s+(?:patch|area|region|box|grid)|"
    r"indicated\s+square|designated\s+square|reference\s+(?:square|patch|map|image|diagram)|"
    r"(?:that|this|the)\s+square|square|patch)(?![a-z])"
)

_EN_POSITION_SPECS: Tuple[Tuple[str, str], ...] = (
    ("lower left", r"(?:lower|bottom)[\s-]+left"),
    ("bottom center", r"(?:bottom|lower)[\s-]+(?:center|centre|middle)"),
    ("lower right", r"(?:lower|bottom)[\s-]+right"),
    ("middle left", r"(?:middle|mid)[\s-]+left"),
    ("middle right", r"(?:middle|mid)[\s-]+right"),
    ("upper left", r"(?:upper|top)[\s-]+left"),
    ("top center", r"(?:top|upper)[\s-]+(?:center|centre|middle)"),
    ("upper right", r"(?:upper|top)[\s-]+right"),
    (
        "center",
        r"(?:dead|exact|very)[\s-]+(?:center|centre)|"
        r"(?:center|centre)(?![\s-]*(?:left|right|top|bottom|upper|lower|middle))"
        r"(?![a-z])(?!\s+(?:a|an|the|it|them|these|those|your|its)\b)|"
        r"middle(?![a-z-])",
    ),
)

_EN_POSITION_RES: Tuple[Tuple[str, re.Pattern], ...] = tuple(
    (canonical, re.compile(r"(?<![a-z])(?:" + pattern + r")(?![a-z])"))
    for canonical, pattern in _EN_POSITION_SPECS
)

_ZH_ANCHOR_RE = re.compile(r"正方形|方格|方框|参考图|标记区|标记区域|标示区|标记框")

_ZH_POSITION_TERMS: Tuple[Tuple[str, str], ...] = (
    ("bottom center", "底部正中央"),
    ("bottom center", "底部中央"),
    ("bottom center", "底部正中"),
    ("bottom center", "底部居中"),
    ("bottom center", "下方正中央"),
    ("bottom center", "下方中央"),
    ("bottom center", "下方正中"),
    ("bottom center", "下方居中"),
    ("bottom center", "正下方"),
    ("center", "正中央"),
    ("center", "正中间"),
    ("center", "正中心"),
    ("center", "中心位置"),
    ("center", "中心"),
    ("center", "中央位置"),
    ("center", "中央"),
    ("center", "中间位置"),
    ("center", "中间"),
    ("center", "居中"),
    ("lower left", "左下角"),
    ("lower left", "左下方"),
    ("lower left", "左下"),
    ("lower right", "右下角"),
    ("lower right", "右下方"),
    ("lower right", "右下"),
    ("upper left", "左上角"),
    ("upper left", "左上方"),
    ("upper left", "左上"),
    ("upper right", "右上角"),
    ("upper right", "右上方"),
    ("upper right", "右上"),
    ("middle left", "左侧正中"),
    ("middle left", "左侧中部"),
    ("middle left", "左侧中间"),
    ("middle left", "左侧中段"),
    ("middle left", "左边正中"),
    ("middle left", "左边中部"),
    ("middle left", "左边中间"),
    ("middle right", "右侧正中"),
    ("middle right", "右侧中部"),
    ("middle right", "右侧中间"),
    ("middle right", "右侧中段"),
    ("middle right", "右边正中"),
    ("middle right", "右边中部"),
    ("middle right", "右边中间"),
    ("top center", "顶部正中央"),
    ("top center", "顶部中央"),
    ("top center", "顶部正中"),
    ("top center", "顶部居中"),
    ("top center", "上方正中央"),
    ("top center", "上方中央"),
    ("top center", "上方正中"),
    ("top center", "上方居中"),
    ("top center", "正上方"),
)


def _english_positions(text: str) -> Tuple[List[Evidence], List[Evidence], List[Issue]]:
    candidates: List[Evidence] = []
    for canonical, pattern in _EN_POSITION_RES:
        for match in pattern.finditer(text):
            candidates.append(Evidence(canonical, match.group(0), match.start(), match.end()))
    anchored: List[Evidence] = []
    unanchored: List[Evidence] = []
    issues: List[Issue] = []
    for candidate in _select_non_overlapping(candidates):
        segment = _sentence_segment(text, candidate.start, candidate.end, _EN_BOUNDARIES)
        if _EN_ANCHOR_RE.search(segment):
            anchored.append(candidate)
        else:
            unanchored.append(candidate)
            issues.append(
                Issue(
                    "position_unanchored",
                    candidate.surface,
                    candidate.start,
                    candidate.end,
                    "no local square/patch reference anchor in the same sentence",
                )
            )
    return anchored, unanchored, issues


def _chinese_positions(text: str) -> Tuple[List[Evidence], List[Evidence], List[Issue]]:
    candidates: List[Evidence] = []
    for canonical, term in _ZH_POSITION_TERMS:
        pattern = re.compile(re.escape(term))
        for match in pattern.finditer(text):
            candidates.append(Evidence(canonical, match.group(0), match.start(), match.end()))
    anchored: List[Evidence] = []
    unanchored: List[Evidence] = []
    issues: List[Issue] = []
    for candidate in _select_non_overlapping(candidates):
        segment = _sentence_segment(text, candidate.start, candidate.end, _ZH_BOUNDARIES)
        if _ZH_ANCHOR_RE.search(segment):
            anchored.append(candidate)
        else:
            unanchored.append(candidate)
            issues.append(
                Issue(
                    "position_unanchored",
                    candidate.surface,
                    candidate.start,
                    candidate.end,
                    "no local 正方形/参考图 anchor in the same sentence",
                )
            )
    return anchored, unanchored, issues


# ---------------------------------------------------------------------------
# Forbidden / ambiguous wording checks (run on category-masked text)
# ---------------------------------------------------------------------------

_EN_RULES: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "forbidden_color",
        re.compile(
            r"\b(?:red|blue|green|yellow|orange|purple|pink|black|white|gray|grey|brown|"
            r"golden|gold|silver|violet|colorful|colourful|multicolou?red|rainbow|"
            r"colou?r(?:ed|s|ful)?)\b"
        ),
    ),
    (
        "forbidden_style",
        re.compile(
            r"\b(?:neatly|beautiful|beautifully|pretty|cute|adorable|realistic|realistically|"
            r"cartoon|cartoonish|simple|simply|fancy|artistic|stylish|detailed|minimalist|"
            r"bold|thin|thick|elegant|graceful|gracefully|carefully|cleanly|smooth|smoothly|"
            r"sketchy|hand[- ]drawn|freehand|professional|childlike|abstract)\b"
        ),
    ),
    (
        "forbidden_tool_or_material",
        re.compile(
            r"\b(?:pen|pencil|marker|crayon|brush|ink|paint|paints|pastel|pastels|chalk|"
            r"charcoal|ruler|compass|stencil|canvas|paper|cardboard|plastic|wooden|metal|"
            r"glass|fabric|cloth)\b"
        ),
    ),
    (
        "forbidden_count",
        re.compile(
            r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
            r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
            r"forty|fifty|hundred|thousand|several|multiple|many|few|couple|pair|dozen|"
            r"single|double|triple)\b"
        ),
    ),
    (
        "forbidden_rotation_or_mirroring",
        re.compile(
            r"\b(?:rotate|rotated|rotating|rotation|tilt|tilted|tilting|upside[- ]down|"
            r"sideways|clockwise|counter[- ]?clockwise|mirror|mirrored|flip|flipped|flipping)\b"
        ),
    ),
    (
        "negation",
        re.compile(
            r"\b(?:not|never|without|avoid|avoiding|except|instead\s+of|rather\s+than|no|none|"
            r"nothing|neither|nor)\b|n['’]t\b"
        ),
    ),
    (
        "alternatives",
        re.compile(r"\b(?:or|either|alternatively|otherwise)\b"),
    ),
    (
        "uncertainty",
        re.compile(
            r"\b(?:maybe|perhaps|probably|possibly|roughly|approximately|about|around|"
            r"somewhere|somehow|nearly|almost|sort\s+of|kind\s+of|more\s+or\s+less)\b"
        ),
    ),
    (
        "vague_size",
        re.compile(
            r"\b(?:smallish|biggish|largish|medium[- ]?ish|smaller|smallest|bigger|biggest|"
            r"larger|largest|"
            r"(?:a\s+bit|a\s+little|slightly|somewhat|rather|fairly|quite|too)\s+(?:too\s+)?"
            r"(?:small|big|large|tiny|huge|medium)|"
            r"(?:too|not\s+too)\s+(?:small|big|large|tiny|huge|medium)|"
            r"(?:from\s+)?(?:small|medium|large|tiny|big)[- ]to[- ]"
            r"(?:small|medium|large|tiny|big))\b"
        ),
    ),
    (
        "vague_position",
        re.compile(
            r"\b(?:just|slightly|somewhat|a\s+bit|a\s+little)\s+(?:to\s+)?(?:the\s+)?"
            r"(?:left|right|above|below|up|down|north|south|east|west|top|bottom|center|centre|middle)\b|"
            r"\b(?:near|close\s+to|next\s+to|towards?)\s+(?:the\s+)?"
            r"(?:left|right|upper|lower|top|bottom|center|centre|middle)\b|"
            r"\b(?:center|centre)[- ](?:left|right)\b|"
            r"\b(?:left|right)[- ](?:of[- ])?(?:center|centre)\b"
        ),
    ),
)

_EN_META_RE = re.compile(
    r"\b(?:mode|modes|frame|frames|framed|framing|controller|controllers|polic(?:y|ies)|"
    r"track|tracks|tracked|tracking|source_id|accepted|score|scores|score_size|score_position|"
    r"family|json|jsonl|metadata|asset|assets|categor(?:y|ies))\b"
)

_FRAME_LITERAL_RE = re.compile(r"upright[\s_-]*patch[\s_-]*v1", re.IGNORECASE)

_ZH_RULES: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "forbidden_color",
        re.compile(
            r"红色|红|蓝色|蓝|绿色|绿|黄色|黄|橙色|橙|紫色|紫|粉色|粉|黑色|黑|白色|白|"
            r"灰色|灰|棕色|棕|彩色|金色|银色|五颜六色|彩虹色|涂色|上色"
        ),
    ),
    (
        "forbidden_style",
        re.compile(
            r"漂亮|好看|精美|精致|可爱|卡通|写实|逼真|简单|复杂|华丽|整齐|工整|认真|仔细|"
            r"小心|美观|艺术|创意|生动|流畅|干净|鲜艳|涂满|圆润|优雅|大方|朴素|细致|细腻|"
            r"粗犷|抽象|专业|儿童画?"
        ),
    ),
    (
        "forbidden_tool_or_material",
        re.compile(
            r"铅笔|钢笔|圆珠笔|记号笔|马克笔|毛笔|蜡笔|画笔|彩笔|签字笔|粉笔|墨水|颜料|"
            r"水彩|油画|炭笔|尺子|直尺|纸张?|卡纸|木头|木质|塑料|金属|玻璃|布料|帆布|"
            r"画布|笔"
        ),
    ),
    (
        "forbidden_count",
        re.compile(
            r"[二两三四五六七八九十百千万亿零〇0-9]+(?:条|个|颗|朵|只|棵|道|张|组|对|双|套|"
            r"份|幅|枚|件|串|堆|排|列)|"
            r"(?:几|多|数|若干|有些|一些|好多|许多|很多)(?:条|个|颗|朵|只|棵|道|张|组|对|幅|枚)|"
            r"多个|几个|若干|一对|成对|一对儿"
        ),
    ),
    (
        "forbidden_rotation_or_mirroring",
        re.compile(
            r"旋转|倾斜|倒过来|倒着|顺时针|逆时针|翻转|镜像|斜着|歪着|斜放|横着|竖着"
        ),
    ),
    (
        "negation",
        re.compile(
            r"不要|不用|不必|不是|而非|而不是|避免|勿|无需|禁止|没有|不能|不可以|不得|"
            r"不画|不放|不写|别画|别放|别写|别在|别用|别再|别太|别把|无须|莫"
        ),
    ),
    (
        "alternatives",
        re.compile(r"或者|还是|或(?!许)|要么|二选一|任选"),
    ),
    (
        "uncertainty",
        re.compile(
            r"大约|大概|可能|也许|或许|差不多|附近|一带|左右|稍微|略微|约莫|将近|几乎|"
            r"似乎|好像"
        ),
    ),
    (
        "vague_size",
        re.compile(
            r"小一点|小一些|小点儿|大一点|大一些|大点儿|偏小|偏大|稍小|稍大|略小|略大|"
            r"较小|较大|更小|更大|最小|最大|适中|中等偏小|中等偏大|不大不小|太小|太大|"
            r"过于小|过于大|有点儿?小|有点儿?大|比较小|比较大|相当小|相当大|挺小|挺大"
        ),
    ),
    (
        "vague_position",
        re.compile(
            r"靠左|靠右|靠上|靠下|中间偏|偏左|偏右|偏上|偏下|略靠|稍靠|稍微|略微|将近|"
            r"接近|附近|一带|大约|大概|左右|两边|角落附近|差不多|旁边"
        ),
    ),
)

_ZH_META_RE = re.compile(
    r"模式|轨迹|控制器|控制策略|控制模式|帧率|帧|源编号|接受状态|任务编号|元数据|jsonl|字段名?"
)


def _scan_forbidden(text: str, lang: str, categories: Sequence[Evidence]) -> List[Issue]:
    # Replace category spans with a same-length, non-whitespace, non-word
    # sentinel.  Replacing them with spaces would glue the words on either
    # side together, e.g. "a little fish down" -> "a little      down" and
    # falsely trigger the vague-position rule for "a little ... down".
    mask_sentinel = "\uE000"
    masked = list(text)
    for item in categories:
        for index in range(item.start, item.end):
            masked[index] = mask_sentinel
    scan_text = "".join(masked)
    # Ignore only conventional request hedges, preserving all evidence offsets.
    # Negation and uncertainty in the drawing content must still be caught.
    polite = (r"\b(?:could|would)\s+you\s+possibly(?=\s+(?:draw|sketch|illustrate|doodle|paint)\b)"
              if lang == "en" else r"(?:能不能|可不可以)(?=请|麻烦|劳驾)")
    scan_text = re.sub(polite, lambda m: mask_sentinel*len(m.group(0)), scan_text)
    rules = _EN_RULES if lang == "en" else _ZH_RULES
    issues: List[Issue] = []
    for code, pattern in rules:
        for match in pattern.finditer(scan_text):
            issues.append(Issue(code, match.group(0), match.start(), match.end()))
    for match in _EN_META_RE.finditer(scan_text):
        issues.append(Issue("meta_leak", match.group(0), match.start(), match.end()))
    for match in _ZH_META_RE.finditer(scan_text):
        issues.append(Issue("meta_leak", match.group(0), match.start(), match.end()))
    for match in _FRAME_LITERAL_RE.finditer(scan_text):
        issues.append(Issue("meta_leak", match.group(0), match.start(), match.end()))
    return issues


def _dedupe_issues(issues: Sequence[Issue]) -> List[Issue]:
    seen = set()
    out: List[Issue] = []
    for issue in sorted(issues, key=lambda item: (item.start, item.end, item.code, item.surface)):
        key = (issue.code, issue.surface, issue.start, issue.end)
        if key in seen:
            continue
        seen.add(key)
        out.append(issue)
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def analyze_instruction(
    text: str,
    lang: str,
    lexicon: Optional[CategoryLexicon] = None,
) -> Analysis:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if lang not in vocab.SUPPORTED_LANGS:
        raise ValueError(f"unsupported language {lang!r}")
    lex = lexicon or CategoryLexicon.builtin()
    normalized = normalize_text(text, lang)
    categories = _find_categories(normalized, lang, lex)
    assets = _find_assets(normalized, lang)

    if lang == "en":
        sizes = _english_sizes(normalized, categories)
        anchored, unanchored, position_issues = _english_positions(normalized)
    else:
        sizes = _chinese_sizes(normalized, categories)
        anchored, unanchored, position_issues = _chinese_positions(normalized)

    issues = list(position_issues)
    issues.extend(_scan_forbidden(normalized, lang, categories))
    issues = _dedupe_issues(issues)

    return Analysis(
        text=text,
        lang=lang,
        sizes=sizes,
        positions=anchored,
        unanchored_positions=unanchored,
        categories=categories,
        assets=assets,
        issues=issues,
    )
