"""Intent guard: require an affirmative request to actually draw.

``check_intent(text, lang)`` returns an empty list only when the text directly
asks for a drawing/depiction action.  It rejects placement/craft/erase/
recognition/image-search/speech actions, quotation/report framing, negation,
hypotheticals, alternatives, multiple tasks, and mere descriptions.  It is a
transparent rule-based guard over a finite set of linguistic constructions --
not a general natural-language understanding model.  See ``INTENT.md``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Sequence, Set, Tuple

from . import vocab

EN = "en"
ZH = "zh"
SUPPORTED_LANGS = (EN, ZH)

# Stable, documented rejection reason codes.  No reason == accepted.
MISSING_DRAW = "intent:missing_drawing_request"
NOT_EXECUTED = "intent:not_executed_or_reported"
NEGATED = "intent:negated_or_prohibited"
HYPOTHETICAL = "intent:hypothetical_or_conditional"
NON_DRAWING_ACTION = "intent:non_drawing_action"
MULTIPLE_TASKS = "intent:multiple_tasks"
ALTERNATIVE_TASK = "intent:alternative_task"
INVALID_LANG = "intent:invalid_language"
EMPTY_TEXT = "intent:empty_text"

_REASON_ORDER = (
    EMPTY_TEXT,
    INVALID_LANG,
    NOT_EXECUTED,
    NEGATED,
    HYPOTHETICAL,
    ALTERNATIVE_TASK,
    NON_DRAWING_ACTION,
    MULTIPLE_TASKS,
    MISSING_DRAW,
)

_QUOTE_SENTINEL = "\uE000"

_TRANSLATION = str.maketrans(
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


def _normalize(text: str, lang: str) -> str:
    value = unicodedata.normalize("NFKC", text).translate(_TRANSLATION).strip()
    if lang == EN:
        value = value.lower()
    return value


# ---------------------------------------------------------------------------
# Quotation spans and masking
# ---------------------------------------------------------------------------

_QUOTE_PATTERNS = (
    re.compile(r'"[^"\n]{1,800}"'),
    re.compile(r"“[^”\n]{1,800}”"),
    re.compile(r"「[^」\n]{1,800}」"),
    re.compile(r"『[^』\n]{1,800}』"),
    re.compile(r"`[^`\n]{1,800}`"),
    re.compile(r"(?<![A-Za-z0-9])'[^'\n]{1,800}'(?![A-Za-z0-9])"),
)


def _quote_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for pattern in _QUOTE_PATTERNS:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end()))
    spans.sort()
    merged: List[Tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _mask_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, end):
            chars[index] = _QUOTE_SENTINEL
    return "".join(chars)


def _inside_spans(position: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


# ---------------------------------------------------------------------------
# Built-in vocabulary reused for multi-object detection / restatement checks
# ---------------------------------------------------------------------------

_EN_CATEGORY_ALIASES: Tuple[str, ...] = tuple(
    sorted(
        {
            alias
            for spec in vocab.BUILTIN_CATEGORY_SPECS
            for alias in tuple(spec.get("en_aliases", ())) + (spec["en_noun"], spec["name"])
        },
        key=lambda item: (-len(item), item),
    )
)

_ZH_CATEGORY_ALIASES: Tuple[str, ...] = tuple(
    sorted(
        {
            alias
            for spec in vocab.BUILTIN_CATEGORY_SPECS
            for alias in tuple(spec.get("zh_aliases", ())) + (spec["zh_noun"],)
        },
        key=lambda item: (-len(item), item),
    )
)

_ZH_POSITION_ALIASES: Tuple[str, ...] = tuple(
    sorted(
        set(vocab.POSITION_ZH.values())
        | {
            "正中间",
            "正中心",
            "底部正中",
            "底部正中央",
            "顶部正中",
            "顶部正中央",
            "左侧中间",
            "右侧中间",
            "左侧正中",
            "右侧正中",
            "中间位置",
            "中心位置",
            "中央位置",
            "左下方",
            "右下方",
            "左上方",
            "右上方",
            "下方中央",
            "上方中央",
            "下方居中",
            "上方居中",
        },
        key=lambda item: (-len(item), item),
    )
)

_EN_CAT_FRAGMENT = "|".join(re.escape(alias) for alias in _EN_CATEGORY_ALIASES)
_ZH_CAT_FRAGMENT = "|".join(re.escape(alias) for alias in _ZH_CATEGORY_ALIASES)
_ZH_POS_FRAGMENT = "|".join(re.escape(alias) for alias in _ZH_POSITION_ALIASES)


# ---------------------------------------------------------------------------
# English: explicit drawing-request constructions
# ---------------------------------------------------------------------------

_EN_BASE = r"(?:draw|sketch|doodle|illustrate|paint)"
_EN_GERUND = r"(?:drawing|sketching|doodling|illustrating|painting)"

_EN_POLITE_FILL = (
    r"(?:please|kindly|possibly|maybe|perhaps|just|also|now|first|next|immediately|"
    r"right\s+away|do\s+me\s+a\s+favor\s+and|help\s+me(?:\s+to)?|help\s+us(?:\s+to)?|"
    r"be\s+able\s+to|be\s+willing\s+to|be\s+so\s+kind\s+as\s+to|"
    r"be\s+kind\s+enough\s+to)"
)

_EN_IMPERATIVE_FILL = (
    r"(?:please|kindly|now|just|simply|first|next|remember\s+to|make\s+sure\s+to|"
    r"be\s+sure\s+to|go\s+ahead(?:\s+and)?|help\s+me(?:\s+to)?|help\s+us(?:\s+to)?|"
    r"try\s+to|don't\s+forget\s+to|do\s+not\s+forget\s+to|never\s+forget\s+to)"
)

_EN_REQUEST_RES: Tuple[re.Pattern, ...] = (
    # 1. Imperative at the start of a sentence, after a comma/colon/semicolon,
    #    or as an imperative chain: "Take ... and draw ...".
    re.compile(
        r"(?:^|[.!?;:]\s*|,\s*|\band\s+|\bthen\s+)"
        r"(?:(?:" + _EN_IMPERATIVE_FILL + r")\b[\s,]*)*"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    # 2. Polite modal questions: Could/Would/Can/Will you (please/...) draw.
    re.compile(
        r"\b(?:could|would|can|will|might)\s+"
        r"(?:(?:" + _EN_POLITE_FILL + r")\b[\s,]*)*you\b[\s,]*"
        r"(?:(?:" + _EN_POLITE_FILL + r")\b[\s,]*)*"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    # 3. Would/Do you mind drawing ...
    re.compile(
        r"\b(?:would|could|do|can)\s+you\s+(?:please\s+)?mind\s+"
        r"(?P<verb>" + _EN_GERUND + r")\b",
        re.IGNORECASE,
    ),
    # 4. First-person request frames.
    re.compile(
        r"\bI\s*(?:would\s+like|'d\s+like|want|need|expect|require|love)\s+you\s+to\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s*(?:'m|\s+am)\s+(?:politely\s+)?(?:asking|requesting)\s+you\s+to\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:can|could|may)\s+I\s+(?:please\s+)?ask\s+you\s+to\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s*(?:'d|\s+would)\s+(?:really\s+)?appreciate\s+it\s+if\s+you\s+"
        r"(?:could|would)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s*(?:'d|\s+would)\s+be\s+(?:very\s+)?(?:grateful|happy)\s+if\s+you\s+"
        r"(?:could|would)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s+(?:was\s+)?hop(?:e|ing)\s+(?:that\s+)?you\s+(?:could|would|can|will)\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s*(?:'m|\s+am)\s+hoping\s+(?:that\s+)?you\s+"
        r"(?:could|would|can|will)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s+(?:was\s+)?wonder(?:ed|ing)?\s+(?:if|whether)\s+you\s+"
        r"(?:could|would|can)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s*(?:'m|\s+am)\s+wondering\s+(?:if|whether)\s+you\s+"
        r"(?:could|would|can)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s+(?:hope|wish)\s+you\s+(?:could|can|would|will)\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    # 5. Directive modality.
    re.compile(
        r"\byou\s+(?:should|must|need\s+to|have\s+to|ought\s+to|are\s+to|will|shall)\s+"
        r"(?:please\s+)?(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou(?:'re|\s+are)\s+(?:asked|requested|expected|required|supposed)\s+to\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou(?:'re|\s+are)\s+to\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    # 6. Task / goal statements.
    re.compile(
        r"\b(?:(?:the|your|our|this|my)\s+)?(?:task|job|goal|objective|assignment|"
        r"instruction|request)\s*(?:is|will\s+be|would\s+be|:)\s*"
        r"(?:for\s+you\s+)?(?:to\s+)?(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    # 7. Inclusive suggestions / joint task statements.
    re.compile(
        r"\blet(?:'s|\s+us)\s+(?:please\s+)?(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwe\s+(?:need\s+to|have\s+to|should|must|will)\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    # 8. Polite indirect / hedging questions.
    re.compile(
        r"\b(?:do\s+you\s+think|do\s+you\s+believe|would\s+you\s+say)\s+(?:that\s+)?you\s+"
        r"(?:could|can|would|might)\s+(?:possibly\s+|please\s+)?"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is\s+there\s+)?(?:any\s+)?chance\s+(?:that\s+)?you\s+"
        r"(?:could|can|would)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bif\s+you\s+(?:could|would|can|will)\s+(?:please\s+)?"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is\s+it|would\s+it\s+be)\s+possible\s+(?:for\s+you\s+)?to\s+"
        r"(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:how|what)\s+about\s+(?P<verb>" + _EN_GERUND + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI(?:'d|\s+would)\s+love\s+for\s+you\s+to\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s*(?:'d|\s+would)\s+(?:really\s+)?love\s+it\s+if\s+you\s+"
        r"(?:could|would)\s+(?P<verb>" + _EN_BASE + r")\b",
        re.IGNORECASE,
    ),
)

_EN_DRAW_ANY_RE = re.compile(
    r"\b(?:draw|draws|drawing|drew|drawn|sketch|sketches|sketching|sketched|"
    r"doodle|doodles|doodling|doodled|illustrate|illustrates|illustrating|"
    r"illustrated|paint|paints|painting|painted)\b",
    re.IGNORECASE,
)

_EN_REPORT_PREFIX_RE = re.compile(
    r"\b(?:say|says|said|saying|tell|tells|told|telling|write|writes|wrote|written|"
    r"writing|read|reads|reading|repeat|repeats|repeated|repeating|quote|quotes|"
    r"quoted|quoting|recite|recites|recited|reciting|translate|translates|translated|"
    r"translating|report|reports|reported|reporting|describe|describes|described|"
    r"describing|explain|explains|explained|explaining|mention|mentions|mentioned|"
    r"mentioning|ask|asks|asked|asking|answer|answers|answered|answering|spell|spells|"
    r"spelled|spelling|pronounce|pronounces|pronounced|pronouncing|word|words|worded|"
    r"wording|claim|claims|claimed|claiming)\b[^.!?;]{0,110}$",
    re.IGNORECASE,
)


def _en_report_before(text: str, position: int) -> bool:
    prefix = text[max(0, position - 140) : position]
    prefix = re.split(r"[.!?;]", prefix)[-1]
    return _EN_REPORT_PREFIX_RE.search(prefix) is not None


_EN_BAD_DRAW_OBJECT_RE = re.compile(
    r"^(?:(?:a|an|the|this|that|these|those|my|your|our|its)\s+)?"
    r"(?:attention|near|back|out|up|upon|from|conclusions?|comparisons?|distinctions?|"
    r"parallels?|inferences?|lessons?|lots?|water|blood|cards?|breath|salary|income|"
    r"pension|benefits|blank|curtains?|blinds?|bath|shower|guns?|weapons?|swords?|bow)\b",
    re.IGNORECASE,
)

_EN_BAD_PAINT_OBJECT_RE = re.compile(
    r"^(?:(?:a|an|the|this|that|these|those|my|your|our)\s+)?(?:marked\s+)?"
    r"(?:square|patch|box|area|region|surface|wall|bottle|apple|canvas|paper|"
    r"background|frame|bottle's|apple's)\b",
    re.IGNORECASE,
)

_EN_BAD_ILLUSTRATE_OBJECT_RE = re.compile(
    r"^(?:(?:the|a|an|this|that|these|those)\s+)?(?:point|idea|concept|example|"
    r"difference|importance|meaning|argument|theory|fact|how|why|that|this)\b",
    re.IGNORECASE,
)


def _en_bad_verb_use(verb: str, tail: str) -> bool:
    stem = verb.lower()
    if stem == "illustrating":
        stem = "illustrate"
    elif stem.endswith("ing"):
        stem = stem[:-3]
    rest = tail.lstrip()
    if stem == "draw" and _EN_BAD_DRAW_OBJECT_RE.match(rest):
        return True
    if stem == "paint" and _EN_BAD_PAINT_OBJECT_RE.match(rest):
        return True
    if stem == "illustrate" and _EN_BAD_ILLUSTRATE_OBJECT_RE.match(rest):
        return True
    return False


def _en_valid_matches(masked: str) -> List[Tuple[int, int, int]]:
    """Return (verb_start, match_start, match_end) for accepted request frames."""
    matches: List[Tuple[int, int, int]] = []
    for pattern in _EN_REQUEST_RES:
        for match in pattern.finditer(masked):
            start, end = match.span("verb")
            # Check the report frame before the whole request construction,
            # not before the embedded verb: "Can I ask you to draw..." is a
            # direct request, while "He asked if you could draw..." is not.
            if _en_report_before(masked, match.start()):
                continue
            if _en_bad_verb_use(match.group("verb"), masked[end : end + 100]):
                continue
            matches.append((start, match.start(), match.end()))
    return matches


def _en_valid_positions(masked: str) -> Set[int]:
    return {start for start, _match_start, _match_end in _en_valid_matches(masked)}


def _mask_ranges(text: str, ranges: Sequence[Tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in ranges:
        for index in range(max(0, start), min(len(chars), end)):
            chars[index] = _QUOTE_SENTINEL
    return "".join(chars)


# ---------------------------------------------------------------------------
# English: negation, hypotheticals, alternatives, competing actions
# ---------------------------------------------------------------------------

_EN_NEG_HEDGE_RE = re.compile(
    r"\b(?:if\s+you\s+don't\s+mind|if\s+you\s+do\s+not\s+mind|"
    r"if\s+you\s+wouldn't\s+mind|if\s+you\s+would\s+not\s+mind|"
    r"if\s+it(?:'s|\s+is)\s+not\s+too\s+much\s+trouble|"
    r"if\s+it(?:'s|\s+is)\s+not\s+a\s+problem|if\s+it(?:'s|\s+is)\s+not\s+a\s+bother|"
    r"if\s+that(?:'s|\s+is)\s+not\s+too\s+much(?:\s+trouble)?|"
    r"without\s+delay|without\s+further\s+ado|without\s+hesitation|"
    r"no\s+problem|no\s+worries|no\s+rush|no\s+hurry|not\s+a\s+problem|"
    r"not\s+a\s+bother|no\s+need\s+to\s+worry|not\s+to\s+worry|"
    r"don't\s+forget\s+to|do\s+not\s+forget\s+to|never\s+forget\s+to|"
    r"don't\s+hesitate\s+to|feel\s+free\s+to)\b",
    re.IGNORECASE,
)

_EN_NEG_RE = re.compile(
    r"\b(?:do|does|did|can|could|would|will|should|shall|may|might|must|need|needs|dare)"
    r"\s+not\b|n't\b|\b(?:never|without|avoid|avoiding|stop|quit|forbid|forbids|"
    r"forbidden|prohibit|prohibits|prohibited|refuse|refuses|refused|decline|declines|"
    r"declined|no\s+need(?:\s+to)?|no\s+drawing|no\s+sketching|not\s+to\s+(?:draw|"
    r"sketch|doodle|illustrate|paint))\b|\bnot\b",
    re.IGNORECASE,
)

_EN_HYPO_IF_RE = re.compile(
    r"\bif\s+(?:only\s+)?(?:i|we|one|they|he|she|you)\s+"
    r"(?:(?:were|was)\s+to\s+|had\s+to\s+|"
    r"(?:wanted?|needed?|asked?|told?|expected?|required?|supposed?)\s+"
    r"(?:me\s+|us\s+|you\s+|him\s+|her\s+|them\s+)?to\s+|"
    r"(?:happen(?:ed)?|choose|chose|decide|decided|plan|planned|intend|intended)\s+to\s+|"
    r"ever\s+|just\s+)?"
    r"(?:draw|draws|drawing|drew|drawn|sketch\w*|doodle\w*|illustrat\w*|paint\w*)\b",
    re.IGNORECASE,
)

_EN_HYPO_TRIGGER_RE = re.compile(
    r"\b(?:suppose|supposing|assume|assuming|imagine|imagining|pretend|hypothetically|"
    r"what\s+if|even\s+if|as\s+if|if\s+only)\b[^.!?;]{0,110}?\b"
    r"(?:draw|draws|drawing|drew|drawn|sketch\w*|doodle\w*|illustrat\w*|paint\w*)\b",
    re.IGNORECASE,
)

_EN_OR_RE = re.compile(r"\bor\b", re.IGNORECASE)

_EN_ACTION_RES: Tuple[re.Pattern, ...] = (
    re.compile(
        r"\b(?:put|puts|putting|place|places|placed|placing|stick|sticks|sticking|stuck|"
        r"paste|pastes|pasted|pasting|glue|glues|glued|gluing|attach|attaches|attached|"
        r"attaching|affix|affixes|affixed|affixing|apply|applies|applied|applying|mount|"
        r"mounts|mounted|mounting|install|installs|installed|installing|insert|inserts|"
        r"inserted|inserting|deposit|deposits|deposited|depositing|lay|lays|laid|laying|"
        r"tape|tapes|taped|taping|pin|pins|pinned|pinning|nail|nails|nailed|nailing|"
        r"screw|screws|screwed|screwing|weld|welds|welded|welding|sew|sews|sewed|sewing|"
        r"add|adds|adding|added|save|saves|saving|saved|copy|copies|copying|copied|"
        r"duplicate|duplicates|duplicating|duplicated|export|exports|exporting|exported|"
        r"import|imports|importing|imported|send|sends|sending|sent|submit|submits|"
        r"submitting|submitted|share|shares|sharing|shared|rename|renames|renaming|"
        r"renamed|store|stores|storing|stored)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:erase|erases|erased|erasing|delete|deletes|deleted|deleting|remove|removes|"
        r"removed|removing|wipe|wipes|wiped|wiping|rub|rubs|rubbed|rubbing|"
        r"cross\s+out|crosses\s+out|crossed\s+out|crossing\s+out|"
        r"clean\s+off|cleans\s+off|cleaned\s+off|cleaning\s+off|black\s+out|blacks\s+out|"
        r"blacked\s+out|blacking\s+out|white\s+out|whites\s+out|whited\s+out|"
        r"whiting\s+out|clear\s+(?:off|away|the|it|them|this|that|all)|"
        r"clears\s+(?:off|away|the|it|them|this|that|all)|"
        r"cleared\s+(?:off|away|the|it|them|this|that|all)|"
        r"clearing\s+(?:off|away|the|it|them|this|that|all))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:say|says|saying|said|tell|tells|telling|told|write|writes|writing|wrote|"
        r"written|repeat|repeats|repeating|repeated|quote|quotes|quoting|quoted|cite|cites|"
        r"citing|recite|recites|reciting|recited|mention|mentions|mentioning|mentioned|"
        r"report|reports|reporting|reported|ask|asks|asking|asked|answer|answers|answering|"
        r"answered|discuss|discusses|discussing|discussed|type|types|typing|typed|spell|"
        r"spells|spelled|spelling|pronounce|pronounces|pronounced|pronouncing|translate|"
        r"translates|translated|translating|describe|describes|described|describing|"
        r"explain|explains|explained|explaining|read|reads|reading|interpret|interprets|"
        r"interpreted|interpreting|define|defines|defined|defining|name|names|named|naming|"
        r"label|labels|labeled|labelled|labeling|labelling|identify|identifies|identified|"
        r"identifying|recognize|recognizes|recognized|recognizing|recognise|recognises|"
        r"recognised|recognising|classify|classifies|classified|classifying|detect|detects|"
        r"detected|detecting|caption|captions|captioned|captioning|categorize|categorizes|"
        r"categorized|categorizing|point\s+out|points\s+out|pointed\s+out|pointing\s+out|"
        r"point\s+to|points\s+to|pointed\s+to|pointing\s+to)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:find|finds|finding|found|locate|locates|located|locating|search|searches|"
        r"searched|searching|look\s+for|looks\s+for|looking\s+for|look\s+up|looks\s+up|"
        r"looking\s+up|hunt\s+for|hunts\s+for|hunting\s+for|seek|seeks|seeking|sought|"
        r"retrieve|retrieves|retrieved|retrieving|fetch|fetches|fetched|fetching|"
        r"pull\s+up|pulls\s+up|pulled\s+up|pulling\s+up|bring\s+me|brings\s+me|brought\s+me|"
        r"get\s+me|gets\s+me|got\s+me|browse|browses|browsing|browsed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:print|prints|printing|printed|stamp|stamps|stamping|stamped|engrave|engraves|"
        r"engraving|engraved|carve|carves|carving|carved|cut|cuts|cutting|photocopy|"
        r"photocopies|photocopied|photocopying|scan|scans|scanning|scanned|xerox|emboss|"
        r"embosses|embossing|embossed|laser|lasers|lasering|lasered|project|projects|"
        r"projecting|projected|play|plays|playing|played|display|displays|displaying|"
        r"displayed|show|shows|showing|shown|open|opens|opening|opened|download|downloads|"
        r"downloading|downloaded|upload|uploads|uploading|uploaded)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:color|colors|colored|coloring|colour|colours|coloured|colouring|shade|shades|"
        r"shaded|shading|tint|tints|tinted|tinting|fill\s+in|fills\s+in|filled\s+in|"
        r"filling\s+in|highlight|highlights|highlighted|highlighting|photograph|photographs|"
        r"photographed|photographing|film|films|filmed|filming)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:fold|folds|folding|folded|mold|molds|molding|molded|mould|moulds|moulding|"
        r"moulded|sculpt|sculpts|sculpting|sculpted|drill|drills|drilling|drilled|punch|"
        r"punches|punching|punched|tear|tears|tearing|tore|torn|burn|burns|burning|burnt|"
        r"baked|bake|baking|wash|washes|washing|washed|clean|cleans|cleaning|cleaned|"
        r"measure|measures|measuring|measured|weigh|weighs|weighing|weighed|eat|eats|eating|"
        r"ate|eaten|drink|drinks|drinking|drank|drunk|throw|throws|throwing|threw|thrown|"
        r"move|moves|moving|moved|pour|pours|pouring|poured|sprinkle|sprinkles|sprinkling|"
        r"sprinkled|water|waters|watering|watered)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdraw(?:s|ing|n)?\s+(?:(?:a|an|the|this|that|these|those|my|your|our|its)\s+)?"
        r"(?:attention|conclusions?|comparisons?|distinctions?|parallels?|inferences?|"
        r"lessons?|lots?|blank|near|back|out|up|upon|from|water|blood|cards?|breath|"
        r"salary|income|pension|benefits|bath|shower|curtains?|blinds?|guns?|weapons?|"
        r"swords?|bow)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bpaint(?:s|ed|ing)?\s+(?:(?:a|an|the|this|that)\s+)?(?:marked\s+)?"
        r"(?:square|patch|box|area|region|surface|wall|bottle|apple|canvas|paper|"
        r"background|frame|bottle's|apple's)\b",
        re.IGNORECASE,
    ),
)

_EN_SECOND_CATEGORY_RE = re.compile(
    r"\b(?:" + _EN_BASE + r")\b[^.!?;]{0,100}?\b(?:and|plus)\b[^.!?;]{0,35}?\b(?:"
    + _EN_CAT_FRAGMENT
    + r")\b",
    re.IGNORECASE,
)


def _check_en(norm: str, masked: str, quote_spans: Sequence[Tuple[int, int]]) -> List[str]:
    reasons: Set[str] = set()
    valid_matches = _en_valid_matches(masked)
    valid_positions = {start for start, _match_start, _match_end in valid_matches}

    quoted_draw = any(
        _inside_spans(match.start(), quote_spans) for match in _EN_DRAW_ANY_RE.finditer(norm)
    )
    reported = any(
        _en_report_before(masked, match.start())
        for pattern in _EN_REQUEST_RES
        for match in pattern.finditer(masked)
    )
    if reported or (quoted_draw and not valid_positions):
        reasons.add(NOT_EXECUTED)

    neg_text = _EN_NEG_HEDGE_RE.sub(" ", masked)
    if _EN_NEG_RE.search(neg_text):
        reasons.add(NEGATED)

    if _EN_HYPO_IF_RE.search(masked) or _EN_HYPO_TRIGGER_RE.search(masked):
        reasons.add(HYPOTHETICAL)

    if _EN_OR_RE.search(masked):
        reasons.add(ALTERNATIVE_TASK)

    # Polite request frames such as "May I ask you to doodle ..." and "I'm
    # asking you to draw ..." contain speech words that are part of the
    # request itself.  Mask accepted request frames before looking for
    # competing actions, so those legitimate questions are not rejected.
    action_text = _mask_ranges(
        masked, [(match_start, match_end) for _start, match_start, match_end in valid_matches]
    )
    action_found = any(pattern.search(action_text) for pattern in _EN_ACTION_RES)
    if action_found:
        reasons.add(NON_DRAWING_ACTION)

    if len(valid_positions) > 1 or _EN_SECOND_CATEGORY_RE.search(masked):
        reasons.add(MULTIPLE_TASKS)
    if valid_positions and action_found:
        reasons.add(MULTIPLE_TASKS)

    if not valid_positions:
        reasons.add(MISSING_DRAW)
    return [code for code in _REASON_ORDER if code in reasons]


# ---------------------------------------------------------------------------
# Chinese: explicit drawing-request constructions
# ---------------------------------------------------------------------------

_ZH_DRAW = r"(?:画|绘制|描画|勾画|手绘|绘画|绘图)"
_ZH_DRAW_RE = re.compile(_ZH_DRAW)

_ZH_LEAD = r"(?:(?:那|那么|好的|好|嗯|现在|接下来|下面|然后|先|再|赶紧|尽快|直接|就)\s*)*"
_ZH_ADVERBS = (
    r"(?:(?:先|再|然后|接着|就|也|还|又|快|赶紧|尽快|好好|继续|不妨|不如|何不|"
    r"直接|马上|立刻|现在|来|去|要|得|只需|只要|需要|必须|务必)\s*)*"
)

_ZH_POLITE_START_RE = re.compile(
    r"^"
    + _ZH_LEAD
    + r"(?:请|麻烦|劳驾|拜托|烦请|有劳|帮我|帮忙|给我|替我|为我|能不能|能否|"
    r"可不可以|可以|可否|能|能请|能麻烦|能帮|愿意|愿不愿意|肯不肯|别忘了|"
    r"不要忘了|不要忘记|别忘记|千万(?:别|不要)忘了|记得|"
    r"(?:你|您)(?:能|可以|可不可以|能不能|能否|可否|愿意|愿不愿意|肯|肯不肯))"
)

_ZH_TASK_START_RE = re.compile(
    r"^"
    + _ZH_LEAD
    + r"(?:(?:你的|您的|我们的?|本次的?|这次的?)?(?:任务|工作|目标|要求|指令|目的)"
    r"(?:是|为|就是)?|"
    r"(?:这次|本次)(?:要|需要|得|来)|"
    r"(?:我们|咱们)(?:要|需要|得|来|就)|"
    r"(?:现在|接下来|下面)(?:要|需要|得|来|就))"
)

_ZH_FIRST_PERSON_RE = re.compile(
    r"^"
    + _ZH_LEAD
    + r"(?:我|我们)?(?:很|非常|真心|诚恳地?|诚恳|真诚地?)?"
    r"(?:想|希望|需要|想要|请求|恳请|盼望|期待)(?:请|麻烦)?(?:你|您)(?:能|可以)?"
)

_ZH_LOCATIVE_START_RE = re.compile(r"^" + _ZH_LEAD + r"(?:在|把|将)")

_ZH_POSITION_FRONT = (
    r"(?:(?:正中央|正中间|正中心|中心位置|中央位置|中央|中心|左下角|右下角|左上角|"
    r"右上角|底部正中央|底部中央|底部正中|顶部正中央|顶部中央|顶部正中|左侧正中|"
    r"右侧正中|左侧中部|右侧中部|左侧中间|右侧中间|左侧中段|右侧中段|正下方|正上方|"
    r"下方|上方|中间)\s*(?:位置|处)?\s*)?"
)

_ZH_DIRECT_START_RE = re.compile(
    r"^"
    + _ZH_LEAD
    + _ZH_POSITION_FRONT
    + _ZH_ADVERBS
    + r"(?P<verb>"
    + _ZH_DRAW
    + r")(?![好完过得的着家笔布纸册了])"
)

_ZH_TOPIC_DRAW_RE = re.compile(
    r"^[^，,。；;：:！？!?\n]{1,24}?(?:就|请|麻烦|可以|要|得|来)"
    r"(?P<verb>" + _ZH_DRAW + r")(?:在|到|成|上|下|出)"
)
_ZH_SIZE_HINT_RE = re.compile(r"大号|中号|小号|大尺寸|中尺寸|小尺寸")

_ZH_YOU_IMPERATIVE_RE = re.compile(
    r"^"
    + _ZH_LEAD
    + r"(?:你|您)(?:就|先|再|也|还|来|去|快|赶紧|尽快|马上|立刻|现在|直接|好好|"
    r"要|得|帮(?:我|忙)?)?(?P<verb>"
    + _ZH_DRAW
    + r")(?![好完过得的着家笔布纸册了])"
)

# Polite conditional hedges that should not be mistaken for hypotheticals.
# A hedge must be followed by 的话 or a comma; otherwise "如果可以画..." stays
# a conditional fragment rather than a direct request.
_ZH_POLITE_HEDGE_RE = re.compile(
    r"(?:(?:如果|若|要是|倘若|如)(?:您|你)?"
    r"(?:方便|可以|可能|愿意|能|能够|不介意|不麻烦|不嫌麻烦)"
    r"(?:的话[，,]?|[，,])|"
    r"(?:您|你)?(?:不介意|不嫌麻烦|不麻烦|方便)(?:的话[，,]?|[，,]))"
)

_ZH_HYPO_RE = re.compile(
    r"(?:如果|假如|假设|假定|设想|想象|幻想|假想|试想|倘若|若是|要是|万一|假使|"
    r"假若|就算|即使|即便|哪怕|如果只是)[^。！？；!?;]{0,60}?"
    r"(?:画|绘制|描画|勾画|手绘|绘画|绘图)"
)

_ZH_ALT_RE = re.compile(r"或者|或是|还是|或(?!许)|要么|二选一|任选")

_ZH_REPORT_PREFIX_RE = re.compile(
    r"(?:说|说道|讲|写着|写道|写|念|读|朗读|复述|引用|引述|转述|翻译|回答|回复|"
    r"声称)[^。！？；!?;]{0,70}$"
)


def _zh_report_before(text: str, position: int) -> bool:
    prefix = text[max(0, position - 90) : position]
    prefix = re.split(r"[。！？；!?;]", prefix)[-1]
    return _ZH_REPORT_PREFIX_RE.search(prefix) is not None


def _zh_iter_clauses(masked: str) -> Iterable[Tuple[str, int]]:
    for match in re.finditer(r"[^，,。；;：:！？!?\n]+", masked):
        raw = match.group(0)
        leading = len(raw) - len(raw.lstrip())
        core = raw.strip()
        if core:
            yield core, match.start() + leading


def _zh_core_request(clause: str) -> bool:
    if _ZH_POLITE_START_RE.match(clause):
        return True
    if _ZH_TASK_START_RE.match(clause):
        return True
    if _ZH_FIRST_PERSON_RE.match(clause):
        return True
    if _ZH_LOCATIVE_START_RE.match(clause):
        return True
    if _ZH_DIRECT_START_RE.match(clause):
        return True
    topic = _ZH_TOPIC_DRAW_RE.match(clause)
    if topic is not None and _ZH_SIZE_HINT_RE.search(clause[: topic.start("verb")]):
        return True
    if _ZH_YOU_IMPERATIVE_RE.match(clause):
        return True
    return False


def _zh_clause_is_request(clause: str) -> bool:
    if _zh_core_request(clause):
        return True
    stripped = _ZH_POLITE_HEDGE_RE.sub("", clause, count=1).lstrip()
    if stripped != clause.lstrip() and stripped and _zh_core_request(stripped):
        return True
    return False


def _zh_valid_positions(masked: str) -> Set[int]:
    positions: Set[int] = set()
    for clause, offset in _zh_iter_clauses(masked):
        if _ZH_DRAW_RE.search(clause) is None:
            continue
        if not _zh_clause_is_request(clause):
            continue
        for match in _ZH_DRAW_RE.finditer(clause):
            position = offset + match.start()
            if not _zh_report_before(masked, position):
                positions.add(position)
    return positions


def _zh_is_position_restatement(masked: str, position: int) -> bool:
    """True for the second verb in '画...，画在正中央' (same drawing task)."""
    verb_match = _ZH_DRAW_RE.match(masked, position)
    if verb_match is None:
        return False
    after = masked[verb_match.end() :]
    clause_tail = re.split(r"[，,。；;：:！？!?\n]", after, maxsplit=1)[0]
    if not re.match(r"\s*在", clause_tail):
        return False
    if not any(alias in clause_tail for alias in _ZH_POSITION_ALIASES):
        return False
    if any(alias in clause_tail for alias in _ZH_CATEGORY_ALIASES):
        return False
    return True


def _zh_effective_positions(valid_positions: Set[int], masked: str) -> Set[int]:
    ordered = sorted(valid_positions)
    if len(ordered) <= 1:
        return set(ordered)
    effective = {ordered[0]}
    for position in ordered[1:]:
        if not _zh_is_position_restatement(masked, position):
            effective.add(position)
    return effective


# ---------------------------------------------------------------------------
# Chinese: negation, hypotheticals, competing actions
# ---------------------------------------------------------------------------

_ZH_ANOT_A_RE = re.compile(r"能不能|可不可以|愿不愿意|肯不肯|要不要|好不好|行不行|是不是")
_ZH_DOUBLE_NEG_RE = re.compile(r"不得不|不能不")

_ZH_NEG_AUX = (
    r"(?:再|去|来|要|想要|想|打算|准备|愿意?|能|能够|可以|可|准|许|必|必须|必要|"
    r"得|用|需要|需|你|您|我|我们|把|将|给|给我|帮我|真的?|确实|实在|随便|乱|擅自|"
    r"直接|马上|立刻|现在|一定|是|有|太|很|怎么|先|就|也|还|又|都|全|完全|根本|"
    r"压根|从来|从不|绝不|决不|千万|请|不要|不用|别|让|叫|允许|准许|令|使|由){0,4}"
)

_ZH_NEG_RE = re.compile(
    r"(?:请勿|无需|无须|不需要|不需|不必|不用|不要|不能|不可以|不可|不准|不许|"
    r"禁止|拒绝|避免|停止|停|休想|(?<![特分区类差告个级识辨性])别|莫|勿|并非|不是|不|没|没有)"
    r"\s*" + _ZH_NEG_AUX + r"\s*" + _ZH_DRAW
)

_ZH_NEG_BROAD_RE = re.compile(
    r"(?:不要|请勿|切勿|勿|不用|不必|不能|不可以|不可|不准|不许|禁止|拒绝|避免|"
    r"停止|无需|无须|不需|不需要|没必要|没有必要|不允许|不让|没让|没有让|不打算|"
    r"不准备|不希望|不想|不要求)[^，,。；;！？!?]{0,60}?" + _ZH_DRAW
    + r"|(?<![特分区类差告个级识辨性])别(?:再|去|来|要|想|在|把|将|给|往|向|对|乱|"
    r"随便|急着)[^，,。；;！？!?]{0,60}?" + _ZH_DRAW
    + r"|(?:^|[，,。；;！？!?：:])\s*(?:我|我们)?(?:不|没|没有)(?:在|把|将|给|向|往|"
    r"对|要|会|肯|愿|打算|准备|希望|想|允许|让)[^，,。；;！？!?]{0,60}?" + _ZH_DRAW
)

_ZH_REMINDER_RE = re.compile(r"(?:千万)?(?:别忘记|别忘了|不要忘记|不要忘了)")

_ZH_ACTION_RE = re.compile(
    r"放|摆|贴|粘|添|加|"
    r"放置|放到|放进|放入|放在|放上|放下|放一|放个|放条|放只|放颗|放朵|放道|放棵|"
    r"摆上|摆在|摆放|摆一|摆个|摆好|放好|"
    r"贴上|贴在|贴到|贴一|贴个|贴纸|贴画|粘贴|粘上|粘在|粘一|粘住|"
    r"保存|复制|拷贝|下载|上传|发送|提交|收藏|分享|导出|导入|重命名|"
    r"添上|添加|添一|添个|加上|加一|加个|加入|安装|装配|固定|挂上|挂在|挂一|"
    r"钉上|钉在|钉一|拿来|拿起|拿出|取出|搬|挪|移动|移到|搬到|"
    r"擦|抹|删|清除|删除|去掉|去除|涂掉|划掉|洗掉|消掉|"
    r"识别|认出|辨认|辨别|分辨|说出|指出|告诉|描述|解释|命名|标注|分类|"
    r"回答|回复|朗读|复述|引用|引述|转述|翻译|抄写|背诵|记录|签名|签字|"
    r"说|讲|写|读|念|"
    r"找|搜|检索|查看|翻阅|翻看|浏览|打开|播放|显示|展示|"
    r"打印|复印|扫描|盖章|盖印|雕刻|刻出|刻上|剪|裁剪|剪下|剪出|切开|切割|"
    r"折叠|折出|折纸|拼贴|拼接|投影|投射|"
    r"涂色|上色|填色|染色|涂成|着色|配色|刷色|"
    r"测量|计算|称重|品尝|吃掉|喝掉|摧毁|破坏|扔掉|丢掉|移走"
)


def _zh_negated(masked: str) -> bool:
    text = _ZH_ANOT_A_RE.sub("能", masked)
    text = _ZH_DOUBLE_NEG_RE.sub("必须", text)
    text = _ZH_REMINDER_RE.sub(lambda match: " " * len(match.group(0)), text)
    return _ZH_NEG_RE.search(text) is not None or _ZH_NEG_BROAD_RE.search(text) is not None


def _zh_hypothetical(masked: str) -> bool:
    text = _ZH_POLITE_HEDGE_RE.sub(lambda match: " " * len(match.group(0)), masked)
    return _ZH_HYPO_RE.search(text) is not None


_ZH_SECOND_CATEGORY_RE = re.compile(
    r"(?:画|绘制|描画|勾画|手绘|绘画|绘图)[^。！？；!?;]{0,70}?"
    r"(?:和|与|跟|以及|还有|外加)[^。！？；!?;]{0,20}?(?:" + _ZH_CAT_FRAGMENT + r")"
)


def _check_zh(norm: str, masked: str, quote_spans: Sequence[Tuple[int, int]]) -> List[str]:
    reasons: Set[str] = set()
    valid_positions = _zh_valid_positions(masked)

    quoted_draw = any(
        _inside_spans(match.start(), quote_spans) for match in _ZH_DRAW_RE.finditer(norm)
    )
    outside_positions = [match.start() for match in _ZH_DRAW_RE.finditer(masked)]
    reported = any(_zh_report_before(masked, position) for position in outside_positions)
    if reported or (quoted_draw and not valid_positions):
        reasons.add(NOT_EXECUTED)

    if _zh_negated(masked):
        reasons.add(NEGATED)

    if _zh_hypothetical(masked):
        reasons.add(HYPOTHETICAL)

    if _ZH_ALT_RE.search(masked):
        reasons.add(ALTERNATIVE_TASK)

    action_found = _ZH_ACTION_RE.search(masked) is not None
    if action_found:
        reasons.add(NON_DRAWING_ACTION)

    effective = _zh_effective_positions(valid_positions, masked)
    if len(effective) > 1 or _ZH_SECOND_CATEGORY_RE.search(masked):
        reasons.add(MULTIPLE_TASKS)
    if valid_positions and action_found:
        reasons.add(MULTIPLE_TASKS)

    if not valid_positions:
        reasons.add(MISSING_DRAW)
    return [code for code in _REASON_ORDER if code in reasons]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def check_intent(text: str, lang: str) -> List[str]:
    """Return extra rejection reasons; an empty list means the intent passed.

    ``lang`` must be ``"en"`` or ``"zh"``.  See ``INTENT.md`` for the finite
    construction coverage and known boundaries of this guard.
    """
    if lang not in SUPPORTED_LANGS:
        return [INVALID_LANG]
    if not isinstance(text, str) or not text.strip():
        return [EMPTY_TEXT]

    normalized = _normalize(text, lang)
    quote_spans = _quote_spans(normalized)
    masked = _mask_spans(normalized, quote_spans)
    if lang == EN:
        return _check_en(normalized, masked, quote_spans)
    return _check_zh(normalized, masked, quote_spans)
