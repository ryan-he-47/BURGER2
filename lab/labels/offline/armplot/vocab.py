"""Canonical vocabulary and immutable task constants for the offline subsystem.

Only the Python standard library is used.  All surface wording lives in
``styles.py`` / ``lexicon.py``; this module defines the contract vocabulary.
"""

from __future__ import annotations

from typing import Dict, Tuple

GENERATOR_VERSION = "1.0.0"
LABEL_SCHEMA = "armplot-label/v1"
REVIEW_SCHEMA = "armplot-review/v1"
REJECTED_SCHEMA = "armplot-rejected/v1"
REWRITE_AUDIT_SCHEMA = "armplot-rewrite-audit/v1"
REWRITE_VERIFIED_SCHEMA = "armplot-rewrite/v1"
MANIFEST_SCHEMA = "armplot-manifest/v1"

FRAME = "upright_patch_v1"
SUPPORTED_LANGS: Tuple[str, ...] = ("en", "zh")

SIZES: Tuple[str, ...] = ("small", "medium", "large")
POSITIONS: Tuple[str, ...] = (
    "lower left",
    "bottom center",
    "lower right",
    "middle left",
    "center",
    "middle right",
    "upper left",
    "top center",
    "upper right",
)
DEFAULT_SIZE = "medium"
DEFAULT_POSITION = "center"

ASSETS: Tuple[str, ...] = ("bottle", "ycb_apple")
ASSET_SURFACES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "bottle": {"en": ("bottle", "bottles"), "zh": ("瓶子",)},
    "ycb_apple": {"en": ("apple", "apples"), "zh": ("苹果",)},
}

SIZE_ZH: Dict[str, str] = {
    "small": "小号",
    "medium": "中号",
    "large": "大号",
}

POSITION_ZH: Dict[str, str] = {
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

# Built-in natural category words.  Aliases cover common natural synonyms and
# simple plurals for the *independent* analyzer; the generator uses en_noun /
# zh_noun plus the classifier below.
BUILTIN_CATEGORY_SPECS = (
    {
        "name": "fish",
        "en_noun": "fish",
        "zh_noun": "鱼",
        "zh_classifier": "条",
        "en_aliases": ("fish", "fishes"),
        "zh_aliases": ("鱼",),
    },
    {
        "name": "smiley face",
        "en_noun": "smiley face",
        "zh_noun": "笑脸",
        "zh_classifier": "个",
        "en_aliases": (
            "smiley faces",
            "smiley face",
            "smiling faces",
            "smiling face",
            "happy faces",
            "happy face",
            "smilies",
            "smiley",
        ),
        "zh_aliases": ("微笑的脸", "笑眯眯的脸", "笑脸"),
    },
    {
        "name": "worm",
        "en_noun": "worm",
        "zh_noun": "虫子",
        "zh_classifier": "条",
        "en_aliases": ("earthworms", "earthworm", "worms", "worm"),
        "zh_aliases": ("毛毛虫", "蠕虫", "小虫", "虫子"),
    },
    {
        "name": "star",
        "en_noun": "star",
        "zh_noun": "星星",
        "zh_classifier": "颗",
        "en_aliases": ("stars", "star"),
        "zh_aliases": ("五角星", "星星", "星形"),
    },
    {
        "name": "heart",
        "en_noun": "heart",
        "zh_noun": "爱心",
        "zh_classifier": "颗",
        "en_aliases": ("hearts", "heart"),
        "zh_aliases": ("爱心", "心形"),
    },
    {
        "name": "flower",
        "en_noun": "flower",
        "zh_noun": "花朵",
        "zh_classifier": "朵",
        "en_aliases": ("blossoms", "blossom", "flowers", "flower"),
        "zh_aliases": ("花朵", "鲜花", "花"),
    },
    {
        "name": "sun",
        "en_noun": "sun",
        "zh_noun": "太阳",
        "zh_classifier": "个",
        "en_aliases": ("suns", "sun"),
        "zh_aliases": ("太阳",),
    },
    {
        "name": "lightning",
        "en_noun": "lightning bolt",
        "zh_noun": "闪电",
        "zh_classifier": "道",
        "en_aliases": (
            "lightning bolts",
            "lightning bolt",
            "thunderbolts",
            "thunderbolt",
            "lightning",
        ),
        "zh_aliases": ("闪电", "雷电"),
    },
    {
        "name": "cloud",
        "en_noun": "cloud",
        "zh_noun": "云朵",
        "zh_classifier": "朵",
        "en_aliases": ("clouds", "cloud"),
        "zh_aliases": ("云朵", "云"),
    },
    {
        "name": "cat",
        "en_noun": "cat",
        "zh_noun": "小猫",
        "zh_classifier": "只",
        "en_aliases": ("kittens", "kitten", "kitties", "kitty", "cats", "cat"),
        "zh_aliases": ("小猫", "猫咪", "猫"),
    },
    {
        "name": "butterfly",
        "en_noun": "butterfly",
        "zh_noun": "蝴蝶",
        "zh_classifier": "只",
        "en_aliases": ("butterflies", "butterfly"),
        "zh_aliases": ("蝴蝶",),
    },
    {
        "name": "tree",
        "en_noun": "tree",
        "zh_noun": "树",
        "zh_classifier": "棵",
        "en_aliases": ("trees", "tree"),
        "zh_aliases": ("树木", "树"),
    },
)

BUILTIN_CATEGORIES: Tuple[str, ...] = tuple(spec["name"] for spec in BUILTIN_CATEGORY_SPECS)
