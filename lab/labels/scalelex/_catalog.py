"""Catalog loading and language-surface indexes for :mod:`scalelex`.

The JSON file is the single source of names.  A category added to
``catalog.json`` becomes usable by ``canonical`` and ``validate`` without
changing the engine.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


CATALOG_PATH = Path(__file__).with_name("catalog.json")
REQUIRED_ASSETS = (
    "bottle",
    "ycb_apple",
    "yellow_mug",
    "tall_mug",
    "white_mug",
    "jar",
    "omni_apple",
)
SIZES = ("small", "medium", "large")
POSITIONS = (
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
_ITEM_KEYS = ("en", "zh", "zh_classifier", "en_aliases", "zh_aliases")
_HYPHENS = re.compile(r"[-\u2010-\u2011\u2012\u2013\u2014\u2015\u2212]+")


def normalize_text(value: str) -> str:
    """Canonical spelling used for matching: NFKC, case-folded, loose hyphens."""
    text = unicodedata.normalize("NFKC", value)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = _HYPHENS.sub(" ", text.casefold())
    return re.sub(r"\s+", " ", text).strip()


def _check_item(name: str, item: object) -> None:
    if not isinstance(item, dict) or not all(key in item for key in _ITEM_KEYS):
        raise ValueError(f"catalog entry {name!r} must contain keys {_ITEM_KEYS!r}")
    for key in ("en", "zh", "zh_classifier"):
        if not isinstance(item[key], str) or not item[key].strip():
            raise ValueError(f"catalog entry {name!r}: {key} must be a non-empty string")
    for key in ("en_aliases", "zh_aliases"):
        aliases = item[key]
        if (
            not isinstance(aliases, list)
            or not aliases
            or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
        ):
            raise ValueError(f"catalog entry {name!r}: {key} must be a non-empty string list")


def _load_catalog() -> dict:
    with CATALOG_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not all(key in data for key in ("assets", "categories")):
        raise ValueError("catalog must be an object containing assets and categories")
    assets, categories = data["assets"], data["categories"]
    if not isinstance(assets, dict) or not isinstance(categories, dict):
        raise ValueError("assets and categories must be objects")
    if not all(name in assets for name in REQUIRED_ASSETS):
        raise ValueError("catalog assets are missing a required key")
    for name, item in assets.items():
        _check_item(name, item)
    for name, item in categories.items():
        _check_item(name, item)
    return data


CATALOG = _load_catalog()
ASSETS = CATALOG["assets"]
CATEGORIES = CATALOG["categories"]


def _build_surfaces(items: dict, lang: str) -> tuple[dict[str, set[str]], str]:
    surfaces: dict[str, set[str]] = {}
    for canonical_name, item in items.items():
        values = [item["en"], *item["en_aliases"]] if lang == "en" else [item["zh"], *item["zh_aliases"]]
        for value in values:
            surface = normalize_text(value)
            if surface:
                surfaces.setdefault(surface, set()).add(canonical_name)
    ordered = sorted(surfaces, key=lambda term: (-len(term), term))
    alternation = "|".join(re.escape(term) for term in ordered)
    return surfaces, alternation


ASSET_SURFACES: dict[str, dict[str, set[str]]] = {}
CATEGORY_SURFACES: dict[str, dict[str, set[str]]] = {}
ASSET_ALTS: dict[str, str] = {}
CATEGORY_ALTS: dict[str, str] = {}
for _lang in ("en", "zh"):
    ASSET_SURFACES[_lang], ASSET_ALTS[_lang] = _build_surfaces(ASSETS, _lang)
    CATEGORY_SURFACES[_lang], CATEGORY_ALTS[_lang] = _build_surfaces(CATEGORIES, _lang)

# All-match expressions consume the longest catalogue expression at a position.
# They are used where substring ambiguity matters (猫 vs 猫头鹰, clock vs alarm clock).
ASSET_ALL_RE = {
    lang: re.compile(
        ("(?<![a-z0-9])" if lang == "en" else "") + "(?P<asset>" + alt + ")" + ("(?![a-z0-9])" if lang == "en" else "")
    )
    for lang, alt in ASSET_ALTS.items()
}
CATEGORY_ALL_RE = {
    lang: re.compile(
        ("(?<![a-z0-9])" if lang == "en" else "") + "(?P<category>" + alt + ")" + ("(?![a-z0-9])" if lang == "en" else "")
    )
    for lang, alt in CATEGORY_ALTS.items()
}


def named_surfaces(name: str, lang: str) -> set[str]:
    """All normalized surfaces for one asset/category entry."""
    item = ASSETS[name] if name in ASSETS else CATEGORIES[name]
    values = [item["en"], *item["en_aliases"]] if lang == "en" else [item["zh"], *item["zh_aliases"]]
    return {normalize_text(value) for value in values}
