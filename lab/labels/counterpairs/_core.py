"""Deterministic bilingual one-slot counterfactual instruction pairs.

Public functions live in :mod:`counterpairs`; this module holds the small,
explicit selection rules.  The rules are intentionally deterministic and do
not use randomness, locale, or network; they read only the in-memory
``scalelex`` catalogue.
"""
from __future__ import annotations

from collections.abc import Mapping

import scalelex as _scalelex

__all__ = ["contrasts", "audit_pair"]

_AXES = ("asset", "category", "position", "size")
_SLOT_ORDER = ("asset", "category", "size", "position")

# Common QuickDraw classes, all present in the required scalelex catalogue.
# The order is the deterministic cycle used for the category counterfactual.
_COMMON_CATEGORY_CYCLE = (
    "star",
    "bird",
    "flower",
    "cloud",
    "sun",
    "tree",
    "house",
    "cat",
    "dog",
    "fish",
    "butterfly",
    "apple",
    "banana",
    "circle",
    "triangle",
    "square",
)

# Mirror through the centre of the 3 x 3 grid (row and column reversed).
_POSITION_MIRROR = {
    "lower left": "upper right",
    "bottom center": "top center",
    "lower right": "upper left",
    "middle left": "middle right",
    "center": "center",
    "middle right": "middle left",
    "upper left": "lower right",
    "top center": "bottom center",
    "upper right": "lower left",
}


def _normalise_name(value: str) -> str:
    return " ".join(str(value).casefold().split())


def _require_target(target: object) -> dict:
    """Validate the four scalelex slots and return a plain, fresh copy."""
    if not isinstance(target, Mapping):
        raise TypeError("target must be a mapping with asset, category, size and position")
    missing = [slot for slot in _SLOT_ORDER if slot not in target]
    if missing:
        raise ValueError("target is missing slot(s): " + ", ".join(missing))
    for slot in _SLOT_ORDER:
        value = target[slot]
        if not isinstance(value, str):
            raise ValueError(f"target[{slot!r}] must be a string")
    if target["asset"] not in _scalelex.ASSETS:
        raise ValueError(f"unknown asset: {target['asset']!r}")
    if target["category"] not in _scalelex.CATEGORIES:
        raise ValueError(f"unknown category: {target['category']!r}")
    if target["size"] not in _scalelex.SIZES:
        raise ValueError(f"unknown size: {target['size']!r}")
    if target["position"] not in _scalelex.POSITIONS:
        raise ValueError(f"unknown position: {target['position']!r}")
    return {slot: target[slot] for slot in _SLOT_ORDER}


def _next_asset(asset: str) -> str:
    """Next differently named asset in scalelex catalogue declaration order.

    Two asset keys may carry the same natural name (``ycb_apple`` and
    ``omni_apple`` are both "apple" / "苹果").  Both the English and Chinese
    natural names must differ, so those two keys can never be paired.
    """
    order = tuple(_scalelex.ASSETS)
    original_en = _normalise_name(_scalelex.ASSETS[asset]["en"])
    original_zh = _normalise_name(_scalelex.ASSETS[asset]["zh"])
    start = order.index(asset)
    for step in range(1, len(order)):
        candidate = order[(start + step) % len(order)]
        if candidate == asset:
            continue
        cand_en = _normalise_name(_scalelex.ASSETS[candidate]["en"])
        cand_zh = _normalise_name(_scalelex.ASSETS[candidate]["zh"])
        if cand_en != original_en and cand_zh != original_zh:
            return candidate
    raise RuntimeError(f"no differently named asset is available for {asset!r}")


def _next_common_category(category: str) -> str:
    """Next common QuickDraw class, cycling the explicit pool above."""
    if category in _COMMON_CATEGORY_CYCLE:
        index = _COMMON_CATEGORY_CYCLE.index(category)
        return _COMMON_CATEGORY_CYCLE[(index + 1) % len(_COMMON_CATEGORY_CYCLE)]
    # Every catalogue class (including less common extras) gets a fixed,
    # common QuickDraw alternative that is guaranteed to differ.
    return _COMMON_CATEGORY_CYCLE[0]


def _mirrored_position(position: str) -> str:
    """Prefer the central mirror; for center use the first other grid slot."""
    mirror = _POSITION_MIRROR.get(position)
    if mirror is not None and mirror != position:
        return mirror
    for candidate in _scalelex.POSITIONS:
        if candidate != position:
            return candidate
    raise RuntimeError(f"no alternative position is available for {position!r}")


def _far_size(size: str) -> str:
    """Prefer the farthest size on the ordered scale.

    The three-level scale is ``small < medium < large``.  For the middle
    value both ends are equally distant; the tie is resolved toward the
    larger endpoint (``medium -> large``).
    """
    order = tuple(_scalelex.SIZES)
    original_index = order.index(size)
    candidates = [candidate for candidate in order if candidate != size]
    if not candidates:
        raise RuntimeError(f"no alternative size is available for {size!r}")
    return max(
        candidates,
        key=lambda candidate: (
            abs(order.index(candidate) - original_index),
            order.index(candidate),
        ),
    )


def _alternatives(base: dict) -> dict[str, str]:
    return {
        "asset": _next_asset(base["asset"]),
        "category": _next_common_category(base["category"]),
        "position": _mirrored_position(base["position"]),
        "size": _far_size(base["size"]),
    }


def contrasts(target: Mapping) -> list[dict]:
    """Return the four one-slot counterfactual targets with en/zh instructions.

    Each returned item has ``axis``, a changed four-slot ``target`` (exactly
    that one slot differs), and natural English and Chinese instructions
    produced by ``scalelex.canonical`` for that changed target.  The input
    mapping is never mutated.  Items are ordered asset, category, position,
    size.
    """
    base = _require_target(target)
    alternatives = _alternatives(base)
    rows: list[dict] = []
    for axis in _AXES:
        changed = dict(base)
        changed[axis] = alternatives[axis]
        if changed[axis] == base[axis]:  # defensive: the contract is exactly one change
            raise RuntimeError(f"counterfactual did not change axis {axis!r}")
        rows.append(
            {
                "axis": axis,
                "target": changed,
                "en": _scalelex.canonical("en", changed),
                "zh": _scalelex.canonical("zh", changed),
            }
        )
    return rows


def audit_pair(text: str, lang: str, target: Mapping) -> dict:
    """Check one original sentence against the original and four wrong targets.

    ``accepted`` is ``scalelex.validate(text, lang, target) == []``.
    ``false_accept_axes`` lists, in contrasts order, the axes whose changed
    target still accepts the original text.  It is computed for every call,
    independent of whether the original target accepts the sentence.
    """
    base = _require_target(target)
    rows = contrasts(base)
    accepted = _scalelex.validate(text, lang, base) == []
    false_accept_axes = [
        row["axis"]
        for row in rows
        if _scalelex.validate(text, lang, row["target"]) == []
    ]
    return {
        "accepted": accepted,
        "false_accept_axes": false_accept_axes,
    }
