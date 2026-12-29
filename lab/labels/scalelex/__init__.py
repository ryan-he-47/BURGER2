"""scalelex: role-aware scale-lexicon instruction checking.

Public API
----------
validate(text, lang, target) -> list[str]
    Return an empty list only when the candidate is an affirmative drawing
    instruction that names the target asset and pattern in the correct roles,
    the marked-square frame, the right size and one of the nine positions,
    without extra colour/tool/material/style/count/rotation constraints.
canonical(lang, target) -> str
    Conservative fallback instruction for any valid catalogue target.
"""
from ._catalog import ASSETS, CATALOG, CATEGORIES, POSITIONS, SIZES
from ._validator import canonical, validate

__all__ = [
    "validate",
    "canonical",
    "CATALOG",
    "ASSETS",
    "CATEGORIES",
    "SIZES",
    "POSITIONS",
]
