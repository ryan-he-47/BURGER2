"""Semantic validation rules built on top of the independent analyzer."""

from __future__ import annotations

from typing import Any, List, Optional, Set

from .analyzer import Analysis


def assess_explicitness(analysis: Analysis) -> List[str]:
    """Return error codes for missing/conflicting required fields and bad wording."""
    codes: Set[str] = {issue.code for issue in analysis.issues}
    for name, values in (
        ("size", analysis.size_values),
        ("position", analysis.position_values),
        ("category", analysis.category_values),
    ):
        if not values:
            codes.add("missing_" + name)
        elif len(values) > 1:
            codes.add("conflicting_" + name)
    if len(analysis.asset_values) > 1:
        codes.add("conflicting_asset")
    return sorted(codes)


def validate_semantics(
    analysis: Analysis,
    *,
    expected_size: str,
    expected_position: str,
    expected_category: str,
    expected_asset: Optional[str] = None,
    require_asset: bool = False,
) -> List[str]:
    """Validate clarity and compare the parsed meaning to a target task.

    Asset mention is optional for free rewrites (``require_asset=False``), but
    if mentioned it must agree with the target.  Generated labels require it.
    """
    codes: Set[str] = set(assess_explicitness(analysis))

    if analysis.size_values and analysis.size_values != (expected_size,):
        codes.add("size_mismatch")
    if analysis.position_values and analysis.position_values != (expected_position,):
        codes.add("position_mismatch")
    if analysis.category_values and analysis.category_values != (expected_category,):
        codes.add("category_mismatch")

    if expected_asset is not None:
        assets = analysis.asset_values
        if assets and assets != (expected_asset,):
            codes.add("asset_mismatch")
        if require_asset and not assets:
            codes.add("missing_asset")

    return sorted(codes)


def validate_generated(analysis: Analysis, task: Any) -> List[str]:
    return validate_semantics(
        analysis,
        expected_size=task.size,
        expected_position=task.position,
        expected_category=task.category,
        expected_asset=task.asset,
        require_asset=True,
    )


def validate_rewrite(analysis: Analysis, task: Any) -> List[str]:
    return validate_semantics(
        analysis,
        expected_size=task.size,
        expected_position=task.position,
        expected_category=task.category,
        expected_asset=task.asset,
        require_asset=False,
    )
