"""Deterministic label generation, review hooks, and manifest assembly."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import vocab
from .analyzer import analyze_instruction
from .lexicon import CategoryLexicon
from .records import RejectedRecord, Task
from .styles import pick_family, realize_instruction
from .validator import validate_generated


class GenerationError(RuntimeError):
    """Raised if a generated label fails its independent semantic check."""


LANG_POLICIES = ("coverage", "balanced", "bilingual")


def extend_lexicon_for_tasks(
    tasks: Sequence[Task], lexicon: Optional[CategoryLexicon] = None
) -> CategoryLexicon:
    base = lexicon or CategoryLexicon.builtin()
    return base.with_fallbacks(task.category for task in tasks)


def assign_languages(tasks: Sequence[Task], policy: str = "coverage") -> Dict[str, Tuple[str, ...]]:
    """Map task id -> one or more label languages.

    ``coverage`` (default)
        Every accepted task gets one label, balanced by sorted id (en, zh, en,
        ...).  A singleton is emitted in both languages because one label
        cannot provide the required English and Chinese instructions.
    ``balanced``
        Exactly one label per task; a singleton only gets English.
    ``bilingual``
        Every task gets one English and one Chinese label.
    """
    if policy not in LANG_POLICIES:
        raise ValueError(f"unknown language policy {policy!r}")
    if not tasks:
        return {}
    ordered = sorted(tasks, key=lambda task: (task.id, task.index))
    if policy == "bilingual":
        return {task.id: ("en", "zh") for task in ordered}
    assignments: Dict[str, Tuple[str, ...]] = {}
    for rank, task in enumerate(ordered):
        assignments[task.id] = ("en",) if rank % 2 == 0 else ("zh",)
    if policy == "coverage" and len(ordered) == 1:
        assignments[ordered[0].id] = ("en", "zh")
    return assignments


def _label_payload(
    task: Task,
    *,
    label_id: str,
    text: str,
    lang: str,
    family: str,
    origin: str,
) -> Dict[str, Any]:
    return {
        "id": task.id,
        "label_id": label_id,
        "text": text,
        "lang": lang,
        "size": task.size,
        "position": task.position,
        "asset": task.asset,
        "category": task.category,
        "score_size": bool(task.score_size),
        "score_position": bool(task.score_position),
        "family": family,
        "frame": task.frame,
        "origin": origin,
        "source_id": task.source_id,
    }


def generate_primary_labels(
    tasks: Sequence[Task],
    lexicon: Optional[CategoryLexicon] = None,
    lang_policy: str = "coverage",
) -> List[Dict[str, Any]]:
    """Realize primary labels in input order and validate each independently."""
    lex = extend_lexicon_for_tasks(tasks, lexicon)
    assignments = assign_languages(tasks, lang_policy)
    labels: List[Dict[str, Any]] = []
    seen_label_ids = set()
    for task in tasks:  # input order is preserved for readability
        for lang in assignments[task.id]:
            family = pick_family(task.id, lang)
            text = realize_instruction(task, lang, family, lex)
            analysis = analyze_instruction(text, lang, lex)
            errors = validate_generated(analysis, task)
            if errors:
                raise GenerationError(
                    f"generated label for {task.id!r} ({lang}, {family}) failed semantic validation: "
                    f"{', '.join(errors)}; text={text!r}"
                )
            label_id = f"{task.id}::{lang}::{family}"
            if label_id in seen_label_ids:
                raise GenerationError(f"duplicate label_id {label_id!r}")
            seen_label_ids.add(label_id)
            labels.append(
                _label_payload(
                    task,
                    label_id=label_id,
                    text=text,
                    lang=lang,
                    family=family,
                    origin="generated",
                )
            )
    return labels


def semantic_signature(asset: str, category: str, size: str, position: str) -> str:
    return f"{asset}|{category}|{size}|{position}"


def signature_for_task(task: Task) -> str:
    return semantic_signature(task.asset, task.category, task.size, task.position)


def build_review_rows(
    tasks: Sequence[Task],
    lexicon: CategoryLexicon,
    labels: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """One review row per accepted instance; no filtering is performed.

    The fields under ``review`` and ``low_value_signals`` are reserved hooks.
    Every accepted task is retained with ``auto_filtered: false`` for now.
    """
    by_id: Dict[str, List[str]] = defaultdict(list)
    for label in labels:
        by_id[str(label["id"])].append(str(label["label_id"]))
    counts = Counter(signature_for_task(task) for task in tasks)
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        entry = lexicon.entry_or_fallback(task.category)
        signature = signature_for_task(task)
        unknown = entry.source == "fallback"
        review_row: Dict[str, Any] = {
            "schema_version": vocab.REVIEW_SCHEMA,
            "id": task.id,
            "semantic_signature": signature,
            "semantic_pair": {
                "asset": task.asset,
                "category": task.category,
                "size": task.size,
                "position": task.position,
                "signature": signature,
                "category_lexicon_source": entry.source,
                "category_known": not unknown,
            },
            "label_ids": list(by_id.get(task.id, [])),
            "score_size": bool(task.score_size),
            "score_position": bool(task.score_position),
            "defaulted_fields": list(task.defaulted_fields),
            "low_value_signals": {
                "defaulted_size": not task.score_size,
                "defaulted_position": not task.score_position,
                "unknown_category": unknown,
                "same_signature_count_in_batch": counts[signature],
            },
            "review": {
                "status": "pending_future_review",
                "semantic_pairing": "not_evaluated",
                "low_value_rescreen": "not_evaluated",
                "auto_filtered": False,
                "auto_disposition": "retain",
                "reasons": [],
            },
        }
        rows.append(review_row)
    return rows


def build_rejected_rows(rejected: Sequence[RejectedRecord]) -> List[Dict[str, Any]]:
    return [
        {
            "schema_version": vocab.REJECTED_SCHEMA,
            "id": item.id,
            "status": "excluded",
            "reason": "accepted_false",
            "use_as_positive": False,
            "record": item.raw,
        }
        for item in rejected
    ]


def build_manifest(
    *,
    total_input_records: int,
    tasks: Sequence[Task],
    rejected: Sequence[RejectedRecord],
    labels: Sequence[Mapping[str, Any]],
    primary_label_count: int,
    lexicon: CategoryLexicon,
    lang_policy: str,
    rewrite_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    origins = Counter(str(label.get("origin", "generated")) for label in labels)
    langs = Counter(str(label.get("lang", "")) for label in labels)
    families = Counter(str(label.get("family", "")) for label in labels)
    category_sources = Counter(lexicon.entry_or_fallback(task.category).source for task in tasks)
    manifest: Dict[str, Any] = {
        "schema_version": vocab.MANIFEST_SCHEMA,
        "generator": "armplot-offline",
        "generator_version": vocab.GENERATOR_VERSION,
        "frame": vocab.FRAME,
        "label_schema": vocab.LABEL_SCHEMA,
        "review_schema": vocab.REVIEW_SCHEMA,
        "inputs": {
            "records": total_input_records,
            "accepted": len(tasks),
            "excluded_accepted_false": len(rejected),
        },
        "options": {"lang_policy": lang_policy},
        "outputs": {
            "labels.jsonl": len(labels),
            "review.jsonl": len(tasks),
            "rejected.jsonl": len(rejected),
        },
        "label_counts": {
            "primary": primary_label_count,
            "by_origin": dict(sorted(origins.items())),
            "by_language": dict(sorted(langs.items())),
            "by_family": dict(sorted(families.items())),
        },
        "category_lexicon_sources": dict(sorted(category_sources.items())),
        "rewrites": dict(rewrite_summary) if rewrite_summary is not None else {"requested": False},
    }
    return manifest
