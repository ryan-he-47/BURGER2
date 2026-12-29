"""Audit and reuse externally authored free-form rewrite candidates.

Candidates are never trusted by origin: each is parsed by the independent
analyzer and compared with its target task.  Accepted candidates can be
reused for every accepted task with the same (asset, category, size, position,
language) signature during ``augment`` runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import vocab
from .analyzer import analyze_instruction
from .generator import _label_payload, signature_for_task
from .lexicon import CategoryLexicon
from .records import Task
from .validator import validate_rewrite

REWRITE_POLICIES = ("audit", "augment")


@dataclass
class RewriteOutcome:
    policy: str
    audit_rows: List[Dict[str, Any]] = field(default_factory=list)
    verified_rows: List[Dict[str, Any]] = field(default_factory=list)
    labels_to_append: List[Dict[str, Any]] = field(default_factory=list)


def _text_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _has_control(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def audit_rewrites(
    candidates: Sequence[Any],
    tasks: Sequence[Task],
    lexicon: CategoryLexicon,
    policy: str = "audit",
    primary_labels: Optional[Sequence[Mapping[str, Any]]] = None,
) -> RewriteOutcome:
    if policy not in REWRITE_POLICIES:
        raise ValueError(f"unknown rewrite policy {policy!r}")
    outcome = RewriteOutcome(policy=policy)
    tasks_by_id: Dict[str, Task] = {task.id: task for task in tasks}
    seen_rewrite_ids: Set[str] = set()
    seen_label_keys: Set[Tuple[str, str, str]] = set()
    used_label_ids: Set[str] = set()
    for label in primary_labels or ():
        seen_label_keys.add(
            (str(label["id"]), str(label["lang"]), _text_key(str(label["text"])))
        )
        used_label_ids.add(str(label["label_id"]))

    for index, raw in enumerate(candidates):
        stamp = f"rw-{index + 1:04d}"
        if not isinstance(raw, dict):
            outcome.audit_rows.append(
                {
                    "schema_version": vocab.REWRITE_AUDIT_SCHEMA,
                    "rewrite_id": stamp,
                    "id": None,
                    "lang": None,
                    "text": None,
                    "family": "external_rewrite",
                    "status": "rejected",
                    "error_codes": ["invalid_candidate"],
                    "parsed": None,
                    "semantic_signature": None,
                    "reuse_ids": [],
                    "emitted_label_ids": [],
                    "candidate": raw,
                }
            )
            continue

        errors: List[str] = []
        raw_rewrite_id = raw.get("rewrite_id")
        if raw_rewrite_id is None:
            rewrite_id = stamp
        elif isinstance(raw_rewrite_id, str) and raw_rewrite_id.strip():
            rewrite_id = raw_rewrite_id.strip()
        else:
            rewrite_id = stamp
            errors.append("invalid_rewrite_id")
        if rewrite_id in seen_rewrite_ids:
            errors.append("duplicate_rewrite_id")
        else:
            seen_rewrite_ids.add(rewrite_id)

        raw_family = raw.get("family")
        if raw_family is None:
            family = "external_rewrite"
        elif (
            isinstance(raw_family, str)
            and raw_family.strip()
            and len(raw_family.strip()) <= 80
            and not _has_control(raw_family)
        ):
            family = raw_family.strip()
        else:
            family = "external_rewrite"
            errors.append("invalid_family")

        raw_id = raw.get("id")
        target: Optional[Task] = None
        if isinstance(raw_id, str):
            target = tasks_by_id.get(raw_id.strip())
        if target is None:
            errors.append("unknown_target")

        raw_lang = raw.get("lang")
        lang: Optional[str] = raw_lang if isinstance(raw_lang, str) else None
        if raw_lang not in vocab.SUPPORTED_LANGS:
            errors.append("unsupported_lang")

        raw_text = raw.get("text")
        text: Optional[str] = None
        if isinstance(raw_text, str):
            text = raw_text.strip()
        if not text:
            errors.append("missing_text")

        base_row: Dict[str, Any] = {
            "schema_version": vocab.REWRITE_AUDIT_SCHEMA,
            "rewrite_id": rewrite_id,
            "id": raw_id if isinstance(raw_id, str) else None,
            "lang": lang if lang is not None else None,
            "text": text,
            "family": family,
            "status": "rejected",
            "error_codes": sorted(set(errors)),
            "parsed": None,
            "semantic_signature": None,
            "reuse_ids": [],
            "emitted_label_ids": [],
            "candidate": raw,
        }

        if errors or target is None or lang is None or text is None:
            outcome.audit_rows.append(base_row)
            continue

        analysis = analyze_instruction(text, lang, lexicon)
        semantic_errors = validate_rewrite(analysis, target)
        base_row["parsed"] = analysis.summary()
        if semantic_errors:
            base_row["error_codes"] = semantic_errors
            outcome.audit_rows.append(base_row)
            continue

        semantic_signature = f"{signature_for_task(target)}|{lang}"
        reuse_ids = [
            task.id
            for task in tasks
            if task.asset == target.asset
            and task.category == target.category
            and task.size == target.size
            and task.position == target.position
        ]
        base_row["status"] = "accepted"
        base_row["error_codes"] = []
        base_row["semantic_signature"] = semantic_signature
        base_row["reuse_ids"] = reuse_ids

        outcome.verified_rows.append(
            {
                "schema_version": vocab.REWRITE_VERIFIED_SCHEMA,
                "rewrite_id": rewrite_id,
                "id": target.id,
                "lang": lang,
                "text": text,
                "family": family,
                "semantic_signature": semantic_signature,
                "reuse_ids": reuse_ids,
            }
        )

        if policy == "augment":
            emitted: List[str] = []
            for task_id in reuse_ids:
                task = tasks_by_id[task_id]
                text_key = (task_id, lang, _text_key(text))
                if text_key in seen_label_keys:
                    continue
                label_id = f"{task_id}::{lang}::{family}::rw::{rewrite_id}"
                if label_id in used_label_ids:
                    continue
                label = _label_payload(
                    task,
                    label_id=label_id,
                    text=text,
                    lang=lang,
                    family=family,
                    origin="rewrite",
                )
                label["rewrite_id"] = rewrite_id
                outcome.labels_to_append.append(label)
                seen_label_keys.add(text_key)
                used_label_ids.add(label_id)
                emitted.append(label_id)
            base_row["emitted_label_ids"] = emitted

        outcome.audit_rows.append(base_row)

    return outcome
