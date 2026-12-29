"""Input contract parsing and normalization.

``mode`` is deliberately never stored on :class:`Task`: controller policy must
not reach any text realizer.  It is not copied into labels either.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import vocab
from .lexicon import CategoryLexicon


class InputError(ValueError):
    """Raised when an accepted record violates the task contract."""


@dataclass(frozen=True)
class Task:
    index: int
    id: str
    asset: str
    category: str
    size: str
    position: str
    score_size: bool
    score_position: bool
    frame: str
    source_id: Any = None

    @property
    def defaulted_fields(self) -> Tuple[str, ...]:
        fields: List[str] = []
        if not self.score_size:
            fields.append("size")
        if not self.score_position:
            fields.append("position")
        return tuple(fields)


@dataclass(frozen=True)
class RejectedRecord:
    index: int
    id: str
    raw: Dict[str, Any]


def _clean_id(raw: Any, row_no: int) -> str:
    if not isinstance(raw, str):
        raise InputError(f"row {row_no}: id must be a string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise InputError(f"row {row_no}: id contains control characters")
    value = raw.strip()
    if not value:
        raise InputError(f"row {row_no}: id must not be empty")
    return value


def clean_category(raw: Any, row_no: int) -> str:
    if not isinstance(raw, str):
        raise InputError(f"row {row_no}: category must be a string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise InputError(f"row {row_no}: category contains control characters")
    value = " ".join(unicodedata.normalize("NFKC", raw).strip().split())
    if not value:
        raise InputError(f"row {row_no}: category must not be empty")
    if len(value) > 80:
        raise InputError(f"row {row_no}: category is longer than 80 characters")
    return value


def _parse_dimension(
    raw: Dict[str, Any],
    key: str,
    options: Tuple[str, ...],
    default: str,
    row_no: int,
    positional: bool = False,
) -> Tuple[str, bool]:
    value = raw.get(key)
    if value is None:
        return default, False
    if not isinstance(value, str):
        raise InputError(f"row {row_no}: {key} must be a string when present")
    cleaned = value.strip().lower()
    if not cleaned:
        return default, False
    if positional:
        cleaned = cleaned.replace("_", " ").replace("-", " ")
    cleaned = " ".join(cleaned.split())
    if cleaned not in options:
        raise InputError(
            f"row {row_no}: unsupported {key} {value!r}; expected one of {', '.join(options)}"
        )
    return cleaned, True


def parse_records(
    rows: Sequence[Any],
    lexicon: Optional[CategoryLexicon] = None,
) -> Tuple[List[Task], List[RejectedRecord]]:
    """Validate rows, split accepted=false records aside, and normalize tasks.

    Records with ``accepted`` false are archived without interpreting their
    remaining fields and can never become labels.  Missing / null / blank size
    and position are filled with the canonical defaults and receive a false
    score flag; the later realizer still states both values explicitly.
    """
    lex = lexicon or CategoryLexicon.builtin()
    tasks: List[Task] = []
    rejected: List[RejectedRecord] = []
    seen_ids: Dict[str, int] = {}

    for row_index, raw in enumerate(rows):
        row_no = row_index + 1
        if not isinstance(raw, dict):
            raise InputError(f"row {row_no}: each JSONL record must be an object")
        task_id = _clean_id(raw.get("id"), row_no)
        if task_id in seen_ids:
            raise InputError(
                f"row {row_no}: duplicate id {task_id!r} (first seen at row {seen_ids[task_id]})"
            )
        seen_ids[task_id] = row_no

        accepted_value = raw.get("accepted", True)
        if not isinstance(accepted_value, bool):
            raise InputError(f"row {row_no}: accepted must be a JSON boolean")
        if not accepted_value:
            rejected.append(RejectedRecord(index=row_index, id=task_id, raw=dict(raw)))
            continue

        asset_raw = raw.get("asset")
        if not isinstance(asset_raw, str) or not asset_raw.strip():
            raise InputError(f"row {row_no}: asset must be a non-empty string")
        asset = asset_raw.strip().lower()
        if asset not in vocab.ASSETS:
            raise InputError(
                f"row {row_no}: unsupported asset {asset_raw!r}; expected one of {', '.join(vocab.ASSETS)}"
            )

        frame = raw.get("frame", vocab.FRAME)
        if frame != vocab.FRAME:
            raise InputError(
                f"row {row_no}: unsupported frame {frame!r}; this subsystem implements only {vocab.FRAME!r}"
            )

        category_cleaned = clean_category(raw.get("category"), row_no)
        entry = lex.get(category_cleaned)
        category = entry.canonical if entry is not None else category_cleaned

        size, score_size = _parse_dimension(
            raw, "size", vocab.SIZES, vocab.DEFAULT_SIZE, row_no, positional=False
        )
        position, score_position = _parse_dimension(
            raw, "position", vocab.POSITIONS, vocab.DEFAULT_POSITION, row_no, positional=True
        )

        tasks.append(
            Task(
                index=row_index,
                id=task_id,
                asset=asset,
                category=category,
                size=size,
                position=position,
                score_size=score_size,
                score_position=score_position,
                frame=vocab.FRAME,
                source_id=raw.get("source_id"),
            )
        )

    return tasks, rejected
