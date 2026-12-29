"""UTF-8 JSON / JSONL helpers using only the standard library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, List, Union


class DataFileError(ValueError):
    """Raised for malformed input files or unreadable JSONL."""


def read_jsonl(path: Union[str, Path]) -> List[Any]:
    """Read a UTF-8 (optionally BOM-prefixed) JSONL file.

    Blank / whitespace-only lines are ignored.  Malformed JSON is reported
    with its 1-based physical line number and never silently skipped.
    """
    records: List[Any] = []
    source = Path(path)
    try:
        handle = open(source, "r", encoding="utf-8-sig", newline=None)
    except OSError as exc:
        raise DataFileError(f"cannot open {source}: {exc}") from exc
    with handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataFileError(
                    f"{source}:{line_no}: invalid JSON: {exc.msg} (column {exc.colno})"
                ) from exc
    return records


def write_jsonl(path: Union[str, Path], rows: Iterable[Any]) -> None:
    """Write compact UTF-8 JSONL with one record per line and LF endings."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            )
            handle.write("\n")


def write_json(path: Union[str, Path], payload: Any) -> None:
    """Write a pretty, deterministic UTF-8 JSON document (no timestamps)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=False)
        )
        handle.write("\n")
