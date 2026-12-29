"""Extensible category lexicon.

The twelve built-in categories have natural nouns and Chinese classifiers.
Additional categories can be supplied with ``--category-lexicon`` (a JSON
object) or are kept through a conservative quoted fallback.  The analyzer uses
the same entries, including aliases, independently of the surface templates.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from . import vocab


def _norm_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().split()).casefold()


def safe_display(name: str) -> str:
    """Text that is safe inside either kind of quotation mark."""
    table = str.maketrans(
        {
            '"': "'",
            "“": "'",
            "”": "'",
            "‘": "'",
            "’": "'",
            "\n": " ",
            "\r": " ",
            "\t": " ",
        }
    )
    return " ".join(name.translate(table).split())


def indefinite_article(word: str) -> str:
    first = word.strip()[:1].lower()
    return "an" if first in ("a", "e", "i", "o", "u") else "a"


def _unique_strings(values: Iterable[str]) -> Tuple[str, ...]:
    out: List[str] = []
    seen = set()
    for value in values:
        cleaned = " ".join(unicodedata.normalize("NFKC", str(value)).strip().split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


@dataclass(frozen=True)
class CategoryEntry:
    canonical: str
    en_noun: str
    zh_noun: str
    zh_classifier: str = "个"
    en_article: str = "a"
    en_aliases: Tuple[str, ...] = ()
    zh_aliases: Tuple[str, ...] = ()
    source: str = "custom"  # builtin | custom | fallback


def _builtin_entries() -> List[CategoryEntry]:
    entries: List[CategoryEntry] = []
    for spec in vocab.BUILTIN_CATEGORY_SPECS:
        entries.append(
            CategoryEntry(
                canonical=spec["name"],
                en_noun=spec["en_noun"],
                zh_noun=spec["zh_noun"],
                zh_classifier=spec["zh_classifier"],
                en_article="a",
                en_aliases=tuple(spec["en_aliases"]),
                zh_aliases=tuple(spec["zh_aliases"]),
                source="builtin",
            )
        )
    return entries


def _string_sequence(value: Any, label: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return _unique_strings([value])
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return _unique_strings(value)
    raise ValueError(f"{label} must be a string or a list of strings")


def entries_from_mapping(mapping: Mapping[str, Any]) -> List[CategoryEntry]:
    """Parse the documented --category-lexicon JSON mapping.

    Shape::

        {"dragon": {"en": {"noun": "dragon", "article": "a",
                            "aliases": ["dragons"]},
                    "zh": {"noun": "龙", "classifier": "条",
                           "aliases": ["龙"]}}}
    """
    if not isinstance(mapping, Mapping):
        raise ValueError("category lexicon must be a JSON object keyed by category name")
    builtin_keys = {_norm_key(name) for name in vocab.BUILTIN_CATEGORIES}
    entries: List[CategoryEntry] = []
    seen_keys = set()
    for raw_name, config in mapping.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("category lexicon keys must be non-empty strings")
        name = safe_display(raw_name).strip()
        if not name:
            raise ValueError("category lexicon keys must be non-empty strings")
        key = _norm_key(name)
        if key in builtin_keys:
            raise ValueError(f"category lexicon may not override built-in category {name!r}")
        if key in seen_keys:
            raise ValueError(f"duplicate category lexicon entry {name!r}")
        seen_keys.add(key)
        if config is None:
            config = {}
        if not isinstance(config, Mapping):
            raise ValueError(f"category lexicon entry {name!r} must be an object")
        en_cfg = config.get("en", {})
        zh_cfg = config.get("zh", {})
        if not isinstance(en_cfg, Mapping) or not isinstance(zh_cfg, Mapping):
            raise ValueError(f"category lexicon entry {name!r}: en and zh must be objects")
        en_noun = en_cfg.get("noun", name)
        zh_noun = zh_cfg.get("noun", name)
        if not isinstance(en_noun, str) or not en_noun.strip():
            raise ValueError(f"category lexicon entry {name!r}: invalid English noun")
        if not isinstance(zh_noun, str) or not zh_noun.strip():
            raise ValueError(f"category lexicon entry {name!r}: invalid Chinese noun")
        en_noun = " ".join(en_noun.split())
        zh_noun = " ".join(zh_noun.split())
        article = en_cfg.get("article")
        if article is None:
            article = indefinite_article(en_noun)
        if article not in ("a", "an"):
            raise ValueError(f"category lexicon entry {name!r}: article must be 'a' or 'an'")
        classifier = zh_cfg.get("classifier", "个")
        if not isinstance(classifier, str) or not classifier.strip():
            raise ValueError(f"category lexicon entry {name!r}: invalid Chinese classifier")
        classifier = classifier.strip()
        en_aliases = _unique_strings(
            [name, en_noun]
            + list(_string_sequence(en_cfg.get("aliases"), f"{name}.en.aliases"))
        )
        zh_aliases = _unique_strings(
            [name, zh_noun]
            + list(_string_sequence(zh_cfg.get("aliases"), f"{name}.zh.aliases"))
        )
        entries.append(
            CategoryEntry(
                canonical=name,
                en_noun=en_noun,
                zh_noun=zh_noun,
                zh_classifier=classifier,
                en_article=article,
                en_aliases=en_aliases,
                zh_aliases=zh_aliases,
                source="custom",
            )
        )
    return entries


def load_custom_categories(path: Union[str, Path]) -> List[CategoryEntry]:
    with open(path, "r", encoding="utf-8-sig") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid category lexicon JSON: {exc}") from exc
    if isinstance(payload, Mapping) and "categories" in payload and isinstance(payload["categories"], Mapping):
        payload = payload["categories"]
    return entries_from_mapping(payload)


class CategoryLexicon:
    """An immutable-by-convention collection with alias lookup."""

    def __init__(self, entries: Sequence[CategoryEntry]):
        self._entries: Dict[str, CategoryEntry] = {}
        key_to_canonical: Dict[str, str] = {}
        for entry in entries:
            if entry.canonical in self._entries:
                raise ValueError(f"duplicate category entry {entry.canonical!r}")
            self._entries[entry.canonical] = entry
            surfaces = [entry.canonical, entry.en_noun, entry.zh_noun]
            surfaces.extend(entry.en_aliases)
            surfaces.extend(entry.zh_aliases)
            for surface in surfaces:
                key = _norm_key(surface)
                if not key:
                    continue
                existing = key_to_canonical.get(key)
                if existing is not None and existing != entry.canonical:
                    raise ValueError(
                        f"category alias collision: {surface!r} is used by {existing!r} and {entry.canonical!r}"
                    )
                key_to_canonical[key] = entry.canonical
        self._lookup: Dict[str, str] = key_to_canonical

    @classmethod
    def builtin(cls) -> "CategoryLexicon":
        return cls(_builtin_entries())

    def entries(self) -> Tuple[CategoryEntry, ...]:
        return tuple(self._entries.values())

    def get(self, name: Optional[str]) -> Optional[CategoryEntry]:
        if not isinstance(name, str):
            return None
        canonical = self._lookup.get(_norm_key(name))
        if canonical is None:
            return None
        return self._entries[canonical]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.get(name) is not None

    def with_entries(self, extra: Sequence[CategoryEntry]) -> "CategoryLexicon":
        combined = list(self._entries.values())
        for entry in extra:
            if entry.canonical in self._entries:
                raise ValueError(f"duplicate category entry {entry.canonical!r}")
            combined.append(entry)
        return CategoryLexicon(combined)

    def with_custom(self, mapping: Mapping[str, Any]) -> "CategoryLexicon":
        return self.with_entries(entries_from_mapping(mapping))

    def with_fallbacks(self, categories: Iterable[str]) -> "CategoryLexicon":
        """Add quoted fallback entries for otherwise unknown category names."""
        combined = list(self._entries.values())
        existing = set(self._entries)
        for raw in categories:
            if not isinstance(raw, str) or not raw.strip():
                continue
            if self.get(raw) is not None:
                continue
            canonical = " ".join(unicodedata.normalize("NFKC", raw).strip().split())
            if not canonical or canonical in existing:
                continue
            display = safe_display(canonical) or canonical
            entry = CategoryEntry(
                canonical=canonical,
                en_noun=display,
                zh_noun=display,
                zh_classifier="个",
                en_article=indefinite_article(display),
                en_aliases=_unique_strings([display, canonical]),
                zh_aliases=_unique_strings([display, canonical]),
                source="fallback",
            )
            combined.append(entry)
            existing.add(canonical)
        return CategoryLexicon(combined)

    def entry_or_fallback(self, category: str) -> CategoryEntry:
        entry = self.get(category)
        if entry is not None:
            return entry
        extended = self.with_fallbacks([category])
        resolved = extended.get(category)
        if resolved is None:
            # Should be unreachable for a non-empty category.
            raise KeyError(f"no category entry for {category!r}")
        return resolved


def prepare_lexicon(
    categories: Iterable[str],
    base: Optional[CategoryLexicon] = None,
) -> CategoryLexicon:
    """Extend a lexicon with quoted fallbacks for all custom category names."""
    return (base or CategoryLexicon.builtin()).with_fallbacks(categories)
