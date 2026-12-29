"""Six independently structured realization families per language.

Family names are the ``family`` field of a label.  Family and variant choices
depend only on the task id, language and family name (never on controller mode
or other runtime state), so a family can be held out as a unit for evaluation.
Each family returns several genuinely different sentence constructions; the
families are not simple synonym swaps of one template.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, List, Tuple

from . import vocab
from .lexicon import CategoryLexicon

FamilyBuilder = Callable[[Any, CategoryLexicon], List[str]]


def _digest_mod(mod: int, *parts: str) -> int:
    payload = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % mod


def pick_family(task_id: str, lang: str) -> str:
    names = FAMILY_NAMES[lang]
    return names[_digest_mod(len(names), "family", lang, task_id)]


def _asset_en(task: Any) -> str:
    return vocab.ASSET_SURFACES[task.asset]["en"][0]


def _asset_zh(task: Any) -> str:
    return vocab.ASSET_SURFACES[task.asset]["zh"][0]


def _en_refs(task: Any) -> Tuple[str, str]:
    asset = _asset_en(task)
    return (f"the marked square on the {asset}", f"the {asset}'s marked square")


def _zh_refs(task: Any) -> Tuple[str, str]:
    asset = _asset_zh(task)
    return (f"{asset}上标出的正方形", f"{asset}上标出的那个正方形")


def _en_np(task: Any, lexicon: CategoryLexicon, with_size: bool) -> str:
    entry = lexicon.entry_or_fallback(task.category)
    if entry.source == "fallback":
        display = entry.en_noun
        if with_size:
            return f'a {task.size} "{display}" motif'
        return f'{entry.en_article} "{display}" motif'
    if with_size:
        # All canonical size adjectives start with a consonant, so "a" is correct.
        return f"a {task.size} {entry.en_noun}"
    return f"{entry.en_article} {entry.en_noun}"


def _zh_np(task: Any, lexicon: CategoryLexicon, with_size: bool) -> str:
    entry = lexicon.entry_or_fallback(task.category)
    size_zh = vocab.SIZE_ZH[task.size]
    if entry.source == "fallback":
        display = entry.zh_noun
        if with_size:
            return f"一个{size_zh}的“{display}”图案"
        return f"一个“{display}”图案"
    if with_size:
        return f"一{entry.zh_classifier}{size_zh}的{entry.zh_noun}"
    return f"一{entry.zh_classifier}{entry.zh_noun}"


# ---------------------------------------------------------------------------
# English families
# ---------------------------------------------------------------------------


def _en_direct(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _en_refs(task)
    np = _en_np(task, lexicon, True)
    pos = task.position
    return [
        f"On {ref0}, draw {np} in the {pos}.",
        f"Draw {np} in the {pos} of {ref1}.",
        f"On {ref1}, draw {np} in the {pos}.",
    ]


def _en_polite(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _en_refs(task)
    np = _en_np(task, lexicon, True)
    pos = task.position
    return [
        f"Could you please draw {np} in the {pos} of {ref0}?",
        f"Would you draw {np} in the {pos} of {ref1}, please?",
        f"Please draw {np} in the {pos} of {ref0}.",
    ]


def _en_position_lead(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _en_refs(task)
    np = _en_np(task, lexicon, True)
    pos = task.position
    return [
        f"In the {pos} of {ref0}, draw {np}.",
        f"In the {pos} area of {ref1}, draw {np}.",
        f"At the {pos} of {ref0}, draw {np}.",
    ]


def _en_size_clause(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _en_refs(task)
    np = _en_np(task, lexicon, False)
    pos = task.position
    size = task.size
    return [
        f"On {ref0}, draw {np} at a {size} size in the {pos}.",
        f"Use a {size} size: draw {np} in the {pos} of {ref1}.",
        f"At a {size} size, draw {np} in the {pos} of {ref0}.",
    ]


def _en_oriented(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _en_refs(task)
    np = _en_np(task, lexicon, True)
    pos = task.position
    return [
        f"Using the upright orientation of {ref0} as the reference, draw {np} in the {pos}.",
        f"Relative to the upright orientation of {ref1}, draw {np} in the {pos}.",
        f"Take the upright orientation of {ref0} as the reference and draw {np} in the {pos}.",
    ]


def _en_task_statement(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _en_refs(task)
    np = _en_np(task, lexicon, True)
    pos = task.position
    return [
        f"The task is to draw {np} in the {pos} of {ref0}.",
        f"For this task, draw {np} in the {pos} of {ref1}.",
        f"Your task is to draw {np} in the {pos} of {ref0}.",
    ]


# ---------------------------------------------------------------------------
# Chinese families
# ---------------------------------------------------------------------------


def _zh_direct(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _zh_refs(task)
    np = _zh_np(task, lexicon, True)
    pos_zh = vocab.POSITION_ZH[task.position]
    return [
        f"在{ref0}里，画{np}，位置在{pos_zh}。",
        f"把{np}画在{ref0}的{pos_zh}。",
        f"在{ref0}内画{np}，画在{pos_zh}。",
    ]


def _zh_polite(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _zh_refs(task)
    np = _zh_np(task, lexicon, True)
    pos_zh = vocab.POSITION_ZH[task.position]
    return [
        f"请你在{ref0}的{pos_zh}画{np}。",
        f"麻烦在{ref0}里画{np}，位置定在{pos_zh}。",
        f"可以请你在{ref1}的{pos_zh}画{np}吗？",
    ]


def _zh_position_lead(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _zh_refs(task)
    np = _zh_np(task, lexicon, True)
    pos_zh = vocab.POSITION_ZH[task.position]
    return [
        f"{ref0}的{pos_zh}，画{np}。",
        f"在{ref1}的{pos_zh}，画{np}。",
    ]


def _zh_size_clause(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _zh_refs(task)
    np = _zh_np(task, lexicon, False)
    pos_zh = vocab.POSITION_ZH[task.position]
    size_zh = vocab.SIZE_ZH[task.size]
    return [
        f"在{ref0}里画{np}，大小选{size_zh}，位置定在{pos_zh}。",
        f"把{np}画在{ref1}的{pos_zh}，大小定为{size_zh}。",
        f"在{ref0}的{pos_zh}画{np}，尺寸取{size_zh}。",
    ]


def _zh_oriented(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _zh_refs(task)
    np = _zh_np(task, lexicon, True)
    pos_zh = vocab.POSITION_ZH[task.position]
    return [
        f"以{ref0}的正向为参照，在{pos_zh}画{np}。",
        f"相对于{ref1}的正向，在{pos_zh}画{np}。",
        f"把{ref1}的正向作为参照，在{pos_zh}画{np}。",
    ]


def _zh_task_statement(task: Any, lexicon: CategoryLexicon) -> List[str]:
    ref0, ref1 = _zh_refs(task)
    np = _zh_np(task, lexicon, True)
    pos_zh = vocab.POSITION_ZH[task.position]
    return [
        f"任务是在{ref0}的{pos_zh}画{np}。",
        f"这次要画{np}，位置是{ref1}的{pos_zh}。",
        f"目标：在{ref0}的{pos_zh}画{np}。",
    ]


EN_FAMILIES: Dict[str, FamilyBuilder] = {
    "en_direct": _en_direct,
    "en_polite": _en_polite,
    "en_position_lead": _en_position_lead,
    "en_size_clause": _en_size_clause,
    "en_oriented": _en_oriented,
    "en_task_statement": _en_task_statement,
}

ZH_FAMILIES: Dict[str, FamilyBuilder] = {
    "zh_direct": _zh_direct,
    "zh_polite": _zh_polite,
    "zh_position_lead": _zh_position_lead,
    "zh_size_clause": _zh_size_clause,
    "zh_oriented": _zh_oriented,
    "zh_task_statement": _zh_task_statement,
}

FAMILY_BUILDERS: Dict[str, FamilyBuilder] = {}
FAMILY_BUILDERS.update(EN_FAMILIES)
FAMILY_BUILDERS.update(ZH_FAMILIES)

FAMILY_NAMES: Dict[str, Tuple[str, ...]] = {
    "en": tuple(EN_FAMILIES),
    "zh": tuple(ZH_FAMILIES),
}

ALL_FAMILIES: Tuple[str, ...] = tuple(FAMILY_BUILDERS)


def variants_for(task: Any, lang: str, family: str, lexicon: CategoryLexicon) -> List[str]:
    if lang not in FAMILY_NAMES or family not in FAMILY_BUILDERS:
        raise ValueError(f"unknown (lang, family): {(lang, family)!r}")
    builder = FAMILY_BUILDERS[family]
    return builder(task, lexicon)


def realize_instruction(task: Any, lang: str, family: str, lexicon: CategoryLexicon) -> str:
    variants = variants_for(task, lang, family, lexicon)
    if not variants:
        raise ValueError(f"family {family!r} produced no variants")
    index = _digest_mod(len(variants), "variant", lang, task.id, family)
    return variants[index]
