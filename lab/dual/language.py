"""Bind real accepted episodes to audited phrases; keep motion controls separate."""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"output/dual"
HOME = ROOT/"lab/labels/offline"
sys.path.insert(0, str(HOME))
from armplot.analyzer import analyze_instruction
from armplot.intent import check_intent
from armplot.generator import build_review_rows, build_rejected_rows, _label_payload
from armplot.lexicon import CategoryLexicon
from armplot.records import parse_records
from armplot.styles import variants_for, FAMILY_NAMES
from armplot.validator import validate_generated
from armplot.io_utils import read_jsonl, write_jsonl, write_json

SLOTS = ("asset", "category", "size", "position")
BAD = re.compile(r"\b(?:keeping|rotate|reorient|turn|degrees?|force|stroke|roll|clockwise|mm|arm)\b|摆正|旋转|翻转|度角|牛顿|笔顺|毫米|左手|右手", re.I)
LEX = CategoryLexicon.builtin()


def signature(r):
    return tuple(r[k] for k in SLOTS)


def audit(text, lang, target):
    errors = validate_generated(analyze_instruction(text,lang,LEX),target)
    errors += check_intent(text,lang)
    if BAD.search(text) or re.search(r"with .+ upright,", text, re.I):
        errors.append("extra_motion")
    if not re.search("square|box|frame|框|方形|方格|方块", text,re.I):
        errors.append("missing_frame")
    return errors


def normalized(text):
    return re.sub(r"[\s.,?!。，！？、]+","",unicodedata.normalize("NFKC", text).casefold())


def make_label(t, lang, family, text, origin, ordinal=0):
    return _label_payload(t, label_id=f"{t.id}::{lang}::{family}::{ordinal}", text=text,
                          lang=lang, family=family, origin=origin)


def assemble(out=OUT, free=None):
    dest = out/"language"
    dest.mkdir(exist_ok=True,parents=True)
    raw = read_jsonl(out/"tasks.jsonl")
    tasks, rejected = parse_records(raw, LEX)
    metadata = {r["id"]:r for r in raw}
    cores = {signature(metadata[t.id]): t for t in tasks if metadata[t.id]["mode"] == "track"}
    # The mode and source id are forbidden as selectors, even indirectly via a hashed episode id.
    labels, excluded, tests, rewrites = [], [], [], []
    for t in tasks:
        for lang in ("en", "zh"):
            for family in FAMILY_NAMES[lang]:
                choices = variants_for(t,lang,family,LEX)
                # Prefer expressions equally applicable to hold, present and tracking.
                ordered = list(range(len(choices)))
                if family.endswith("oriented"):
                    ordered.reverse()
                for k in ordered:
                    text = choices[k]
                    problems = audit(text, lang, t)
                    if problems:
                        excluded.append(dict(id=t.id,text=text,problems=problems))
                        continue
                    labels.append(make_label(t,lang,family,text,"generated"))
                    break
                else:
                    raise ValueError((family, t.id, excluded[-1]))
    # Natural candidates are always archived, including all failures. No test probes enter training.
    sources = [free] if free else [HOME/"data/real_paraphrases.jsonl", HOME/"data/explicit_draw.jsonl"]
    for source in sources:
        if not source.exists():
            continue
        for i,r in enumerate(read_jsonl(source)):
            t = cores.get(signature(r))
            errors = audit(r["text"],r["lang"],t) if t else ["no_match"]
            duplicate = any(normalized(r["text"])==normalized(u["text"]) for u in tests)
            if duplicate:
                errors.append("duplicate")
            rewrites.append(dict(**r, source=source.stem, id=t.id if t else None, problems=errors,
                                 status="quarantine" if errors else "passed_rules"))
            if not errors:
                # These form a separate paraphrase evaluation pool.
                tests.append(make_label(t,r["lang"],"free_"+r["lang"],r["text"],"model_paraphrase",len(tests)))
    meanings, variants = {}, defaultdict(set)
    for item in labels+tests:
        key = (item["lang"],normalized(item["text"]))
        sig = signature(item)
        if meanings.setdefault(key,sig) != sig:
            raise ValueError(("ambiguous",key))
        assert signature(metadata[item["id"]]) == sig
        if item["origin"]=="generated":
            variants[sig,item["family"]].add(item["text"])
    assert all(len(v)==1 for v in variants.values())
    # Mismatches are constructed from a valid label with just one slot flipped.
    errors = []
    counts = Counter()
    for l in labels:
        if not l["family"].endswith("direct") or metadata[l["id"]]["mode"]!="track":
            continue
        t = cores[signature(l)]
        contrast = dict(asset="bottle" if t.asset!="bottle" else "ycb_apple",
                        category="fish" if t.category!="fish" else "smiley face",
                        position="upper right" if t.position!="upper right" else "lower left",
                        size="small" if t.size!="small" else "large")
        for slot,value in contrast.items():
            wrong = replace(t,**{slot:value})
            issues = audit(l["text"],l["lang"],wrong)
            if not issues:
                errors.append([t.id,slot,l["lang"]])
            counts[slot]+=1
    assert not errors, errors[:3]
    assert len(labels) == len(tasks)*sum(len(v) for v in FAMILY_NAMES.values())
    # The main policy distribution uses one controller; alternative controls get identical phrases.
    main = [l for l in labels if metadata[l["id"]]["mode"]=="track"]
    held = [l for l in labels if metadata[l["id"]]["mode"]!="track"]
    write_jsonl(dest/"labels.jsonl", main)
    write_jsonl(dest/"controls.jsonl", held)
    write_jsonl(dest/"paraphrases.jsonl",tests)
    write_jsonl(dest/"paraphrase_checks.jsonl",rewrites)
    write_jsonl(dest/"excluded_phrasing.jsonl",excluded)
    write_jsonl(dest/"rejected.jsonl",build_rejected_rows(rejected))
    review = build_review_rows(tasks, LEX, labels)
    for row in review:
        row["human_review_status"] = "pending"
        row["pair_review"] = {"plausibility":None, "utility":None, "decision":None, "reason_codes":[]}
    write_jsonl(dest/"review.jsonl",review)
    challenge = []
    if free is None:
        for r in read_jsonl(HOME/"data/action_contrasts.jsonl"):
            t = cores.get(signature(r))
            if t is None:
                continue
            reasons = audit(r["text"],r["lang"],t)
            challenge.append(dict(**r, observed_valid=not reasons, errors=reasons,
                                  correct=r["valid"]==bool(not reasons)))
    write_jsonl(dest/"action_checks.jsonl",challenge)
    summary = dict(episodes=len(raw),accepted=len(tasks),rejected=len(rejected),
                   primary=len({l["id"] for l in main}), distinct_meanings=len(cores),
                   primary_labels=len(main),control_labels=len(held),
                   unique_strings=len({(l["lang"],l["text"]) for l in main}),
                   families=FAMILY_NAMES, consistent_across_modes=True,slot_mismatches_detected=dict(counts),
                   conflicts=len(errors),free_proposed=len(rewrites),free_pass_rules=len(tests),
                   free_quarantined=len(rewrites)-len(tests), filtered_variants=len(excluded),
                   action_contrasts=len(challenge), correct_contrasts=sum(d["correct"] for d in challenge),
                   sources={f.stem:dict(total=sum(r["source"]==f.stem for r in rewrites),
                         passed=sum(r["source"]==f.stem and not r["problems"] for r in rewrites))
                         for f in sources if f.exists()})
    write_json(dest/"stats.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="families"},ensure_ascii=False))


if __name__ == "__main__":
    assemble()
