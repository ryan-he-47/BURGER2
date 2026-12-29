#!/usr/bin/env python3
"""Offline bilingual label generator for the dual-arm surface drawing task.

Usage:
    python generate.py --input <input.jsonl> --out <output_dir>

Optional flags:
    --lang-policy coverage|balanced|bilingual
    --rewrites <rewrites.jsonl> [--rewrite-policy audit|augment]
    --category-lexicon <categories.json>

Uses only the Python standard library; no network, model, or training calls.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from armplot import vocab
from armplot.generator import (
    LANG_POLICIES,
    assign_languages,
    build_manifest,
    build_rejected_rows,
    build_review_rows,
    extend_lexicon_for_tasks,
    generate_primary_labels,
)
from armplot.io_utils import read_jsonl, write_json, write_jsonl
from armplot.lexicon import CategoryLexicon, load_custom_categories
from armplot.records import parse_records
from armplot.rewrite import REWRITE_POLICIES, RewriteOutcome, audit_rewrites


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "根据输入 JSONL 离线生成双臂曲面绘图的中英文指令标签。"
            "只使用 Python 标准库，不联网、不调用模型。"
        )
    )
    parser.add_argument("--input", required=True, help="输入任务 JSONL（UTF-8）")
    parser.add_argument("--out", required=True, help="输出目录（不存在则创建）")
    parser.add_argument(
        "--lang-policy",
        choices=LANG_POLICIES,
        default="coverage",
        help=(
            "coverage=每条一条并按 id 平衡中英文（单条实例同时给中英文）；"
            "balanced=每条恰好一条；bilingual=每条都出中英文两条"
        ),
    )
    parser.add_argument("--rewrites", default=None, help="可选的自由改写候选 JSONL")
    parser.add_argument(
        "--rewrite-policy",
        choices=REWRITE_POLICIES,
        default="audit",
        help="audit 只审计；augment 把通过独立验证的改写复用到标签中",
    )
    parser.add_argument("--category-lexicon", default=None, help="可选的额外类别词典 JSON")
    return parser


def run_generation(args: argparse.Namespace) -> Dict[str, Any]:
    input_rows = read_jsonl(args.input)
    lexicon = CategoryLexicon.builtin()
    if args.category_lexicon:
        lexicon = lexicon.with_entries(load_custom_categories(args.category_lexicon))

    tasks, rejected = parse_records(input_rows, lexicon)
    lexicon = extend_lexicon_for_tasks(tasks, lexicon)

    primary_labels = generate_primary_labels(tasks, lexicon, args.lang_policy)
    all_labels: List[Dict[str, Any]] = list(primary_labels)

    if args.rewrites:
        candidates = read_jsonl(args.rewrites)
        outcome = audit_rewrites(
            candidates,
            tasks,
            lexicon,
            policy=args.rewrite_policy,
            primary_labels=primary_labels,
        )
    else:
        if args.rewrite_policy == "augment":
            raise ValueError("--rewrite-policy augment requires --rewrites")
        outcome = RewriteOutcome(policy=args.rewrite_policy)

    all_labels.extend(outcome.labels_to_append)
    review_rows = build_review_rows(tasks, lexicon, all_labels)
    rejected_rows = build_rejected_rows(rejected)

    rewrite_summary: Dict[str, Any] = {
        "requested": bool(args.rewrites),
        "policy": outcome.policy,
        "candidates": len(outcome.audit_rows),
        "accepted": len(outcome.verified_rows),
        "rejected": len(outcome.audit_rows) - len(outcome.verified_rows),
        "labels_appended": len(outcome.labels_to_append),
    }
    manifest = build_manifest(
        total_input_records=len(input_rows),
        tasks=tasks,
        rejected=rejected,
        labels=all_labels,
        primary_label_count=len(primary_labels),
        lexicon=lexicon,
        lang_policy=args.lang_policy,
        rewrite_summary=rewrite_summary,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "labels.jsonl", all_labels)
    write_jsonl(out_dir / "review.jsonl", review_rows)
    write_jsonl(out_dir / "rejected.jsonl", rejected_rows)
    write_jsonl(out_dir / "rewrite_audit.jsonl", outcome.audit_rows)
    write_jsonl(out_dir / "verified_rewrites.jsonl", outcome.verified_rows)
    write_json(out_dir / "manifest.json", manifest)

    return {
        "out_dir": str(out_dir),
        "input_records": len(input_rows),
        "accepted": len(tasks),
        "excluded": len(rejected),
        "labels": len(all_labels),
        "primary_labels": len(primary_labels),
        "review_rows": len(review_rows),
        "rewrite_summary": rewrite_summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_generation(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        "Wrote {labels} labels ({primary} primary) for {accepted} accepted tasks; "
        "{excluded} accepted=false records archived; output={out}".format(
            labels=summary["labels"],
            primary=summary["primary_labels"],
            accepted=summary["accepted"],
            excluded=summary["excluded"],
            out=summary["out_dir"],
        )
    )
    rewrites = summary["rewrite_summary"]
    if rewrites.get("requested"):
        print(
            "Rewrites: {accepted}/{candidates} accepted by independent validation; "
            "{labels} label(s) appended.".format(
                accepted=rewrites["accepted"],
                candidates=rewrites["candidates"],
                labels=rewrites["labels_appended"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
