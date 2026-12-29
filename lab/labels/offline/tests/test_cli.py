"""End-to-end CLI tests: UTF-8 JSONL outputs, policies, rewrites, and exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from armplot import vocab
from armplot.analyzer import analyze_instruction
from armplot.generator import extend_lexicon_for_tasks
from armplot.io_utils import read_jsonl, write_json, write_jsonl
from armplot.lexicon import CategoryLexicon, load_custom_categories
from armplot.records import parse_records
from armplot.validator import validate_generated, validate_rewrite

DATA = ROOT / "data"
REQUIRED_KEYS = {
    "id",
    "text",
    "lang",
    "size",
    "position",
    "asset",
    "category",
    "score_size",
    "score_position",
    "family",
}
FILES_ALWAYS_WRITTEN = (
    "labels.jsonl",
    "review.jsonl",
    "rejected.jsonl",
    "rewrite_audit.jsonl",
    "verified_rewrites.jsonl",
    "manifest.json",
)


def run_cli(*args):
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(ROOT / "generate.py"), *[str(arg) for arg in args]],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def load_tasks(path):
    base = CategoryLexicon.builtin()
    rows = read_jsonl(path)
    tasks, rejected = parse_records(rows, base)
    return tasks, rejected, extend_lexicon_for_tasks(tasks, base)


class CliTests(unittest.TestCase):
    def assert_label_shape(self, label):
        self.assertTrue(REQUIRED_KEYS.issubset(label), label.keys())
        self.assertIn(label["lang"], vocab.SUPPORTED_LANGS)
        self.assertIn(label["size"], vocab.SIZES)
        self.assertIn(label["position"], vocab.POSITIONS)
        self.assertIn(label["asset"], vocab.ASSETS)
        self.assertIsInstance(label["score_size"], bool)
        self.assertIsInstance(label["score_position"], bool)
        self.assertEqual(label["frame"], vocab.FRAME)

    def test_sample_cli_outputs_contract_and_balanced_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "结果"
            result = run_cli("--input", DATA / "sample_input.jsonl", "--out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Wrote 2 labels", result.stdout)
            for name in FILES_ALWAYS_WRITTEN:
                self.assertTrue((out / name).is_file(), name)
            labels = read_jsonl(out / "labels.jsonl")
            reviews = read_jsonl(out / "review.jsonl")
            rejected = read_jsonl(out / "rejected.jsonl")
            self.assertEqual(len(labels), 2)
            self.assertEqual(len(reviews), 2)
            self.assertEqual(rejected, [])
            self.assertEqual({label["lang"] for label in labels}, {"en", "zh"})
            self.assertEqual({label["id"] for label in labels}, {"e001", "e002"})
            self.assertEqual(len({label["label_id"] for label in labels}), 2)
            self.assertEqual(read_jsonl(out / "rewrite_audit.jsonl"), [])
            self.assertEqual(read_jsonl(out / "verified_rewrites.jsonl"), [])

            tasks, _, lex = load_tasks(DATA / "sample_input.jsonl")
            by_id = {task.id: task for task in tasks}
            for label in labels:
                self.assert_label_shape(label)
                self.assertEqual(label["origin"], "generated")
                analysis = analyze_instruction(label["text"], label["lang"], lex)
                self.assertEqual(validate_generated(analysis, by_id[label["id"]]), [])
                self.assertTrue(
                    set(REQUIRED_KEYS).issubset(label)
                )
            for review in reviews:
                self.assertEqual(review["schema_version"], vocab.REVIEW_SCHEMA)
                self.assertEqual(review["review"]["status"], "pending_future_review")
                self.assertIs(review["review"]["auto_filtered"], False)
                self.assertEqual(review["review"]["auto_disposition"], "retain")
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], vocab.MANIFEST_SCHEMA)
            self.assertEqual(manifest["frame"], vocab.FRAME)
            self.assertEqual(manifest["inputs"], {"records": 2, "accepted": 2, "excluded_accepted_false": 0})
            self.assertEqual(manifest["outputs"]["labels.jsonl"], 2)
            self.assertEqual(manifest["label_counts"]["primary"], 2)
            self.assertIs(manifest["rewrites"]["requested"], False)
            self.assertEqual(manifest["label_counts"]["by_language"], {"en": 1, "zh": 1})

    def test_demo_cli_defaults_fallback_and_accepted_false_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli("--input", DATA / "demo_input.jsonl", "--out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            labels = read_jsonl(out / "labels.jsonl")
            reviews = read_jsonl(out / "review.jsonl")
            rejected = read_jsonl(out / "rejected.jsonl")
            self.assertEqual(len(labels), 7)
            self.assertEqual(len(reviews), 7)
            self.assertEqual([row["id"] for row in rejected], ["d006"])
            self.assertEqual(rejected[0]["reason"], "accepted_false")
            self.assertIs(rejected[0]["use_as_positive"], False)
            self.assertIs(rejected[0]["record"]["accepted"], False)
            ids = [label["id"] for label in labels]
            self.assertNotIn("d006", ids)
            self.assertEqual(Counter(label["lang"] for label in labels), {"en": 4, "zh": 3})
            by_id = {label["id"]: label for label in labels}
            d004 = by_id["d004"]
            self.assertEqual(d004["size"], "medium")
            self.assertIs(d004["score_size"], False)
            self.assertIs(d004["score_position"], True)
            if d004["lang"] == "en":
                self.assertIn("medium", d004["text"])
                self.assertIn("top center", d004["text"])
            else:
                self.assertIn("中号", d004["text"])
                self.assertIn("顶部中央", d004["text"])
            d005 = by_id["d005"]
            self.assertEqual(d005["position"], "center")
            self.assertIs(d005["score_size"], True)
            self.assertIs(d005["score_position"], False)
            if d005["lang"] == "en":
                self.assertIn("large", d005["text"])
                self.assertIn("center", d005["text"])
            else:
                self.assertIn("大号", d005["text"])
                self.assertIn("正中央", d005["text"])
            d007 = by_id["d007"]
            self.assertEqual(d007["category"], "dragon")
            self.assertIn("dragon", d007["text"])
            review_by_id = {row["id"]: row for row in reviews}
            self.assertEqual(review_by_id["d004"]["defaulted_fields"], ["size"])
            self.assertTrue(review_by_id["d004"]["low_value_signals"]["defaulted_size"])
            self.assertFalse(review_by_id["d004"]["low_value_signals"]["defaulted_position"])
            self.assertEqual(review_by_id["d005"]["defaulted_fields"], ["position"])
            self.assertFalse(review_by_id["d007"]["semantic_pair"]["category_known"])
            self.assertEqual(review_by_id["d007"]["semantic_pair"]["category_lexicon_source"], "fallback")
            for review in reviews:
                self.assertIs(review["review"]["auto_filtered"], False)

            tasks, _, lex = load_tasks(DATA / "demo_input.jsonl")
            by_task = {task.id: task for task in tasks}
            for label in labels:
                self.assert_label_shape(label)
                analysis = analyze_instruction(label["text"], label["lang"], lex)
                self.assertEqual(validate_generated(analysis, by_task[label["id"]]), [], label["text"])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["inputs"], {"records": 8, "accepted": 7, "excluded_accepted_false": 1})
            self.assertEqual(manifest["label_counts"]["by_language"], {"en": 4, "zh": 3})
            self.assertEqual(manifest["category_lexicon_sources"], {"builtin": 6, "fallback": 1})

    def test_controller_mode_does_not_influence_labels_and_never_appears_in_text(self):
        base_rows = read_jsonl(DATA / "sample_input.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows_a = [dict(row) for row in base_rows]
            rows_b = [dict(row) for row in base_rows]
            for index, row in enumerate(rows_a):
                row["mode"] = "alpha_policy"
                rows_b[index]["mode"] = "控制器策略-β-track-42"
            write_jsonl(tmp_path / "a.jsonl", rows_a)
            write_jsonl(tmp_path / "b.jsonl", rows_b)
            result_a = run_cli("--input", tmp_path / "a.jsonl", "--out", tmp_path / "a_out")
            result_b = run_cli("--input", tmp_path / "b.jsonl", "--out", tmp_path / "b_out")
            self.assertEqual(result_a.returncode, 0, result_a.stderr)
            self.assertEqual(result_b.returncode, 0, result_b.stderr)
            labels_a = read_jsonl(tmp_path / "a_out" / "labels.jsonl")
            labels_b = read_jsonl(tmp_path / "b_out" / "labels.jsonl")
            self.assertEqual(labels_a, labels_b)
            self.assertEqual(
                read_jsonl(tmp_path / "a_out" / "review.jsonl"),
                read_jsonl(tmp_path / "b_out" / "review.jsonl"),
            )
            manifest_a = json.loads((tmp_path / "a_out" / "manifest.json").read_text(encoding="utf-8"))
            manifest_b = json.loads((tmp_path / "b_out" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_a, manifest_b)
            for label in labels_a:
                lowered = label["text"].casefold()
                self.assertNotIn("track", lowered)
                self.assertNotIn("mode", lowered)
                self.assertNotIn("policy", lowered)
                self.assertNotIn("alpha", lowered)
                self.assertNotIn("控制器", label["text"])

    def test_bilingual_policy_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = run_cli(
                "--input", DATA / "sample_input.jsonl", "--out", out, "--lang-policy", "bilingual"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            labels = read_jsonl(out / "labels.jsonl")
            self.assertEqual(len(labels), 4)
            for task_id in ("e001", "e002"):
                mine = [label for label in labels if label["id"] == task_id]
                self.assertEqual([label["lang"] for label in mine], ["en", "zh"])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["options"]["lang_policy"], "bilingual")
            self.assertEqual(manifest["label_counts"]["primary"], 4)

    def test_rewrites_are_audited_then_verified_ones_can_augment_and_reuse(self):
        valid_ids = {
            "rw_e001_en_01",
            "rw_e001_en_02",
            "rw_e001_zh_01",
            "rw_e001_zh_02",
            "rw_e002_en_01",
            "rw_e002_zh_01",
            "rw_e002_en_02",
            "rw_e002_zh_02",
        }
        expected_bad_codes = {
            "rw_bad_size_en": {"size_mismatch", "vague_position"},
            "rw_bad_category_zh": {"category_mismatch"},
            "rw_bad_tool_zh": {"forbidden_tool_or_material"},
            "rw_bad_color_en": {"forbidden_color", "forbidden_tool_or_material"},
            "rw_bad_negation_en": {"negation"},
            "rw_bad_size_zh": {"size_mismatch"},
        }
        tasks, _, lex = load_tasks(DATA / "sample_input.jsonl")
        by_task = {task.id: task for task in tasks}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audit_out = tmp_path / "audit_out"
            audit_result = run_cli(
                "--input", DATA / "sample_input.jsonl",
                "--out", audit_out,
                "--rewrites", DATA / "free_rewrites.jsonl",
            )
            self.assertEqual(audit_result.returncode, 0, audit_result.stderr)
            audit_rows = read_jsonl(audit_out / "rewrite_audit.jsonl")
            verified_rows = read_jsonl(audit_out / "verified_rewrites.jsonl")
            labels_audit = read_jsonl(audit_out / "labels.jsonl")
            self.assertEqual(len(audit_rows), 14)
            self.assertEqual(len(verified_rows), 8)
            self.assertEqual(len(labels_audit), 2)
            self.assertEqual({label["origin"] for label in labels_audit}, {"generated"})
            audit_by_id = {row["rewrite_id"]: row for row in audit_rows}
            self.assertEqual({key for key, row in audit_by_id.items() if row["status"] == "accepted"}, valid_ids)
            self.assertEqual({row["rewrite_id"] for row in verified_rows}, valid_ids)
            for key in valid_ids:
                row = audit_by_id[key]
                self.assertEqual(row["error_codes"], [], key)
                self.assertEqual(row["reuse_ids"], [row["id"]], key)
                self.assertEqual(len(row["parsed"]["size"]), 1, key)
                self.assertEqual(len(row["parsed"]["position"]), 1, key)
            for key, expected_codes in expected_bad_codes.items():
                row = audit_by_id[key]
                self.assertEqual(row["status"], "rejected", key)
                self.assertTrue(set(expected_codes).issubset(set(row["error_codes"])), (key, row["error_codes"]))
                self.assertEqual(row["reuse_ids"], [], key)
            manifest_audit = json.loads((audit_out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_audit["rewrites"]["accepted"], 8)
            self.assertEqual(manifest_audit["rewrites"]["rejected"], 6)
            self.assertEqual(manifest_audit["rewrites"]["labels_appended"], 0)
            self.assertEqual(manifest_audit["rewrites"]["policy"], "audit")

            augment_out = tmp_path / "augment_out"
            augment_result = run_cli(
                "--input", DATA / "sample_input.jsonl",
                "--out", augment_out,
                "--rewrites", DATA / "free_rewrites.jsonl",
                "--rewrite-policy", "augment",
            )
            self.assertEqual(augment_result.returncode, 0, augment_result.stderr)
            labels_aug = read_jsonl(augment_out / "labels.jsonl")
            audit_aug = {row["rewrite_id"]: row for row in read_jsonl(augment_out / "rewrite_audit.jsonl")}
            self.assertEqual(len(labels_aug), 10)
            self.assertEqual(Counter(label["origin"] for label in labels_aug), {"generated": 2, "rewrite": 8})
            self.assertEqual(len({label["label_id"] for label in labels_aug}), 10)
            rewrite_labels = [label for label in labels_aug if label["origin"] == "rewrite"]
            self.assertEqual({label["rewrite_id"] for label in rewrite_labels}, valid_ids)
            for label in rewrite_labels:
                self.assert_label_shape(label)
                self.assertTrue(label["score_size"])
                self.assertTrue(label["score_position"])
                self.assertEqual(label["family"][:5], "free_")
                self.assertFalse(label["rewrite_id"].startswith("rw_bad"))
                analysis = analyze_instruction(label["text"], label["lang"], lex)
                self.assertEqual(validate_rewrite(analysis, by_task[label["id"]]), [], label["text"])
                self.assertTrue(audit_aug[label["rewrite_id"]]["emitted_label_ids"])
            manifest_aug = json.loads((augment_out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_aug["label_counts"]["primary"], 2)
            self.assertEqual(manifest_aug["label_counts"]["by_origin"], {"generated": 2, "rewrite": 8})
            self.assertEqual(manifest_aug["rewrites"]["policy"], "augment")
            self.assertEqual(manifest_aug["rewrites"]["labels_appended"], 8)

    def test_verified_rewrite_is_reused_for_same_semantic_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = [
                {"id": "r101", "asset": "bottle", "category": "cat", "size": "small", "position": "lower right", "mode": "track", "frame": vocab.FRAME, "accepted": True, "source_id": "s1"},
                {"id": "r102", "asset": "bottle", "category": "cat", "size": "small", "position": "lower right", "mode": "follow", "frame": vocab.FRAME, "accepted": True, "source_id": "s2"},
                {"id": "r103", "asset": "bottle", "category": "cat", "size": "large", "position": "lower right", "mode": "track", "frame": vocab.FRAME, "accepted": True, "source_id": "s3"},
            ]
            candidate_text = "Please put a small cat down in the lower-right corner of the bottle's marked square."
            candidates = [
                {"rewrite_id": "reuse_1", "id": "r101", "lang": "en", "text": candidate_text, "family": "reuse_probe"}
            ]
            write_jsonl(tmp_path / "input.jsonl", rows)
            write_jsonl(tmp_path / "rewrites.jsonl", candidates)
            out = tmp_path / "out"
            result = run_cli(
                "--input", tmp_path / "input.jsonl",
                "--out", out,
                "--rewrites", tmp_path / "rewrites.jsonl",
                "--rewrite-policy", "augment",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            labels = read_jsonl(out / "labels.jsonl")
            self.assertEqual(len(labels), 5)
            primary = [label for label in labels if label["origin"] == "generated"]
            augmented = [label for label in labels if label["origin"] == "rewrite"]
            self.assertEqual(len(primary), 3)
            self.assertEqual({label["id"] for label in augmented}, {"r101", "r102"})
            self.assertEqual(len(augmented), 2)
            for label in augmented:
                self.assertEqual(label["text"], candidate_text)
                self.assertEqual(label["lang"], "en")
                self.assertEqual(label["family"], "reuse_probe")
                self.assertEqual(label["rewrite_id"], "reuse_1")
            audit_rows = read_jsonl(out / "rewrite_audit.jsonl")
            self.assertEqual(len(audit_rows), 1)
            row = audit_rows[0]
            self.assertEqual(row["status"], "accepted")
            self.assertEqual(row["reuse_ids"], ["r101", "r102"])
            self.assertEqual(len(row["emitted_label_ids"]), 2)
            self.assertEqual(row["semantic_signature"], "bottle|cat|small|lower right|en")
            verified = read_jsonl(out / "verified_rewrites.jsonl")
            self.assertEqual(verified[0]["reuse_ids"], ["r101", "r102"])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["rewrites"]["labels_appended"], 2)

    def test_custom_category_lexicon_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lex_path = tmp_path / "categories.json"
            write_json(
                lex_path,
                {
                    "dragon": {
                        "en": {"noun": "dragon", "article": "a", "aliases": ["dragons"]},
                        "zh": {"noun": "龙", "classifier": "条", "aliases": ["龙"]},
                    }
                },
            )
            input_path = tmp_path / "input.jsonl"
            write_jsonl(
                input_path,
                [
                    {"id": "c001", "asset": "bottle", "category": "dragon", "size": "small", "position": "lower left", "mode": "track", "frame": vocab.FRAME, "accepted": True}
                ],
            )
            out = tmp_path / "out"
            result = run_cli(
                "--input", input_path, "--out", out, "--category-lexicon", lex_path
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            labels = read_jsonl(out / "labels.jsonl")
            self.assertEqual({label["lang"] for label in labels}, {"en", "zh"})
            extra = load_custom_categories(lex_path)
            lex = CategoryLexicon.builtin().with_entries(extra).with_fallbacks(["dragon"])
            tasks, _ = parse_records(read_jsonl(input_path), lex)
            for label in labels:
                self.assertEqual(label["category"], "dragon")
                self.assertIn({"en": "dragon", "zh": "龙"}[label["lang"]], label["text"])
                analysis = analyze_instruction(label["text"], label["lang"], lex)
                self.assertEqual(validate_generated(analysis, tasks[0]), [], f"{label['text']} :: {analysis.summary()}")
                if label["lang"] == "zh":
                    self.assertIn("龙", label["text"])
                    self.assertNotIn("图案", label["text"])
            review = read_jsonl(out / "review.jsonl")[0]
            self.assertTrue(review["semantic_pair"]["category_known"])
            self.assertEqual(review["semantic_pair"]["category_lexicon_source"], "custom")

    def test_invalid_input_and_missing_rewrites_fail_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_input = tmp_path / "bad.jsonl"
            write_jsonl(
                bad_input,
                [
                    {"id": "bad1", "asset": "bottle", "category": "fish", "size": "small", "position": "center", "mode": "track", "frame": "wrong_frame", "accepted": True}
                ],
            )
            out = tmp_path / "out"
            result = run_cli("--input", bad_input, "--out", out)
            self.assertEqual(result.returncode, 2)
            self.assertIn("unsupported frame", result.stderr)
            self.assertFalse((out / "labels.jsonl").exists())
            result2 = run_cli(
                "--input", DATA / "sample_input.jsonl", "--out", tmp_path / "out2", "--rewrite-policy", "augment"
            )
            self.assertEqual(result2.returncode, 2)
            self.assertIn("requires --rewrites", result2.stderr)


if __name__ == "__main__":
    unittest.main()
