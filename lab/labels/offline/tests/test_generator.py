"""Generator, contract, lexicon, review-interface, and family-grid tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from armplot import vocab
from armplot.analyzer import analyze_instruction
from armplot.generator import (
    build_rejected_rows,
    build_review_rows,
    extend_lexicon_for_tasks,
    generate_primary_labels,
)
from armplot.io_utils import read_jsonl
from armplot.lexicon import CategoryLexicon, entries_from_mapping
from armplot.records import Task, parse_records
from armplot.styles import (
    ALL_FAMILIES,
    FAMILY_NAMES,
    pick_family,
    realize_instruction,
    variants_for,
)
from armplot.validator import assess_explicitness, validate_generated, validate_rewrite

DATA = ROOT / "data"
REQUIRED_LABEL_KEYS = {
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


def _make_task(identifier: str, category: str, size: str, position: str, asset: str = "bottle") -> Task:
    return Task(
        index=0,
        id=identifier,
        asset=asset,
        category=category,
        size=size,
        position=position,
        score_size=True,
        score_position=True,
        frame=vocab.FRAME,
    )


class GeneratorContractTests(unittest.TestCase):
    def setUp(self):
        self.base = CategoryLexicon.builtin()
        rows = read_jsonl(DATA / "sample_input.jsonl")
        self.tasks, self.rejected = parse_records(rows, self.base)
        self.lexicon = extend_lexicon_for_tasks(self.tasks, self.base)

    def test_sample_produces_balanced_bilingual_valid_labels(self):
        labels = generate_primary_labels(self.tasks, self.lexicon)
        self.assertEqual(len(labels), 2)
        self.assertEqual([label["id"] for label in labels], ["e001", "e002"])
        self.assertEqual({label["lang"] for label in labels}, {"en", "zh"})
        self.assertEqual(len({label["label_id"] for label in labels}), 2)
        for label in labels:
            self.assertTrue(REQUIRED_LABEL_KEYS.issubset(label), label.keys())
            self.assertIn(label["lang"], vocab.SUPPORTED_LANGS)
            self.assertIn(label["family"], FAMILY_NAMES[label["lang"]])
            self.assertIsInstance(label["score_size"], bool)
            self.assertIsInstance(label["score_position"], bool)
            self.assertEqual(label["frame"], vocab.FRAME)
            self.assertEqual(label["origin"], "generated")
            self.assertNotIn("mode", label)
            self.assertNotIn("track", label["text"].casefold())
            self.assertNotIn(vocab.FRAME, label["text"])
            analysis = analyze_instruction(label["text"], label["lang"], self.lexicon)
            self.assertEqual(validate_generated(analysis, next(t for t in self.tasks if t.id == label["id"])), [])
            self.assertEqual(list(analysis.size_values), [label["size"]])
            self.assertEqual(list(analysis.position_values), [label["position"]])
            self.assertEqual(list(analysis.category_values), [label["category"]])
            self.assertEqual(list(analysis.asset_values), [label["asset"]])

    def test_bilingual_policy_emits_both_for_every_task(self):
        labels = generate_primary_labels(self.tasks, self.lexicon, "bilingual")
        self.assertEqual(len(labels), 4)
        for task in self.tasks:
            mine = [label for label in labels if label["id"] == task.id]
            self.assertEqual([label["lang"] for label in mine], ["en", "zh"])
            self.assertEqual(len({label["label_id"] for label in mine}), 2)

    def test_singleton_coverage_and_balanced_policies(self):
        rows = [read_jsonl(DATA / "sample_input.jsonl")[0]]
        tasks, _ = parse_records(rows, self.base)
        lex = extend_lexicon_for_tasks(tasks, self.base)
        coverage = generate_primary_labels(tasks, lex, "coverage")
        self.assertEqual(len(coverage), 2)
        self.assertEqual([label["lang"] for label in coverage], ["en", "zh"])
        self.assertEqual({label["id"] for label in coverage}, {"e001"})
        balanced = generate_primary_labels(tasks, lex, "balanced")
        self.assertEqual(len(balanced), 1)
        self.assertEqual(balanced[0]["lang"], "en")

    def test_missing_size_and_position_get_defaults_and_false_scores(self):
        row = {
            "id": "default_probe",
            "asset": "bottle",
            "category": "star",
            "mode": "controller-policy-that-must-not-surface",
            "frame": vocab.FRAME,
            "accepted": True,
        }
        tasks, rejected = parse_records([row], self.base)
        self.assertEqual(rejected, [])
        task = tasks[0]
        self.assertEqual(task.size, "medium")
        self.assertEqual(task.position, "center")
        self.assertIs(task.score_size, False)
        self.assertIs(task.score_position, False)
        self.assertEqual(task.defaulted_fields, ("size", "position"))
        lex = extend_lexicon_for_tasks(tasks, self.base)
        labels = generate_primary_labels(tasks, lex)
        self.assertEqual({label["lang"] for label in labels}, {"en", "zh"})
        for label in labels:
            self.assertFalse(label["score_size"])
            self.assertFalse(label["score_position"])
            analysis = analyze_instruction(label["text"], label["lang"], lex)
            self.assertEqual(validate_generated(analysis, task), [])
            self.assertEqual(list(analysis.size_values), ["medium"])
            self.assertEqual(list(analysis.position_values), ["center"])
            if label["lang"] == "en":
                self.assertIn("medium", label["text"])
                self.assertIn("center", label["text"])
            else:
                self.assertIn("中号", label["text"])
                self.assertIn("正中央", label["text"])

    def test_explicit_default_values_are_still_scored(self):
        row = {
            "id": "explicit_default_probe",
            "asset": "bottle",
            "category": "star",
            "size": "medium",
            "position": "center",
            "frame": vocab.FRAME,
            "accepted": True,
        }
        tasks, _ = parse_records([row], self.base)
        self.assertTrue(tasks[0].score_size)
        self.assertTrue(tasks[0].score_position)
        self.assertEqual(tasks[0].defaulted_fields, ())

    def test_unknown_category_uses_extensible_fallback_and_passes_validation(self):
        row = {
            "id": "fallback_probe",
            "asset": "ycb_apple",
            "category": "dragon",
            "size": "small",
            "position": "lower left",
            "frame": vocab.FRAME,
            "accepted": True,
        }
        tasks, _ = parse_records([row], self.base)
        lex = extend_lexicon_for_tasks(tasks, self.base)
        self.assertEqual(lex.get("dragon").source, "fallback")
        labels = generate_primary_labels(tasks, lex)
        self.assertEqual({label["lang"] for label in labels}, {"en", "zh"})
        for label in labels:
            self.assertEqual(label["category"], "dragon")
            self.assertIn("dragon", label["text"])
            self.assertTrue(validate_generated(analyze_instruction(label["text"], label["lang"], lex), tasks[0]) == [])
        review_rows = build_review_rows(tasks, lex, labels)
        self.assertFalse(review_rows[0]["semantic_pair"]["category_known"])
        self.assertEqual(review_rows[0]["semantic_pair"]["category_lexicon_source"], "fallback")
        self.assertFalse(review_rows[0]["review"]["auto_filtered"])
        self.assertEqual(review_rows[0]["review"]["auto_disposition"], "retain")

    def test_custom_category_lexicon_supplies_natural_nouns(self):
        extra = entries_from_mapping(
            {
                "dragon": {
                    "en": {"noun": "dragon", "article": "a", "aliases": ["dragons"]},
                    "zh": {"noun": "龙", "classifier": "条", "aliases": ["龙"]},
                }
            }
        )
        custom = self.base.with_entries(extra)
        row = {
            "id": "custom_probe",
            "asset": "bottle",
            "category": "dragon",
            "size": "medium",
            "position": "center",
            "frame": vocab.FRAME,
            "accepted": True,
        }
        tasks, _ = parse_records([row], custom)
        lex = extend_lexicon_for_tasks(tasks, custom)
        self.assertEqual(lex.get("dragon").source, "custom")
        labels = generate_primary_labels(tasks, lex)
        for label in labels:
            self.assertEqual(label["category"], "dragon")
            self.assertTrue(validate_generated(analyze_instruction(label["text"], label["lang"], lex), tasks[0]) == [])
            if label["lang"] == "zh":
                self.assertIn("龙", label["text"])
                self.assertNotIn("图案", label["text"])
            else:
                self.assertIn("dragon", label["text"])
                self.assertNotIn("motif", label["text"])

    def test_review_preserves_every_accepted_task_without_filtering(self):
        labels = generate_primary_labels(self.tasks, self.lexicon)
        reviews = build_review_rows(self.tasks, self.lexicon, labels)
        self.assertEqual([row["id"] for row in reviews], ["e001", "e002"])
        for row in reviews:
            self.assertEqual(row["review"]["status"], "pending_future_review")
            self.assertEqual(row["review"]["auto_disposition"], "retain")
            self.assertIs(row["review"]["auto_filtered"], False)
            self.assertEqual(row["review"]["reasons"], [])
            self.assertTrue(row["label_ids"])
            self.assertTrue(set(row["label_ids"]).issubset({label["label_id"] for label in labels}))
            self.assertIn("semantic_pair", row)
            self.assertIn("low_value_signals", row)

    def test_accepted_false_is_archived_not_labeled(self):
        rows = read_jsonl(DATA / "demo_input.jsonl")
        tasks, rejected = parse_records(rows, self.base)
        self.assertEqual(len(tasks), 7)
        self.assertEqual([item.id for item in rejected], ["d006"])
        lex = extend_lexicon_for_tasks(tasks, self.base)
        labels = generate_primary_labels(tasks, lex)
        reviews = build_review_rows(tasks, lex, labels)
        rejected_rows = build_rejected_rows(rejected)
        self.assertEqual(len(labels), 7)
        self.assertNotIn("d006", {label["id"] for label in labels})
        self.assertNotIn("d006", {row["id"] for row in reviews})
        self.assertEqual(len(rejected_rows), 1)
        self.assertEqual(rejected_rows[0]["id"], "d006")
        self.assertIs(rejected_rows[0]["use_as_positive"], False)
        self.assertEqual(rejected_rows[0]["reason"], "accepted_false")
        self.assertIs(rejected_rows[0]["record"]["accepted"], False)

        by_id = {task.id: task for task in tasks}
        self.assertEqual(by_id["d004"].size, "medium")
        self.assertFalse(by_id["d004"].score_size)
        self.assertTrue(by_id["d004"].score_position)
        self.assertEqual(by_id["d005"].position, "center")
        self.assertTrue(by_id["d005"].score_size)
        self.assertFalse(by_id["d005"].score_position)
        for label in labels:
            task = by_id[label["id"]]
            analysis = analyze_instruction(label["text"], label["lang"], lex)
            self.assertEqual(validate_generated(analysis, task), [])

    def test_input_contract_rejects_bad_frame_asset_and_dimensions(self):
        good = {"id": "x", "asset": "bottle", "category": "fish", "size": "small", "position": "center", "frame": vocab.FRAME, "accepted": True}
        for key, value in (("frame", "other_frame"), ("asset", "cup"), ("size", "tiny"), ("position", "corner")):
            with self.subTest(key=key):
                row = dict(good)
                row[key] = value
                with self.assertRaises(ValueError):
                    parse_records([row], self.base)
        duplicate = [dict(good), dict(good)]
        with self.assertRaises(ValueError):
            parse_records(duplicate, self.base)
        with self.assertRaises(ValueError):
            parse_records([dict(good, accepted="yes")], self.base)


class FamilyGridTests(unittest.TestCase):
    def setUp(self):
        self.base = CategoryLexicon.builtin()

    def test_six_families_per_language_and_no_duplicate_family_names(self):
        self.assertEqual(len(ALL_FAMILIES), 12)
        self.assertEqual(len(set(ALL_FAMILIES)), 12)
        for lang in vocab.SUPPORTED_LANGS:
            self.assertEqual(len(FAMILY_NAMES[lang]), 6)
            self.assertTrue(all(name.startswith(lang + "_") for name in FAMILY_NAMES[lang]))
        for task_id in ("e001", "e002", "another-id"):
            for lang in vocab.SUPPORTED_LANGS:
                self.assertIn(pick_family(task_id, lang), FAMILY_NAMES[lang])

    def test_every_family_variant_for_every_builtin_category_and_position(self):
        checked = 0
        for lang in vocab.SUPPORTED_LANGS:
            for family in FAMILY_NAMES[lang]:
                for index, category in enumerate(vocab.BUILTIN_CATEGORIES):
                    size = vocab.SIZES[index % len(vocab.SIZES)]
                    position = vocab.POSITIONS[index % len(vocab.POSITIONS)]
                    asset = vocab.ASSETS[index % len(vocab.ASSETS)]
                    task = _make_task(
                        f"grid-{lang}-{family}-{index}", category, size, position, asset
                    )
                    variants = variants_for(task, lang, family, self.base)
                    self.assertGreaterEqual(len(variants), 2, (lang, family))
                    for variant_text in variants:
                        with self.subTest(text=variant_text):
                            analysis = analyze_instruction(variant_text, lang, self.base)
                            self.assertEqual(validate_generated(analysis, task), [], f"{variant_text} :: {analysis.summary()}")
                        checked += 1
        self.assertGreaterEqual(checked, 250)

    def test_every_family_handles_unknown_fallback_category(self):
        lex = self.base.with_fallbacks(["dragon"])
        task = _make_task("grid-fallback-dragon", "dragon", "small", "lower left", "bottle")
        for lang in vocab.SUPPORTED_LANGS:
            for family in FAMILY_NAMES[lang]:
                for variant_text in variants_for(task, lang, family, lex):
                    with self.subTest(lang=lang, family=family, text=variant_text):
                        self.assertIn("dragon", variant_text)
                        analysis = analyze_instruction(variant_text, lang, lex)
                        self.assertEqual(validate_generated(analysis, task), [], f"{variant_text} :: {analysis.summary()}")

    def test_realize_instruction_is_deterministic(self):
        task = _make_task("determinism-probe", "fish", "medium", "center")
        for lang in vocab.SUPPORTED_LANGS:
            for family in FAMILY_NAMES[lang]:
                first = realize_instruction(task, lang, family, self.base)
                second = realize_instruction(task, lang, family, self.base)
                self.assertEqual(first, second)
                self.assertIn(first, variants_for(task, lang, family, self.base))


class LexiconAndOrientationRegressionTests(unittest.TestCase):
    def test_entries_from_mapping_merges_alias_sequences_in_both_languages(self):
        # Regression: [name, noun] + tuple(...) previously raised TypeError.
        mapping = {
            "dragon": {
                "en": {"noun": "dragon", "article": "a", "aliases": ["dragons", "fire drake"]},
                "zh": {"noun": "龙", "classifier": "条", "aliases": ("龙", "神龙")},
            }
        }
        entries = entries_from_mapping(mapping)
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.canonical, "dragon")
        self.assertIn("dragons", entry.en_aliases)
        self.assertIn("fire drake", entry.en_aliases)
        self.assertIn("神龙", entry.zh_aliases)
        self.assertIn("龙", entry.zh_aliases)
        lex = CategoryLexicon.builtin().with_custom(mapping)
        self.assertEqual(lex.get("dragons").canonical, "dragon")
        self.assertEqual(lex.get("神龙").canonical, "dragon")
        self.assertEqual(lex.get("dragon").source, "custom")

    def test_oriented_family_frames_position_without_asking_to_move_the_square(self):
        lex = CategoryLexicon.builtin()
        for asset in vocab.ASSETS:
            task = _make_task(f"orientation-{asset}", "fish", "medium", "lower left", asset)
            en_variants = variants_for(task, "en", "en_oriented", lex)
            zh_variants = variants_for(task, "zh", "zh_oriented", lex)
            self.assertEqual(len(en_variants), 3)
            self.assertEqual(len(zh_variants), 3)
            for text in en_variants:
                lowered = text.lower()
                # "upright" may only qualify the reference orientation, never
                # describe an action/state demanded of the object or square.
                self.assertIn("upright orientation", lowered)
                self.assertEqual(lowered.count("upright"), lowered.count("upright orientation"))
                self.assertTrue("reference" in lowered or "relative to" in lowered)
                for phrase in (
                    "keeping",
                    "keep the",
                    "keep it",
                    "hold the",
                    "hold it",
                    "straighten",
                    "stand upright",
                    "set upright",
                    "place upright",
                    "make the",
                ):
                    self.assertNotIn(phrase, lowered, text)
                analysis = analyze_instruction(text, "en", lex)
                self.assertEqual(validate_generated(analysis, task), [], text)
            for text in zh_variants:
                self.assertIn("正向", text)
                self.assertTrue("参照" in text or "相对于" in text)
                self.assertIn("正方形", text)
                for phrase in ("摆正", "保持", "扶正", "放正", "摆直", "竖直", "立起来", "竖起来", "不要动"):
                    self.assertNotIn(phrase, text)
                analysis = analyze_instruction(text, "zh", lex)
                self.assertEqual(validate_generated(analysis, task), [], text)


if __name__ == "__main__":
    unittest.main()
