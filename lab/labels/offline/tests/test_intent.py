"""Tests for the independent drawing-intent guard and its two new data files."""

from __future__ import annotations

import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from armplot import vocab
from armplot.analyzer import analyze_instruction
from armplot.intent import (
    ALTERNATIVE_TASK,
    EMPTY_TEXT,
    HYPOTHETICAL,
    INVALID_LANG,
    MISSING_DRAW,
    MULTIPLE_TASKS,
    NEGATED,
    NON_DRAWING_ACTION,
    NOT_EXECUTED,
    check_intent,
)
from armplot.io_utils import read_jsonl
from armplot.lexicon import CategoryLexicon
from armplot.records import Task
from armplot.styles import FAMILY_NAMES, variants_for
from armplot.validator import assess_explicitness

DATA = ROOT / "data"
COMBOS = (
    ("fish", "large", "center"),
    ("fish", "medium", "lower left"),
    ("smiley face", "small", "upper right"),
    ("worm", "large", "center"),
)
EXPECTED_GROUPS = {
    (asset, category, size, position)
    for asset in ("bottle", "ycb_apple")
    for category, size, position in COMBOS
}
EXPLICIT_FIELDS = ["asset", "category", "size", "position", "lang", "text"]
CONTRAST_FIELDS = ["asset", "category", "size", "position", "lang", "text", "valid", "case"]


class IntentTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lexicon = CategoryLexicon.builtin()

    def test_every_existing_bilingual_template_variant_passes_intent(self):
        checked = 0
        for lang in vocab.SUPPORTED_LANGS:
            for index, category in enumerate(vocab.BUILTIN_CATEGORIES):
                task = Task(
                    index=index,
                    id=f"intent-template-{lang}-{index}",
                    asset=vocab.ASSETS[index % len(vocab.ASSETS)],
                    category=category,
                    size=vocab.SIZES[index % len(vocab.SIZES)],
                    position=vocab.POSITIONS[index % len(vocab.POSITIONS)],
                    score_size=True,
                    score_position=True,
                    frame=vocab.FRAME,
                )
                for family in FAMILY_NAMES[lang]:
                    for text in variants_for(task, lang, family, self.lexicon):
                        with self.subTest(lang=lang, family=family, text=text):
                            self.assertEqual(check_intent(text, lang), [])
                        checked += 1
        # Covers every family variant, every builtin category and all positions.
        self.assertGreaterEqual(checked, 400)

    def test_quoted_fallback_category_templates_also_pass(self):
        lex = self.lexicon.with_fallbacks(["dragon"])
        task = Task(
            index=0,
            id="intent-template-fallback",
            asset="bottle",
            category="dragon",
            size="small",
            position="lower left",
            score_size=True,
            score_position=True,
            frame=vocab.FRAME,
        )
        for lang in vocab.SUPPORTED_LANGS:
            for family in FAMILY_NAMES[lang]:
                for text in variants_for(task, lang, family, lex):
                    with self.subTest(lang=lang, family=family, text=text):
                        self.assertEqual(check_intent(text, lang), [])

    def test_legitimate_english_polite_and_hedged_requests(self):
        texts = [
            "Could you draw a fish in the center of the marked square?",
            "Can you sketch a fish in the marked square?",
            "Would you please draw a fish in the marked square?",
            "Will you sketch a fish in the marked square?",
            "Could you, please, draw a fish in the marked square?",
            "Would you mind sketching a small star?",
            "Would you be so kind as to draw a fish?",
            "May I ask you to doodle a fish?",
            "Could I ask you to draw a fish?",
            "I'm asking you to draw a fish.",
            "I'd like you to draw a fish.",
            "I was hoping you could draw a fish.",
            "I was wondering if you could sketch a fish.",
            "I wonder whether you could draw a fish.",
            "I'm hoping you can draw a fish.",
            "I'd love it if you could draw a fish.",
            "I'd appreciate it if you could draw a fish.",
            "Do you think you could draw a fish?",
            "Any chance you could draw a fish?",
            "If you could draw a fish, that would be great.",
            "If possible, please draw a fish.",
            "If you have time, please draw a fish.",
            "If you don't mind, could you draw a fish?",
            "Don't forget to draw a fish.",
            "Never forget to draw a fish.",
            "Please help me draw a fish.",
            "Our task is to sketch a fish.",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(check_intent(text, "en"), [])

    def test_legitimate_chinese_polite_and_hedged_requests(self):
        texts = [
            "可以请你画一条鱼吗？",
            "能不能请你画一条鱼？",
            "可不可以麻烦你画一条鱼？",
            "能否画一条鱼？",
            "你能帮我画一条鱼吗？",
            "麻烦你帮我画一条鱼。",
            "劳驾画一条鱼。",
            "我想请你画一条鱼。",
            "我想麻烦你画一条鱼。",
            "希望你能画一条鱼。",
            "你先画一条鱼吧。",
            "我们来画一条鱼吧。",
            "不妨画一条鱼。",
            "如果方便的话，请画一条鱼。",
            "如果方便的话请画一条鱼。",
            "如果不介意的话，能画一条鱼吗？",
            "别忘了画一条鱼。",
            "不要忘了画一条鱼。",
            "请记得画一条鱼。",
            "请在瓶子上标出的正方形中央画一条鱼。",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(check_intent(text, "zh"), [])


class IntentRejectionTests(unittest.TestCase):
    def assert_codes(self, text, lang, required):
        reasons = check_intent(text, lang)
        self.assertTrue(reasons, f"expected rejection: {text}")
        self.assertTrue(
            set(required).issubset(set(reasons)),
            f"{text!r}: wanted {required}, got {reasons}",
        )

    def test_english_non_drawing_actions_and_two_tasks(self):
        cases = [
            ("Put a large fish in the center of the bottle's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Place a medium fish in the lower left of the bottle's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Stick a small smiley face in the upper right corner of the bottle's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Glue a small smiley face in the upper right of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Erase the large worm in the center of the bottle's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Wipe away a large worm in the center of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Identify the large fish in the center of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Find a picture of a medium fish in the lower left of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Print a small smiley face in the upper right of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Show a small smiley face in the upper right of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Cut out a large fish in the center of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Describe a large worm in the center of the apple's marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("Put a star in the square and draw a fish.", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("Draw a fish and then erase it.", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("Draw a fish and stick a star in the center of the square.", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("Draw a fish and write your name.", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("Draw a fish and find a picture of a bird.", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("Draw a fish and identify the worm.", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("Draw a fish and draw a star in the square.", [MULTIPLE_TASKS]),
            ("Sketch a fish. Draw a star in the square.", [MULTIPLE_TASKS]),
            ("Draw a fish and a star in the square.", [MULTIPLE_TASKS]),
            ("Draw a fish or a star in the square.", [ALTERNATIVE_TASK]),
        ]
        for text, codes in cases:
            with self.subTest(text=text):
                self.assert_codes(text, "en", codes)

    def test_chinese_non_drawing_actions_and_two_tasks(self):
        cases = [
            ("放一条大号的虫子。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("摆一条大号的鱼。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("贴一条中号的鱼。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("擦掉一条大号的鱼。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("识别一条大号的鱼。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("在正方形里找一张大号的鱼的照片。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("在正方形中央贴一个笑脸。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("打印一个小号的笑脸。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("描述一条大号的虫子。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("展示一条大号的鱼。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("剪出一个小号的笑脸。", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("先贴一张笑脸，再画一条鱼。", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("画一条鱼，再擦掉它。", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("画一条鱼并把它剪下来。", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("画一个笑脸，然后写下它的名字。", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("放一条鱼，再画一个笑脸。", [NON_DRAWING_ACTION, MULTIPLE_TASKS]),
            ("画一条鱼和一颗星星。", [MULTIPLE_TASKS]),
            ("先画一条鱼，再画一颗星星。", [MULTIPLE_TASKS]),
            ("画一条鱼或者一颗星星。", [ALTERNATIVE_TASK]),
        ]
        for text, codes in cases:
            with self.subTest(text=text):
                self.assert_codes(text, "zh", codes)

    def test_quote_report_negation_and_hypothetical_frames(self):
        cases = [
            ("en", 'Say, "Draw a fish in the marked square."', [NOT_EXECUTED, NON_DRAWING_ACTION, MISSING_DRAW]),
            ("en", "Write the following sentence: Draw a fish in the marked square.", [NOT_EXECUTED, NON_DRAWING_ACTION, MISSING_DRAW]),
            ("en", "Do not draw a fish in the marked square.", [NEGATED, MISSING_DRAW]),
            ("en", "Don't draw a fish in the marked square.", [NEGATED, MISSING_DRAW]),
            ("en", "Never draw a fish in the marked square.", [NEGATED, MISSING_DRAW]),
            ("en", "Please avoid drawing a fish in the marked square.", [NEGATED, MISSING_DRAW]),
            ("en", "I don't want you to draw a fish.", [NEGATED, MISSING_DRAW]),
            ("en", "There is no need to draw a fish.", [NEGATED, MISSING_DRAW]),
            ("en", "If you draw a fish in the marked square, tell me.", [HYPOTHETICAL]),
            ("en", "Suppose you draw a fish in the marked square.", [HYPOTHETICAL, MISSING_DRAW]),
            ("en", "What if you drew a fish in the marked square?", [HYPOTHETICAL, MISSING_DRAW]),
            ("en", "Imagine drawing a fish in the marked square.", [HYPOTHETICAL, MISSING_DRAW]),
            ("en", "A fish is drawn in the center of the marked square.", [MISSING_DRAW]),
            ("en", "I like drawing a fish in the center of the marked square.", [MISSING_DRAW]),
            ("en", "I can draw a fish in the center of the marked square.", [MISSING_DRAW]),
            ("en", "Could you tell me how to draw a fish in the marked square?", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("en", "Please describe how to draw a fish in the marked square.", [MISSING_DRAW, NON_DRAWING_ACTION]),
            ("zh", "他说：“在瓶子上标出的正方形正中央画一条大号的鱼。”", [NOT_EXECUTED, NON_DRAWING_ACTION, MISSING_DRAW]),
            ("zh", "请复述“画一条鱼”。", [NOT_EXECUTED, NON_DRAWING_ACTION, MISSING_DRAW]),
            ("zh", "请写下：在瓶子上标出的正方形右上角画一个小号的笑脸。", [NOT_EXECUTED, NON_DRAWING_ACTION, MISSING_DRAW]),
            ("zh", "不要画一条鱼。", [NEGATED, MISSING_DRAW]),
            ("zh", "请不要在瓶子上标出的正方形正中央画一条鱼。", [NEGATED]),
            ("zh", "别在正方形里画一条鱼。", [NEGATED]),
            ("zh", "我不想画一条鱼。", [NEGATED, MISSING_DRAW]),
            ("zh", "如果画一条鱼，会怎么样？", [HYPOTHETICAL, MISSING_DRAW]),
            ("zh", "假设你在正方形里画一条鱼。", [HYPOTHETICAL, MISSING_DRAW]),
            ("zh", "他画了一条鱼。", [MISSING_DRAW]),
            ("zh", "我想画一条鱼。", [MISSING_DRAW]),
            ("zh", "这幅画画着一条鱼。", [MISSING_DRAW]),
            ("zh", "请描述怎么画一条鱼。", [NON_DRAWING_ACTION]),
        ]
        for lang, text, codes in cases:
            with self.subTest(text=text):
                self.assert_codes(text, lang, codes)

    def test_edge_api_inputs(self):
        self.assertEqual(check_intent("", "en"), [EMPTY_TEXT])
        self.assertEqual(check_intent("   ", "zh"), [EMPTY_TEXT])
        self.assertEqual(check_intent("Please draw a fish.", "fr"), [INVALID_LANG])


class ExplicitDrawDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_jsonl(DATA / "explicit_draw.jsonl")
        cls.lexicon = CategoryLexicon.builtin()
        cls.real_texts = {row["text"] for row in read_jsonl(DATA / "real_paraphrases.jsonl")}

    def test_exact_schema_32_rows_eight_groups_and_two_languages_per_group(self):
        self.assertEqual(len(self.rows), 32)
        self.assertEqual(len({row["text"] for row in self.rows}), 32)
        groups = defaultdict(list)
        for index, row in enumerate(self.rows, 1):
            self.assertEqual(list(row.keys()), EXPLICIT_FIELDS, index)
            for key in EXPLICIT_FIELDS:
                self.assertIsInstance(row[key], str, (index, key))
                self.assertTrue(row[key].strip(), (index, key))
            groups[(row["asset"], row["category"], row["size"], row["position"])].append(row)
        self.assertEqual(set(groups), EXPECTED_GROUPS)
        for key, items in groups.items():
            self.assertEqual(len(items), 4, key)
            self.assertEqual(Counter(item["lang"] for item in items), {"en": 2, "zh": 2}, key)

    def test_every_row_is_explicit_draw_and_keeps_four_slot_semantics(self):
        for row in self.rows:
            with self.subTest(text=row["text"]):
                self.assertEqual(check_intent(row["text"], row["lang"]), [])
                analysis = analyze_instruction(row["text"], row["lang"], self.lexicon)
                self.assertEqual(assess_explicitness(analysis), [], f"{row['text']} :: {analysis.summary()}")
                self.assertEqual(list(analysis.size_values), [row["size"]])
                self.assertEqual(list(analysis.position_values), [row["position"]])
                self.assertEqual(list(analysis.category_values), [row["category"]])
                self.assertEqual(list(analysis.asset_values), [row["asset"]])

    def test_rows_are_new_surfaces_not_generator_or_previous_real_paraphrases(self):
        for row in self.rows:
            with self.subTest(text=row["text"]):
                self.assertNotIn(row["text"], self.real_texts)
                task = Task(
                    index=0,
                    id="explicit-draw-novelty-probe",
                    asset=row["asset"],
                    category=row["category"],
                    size=row["size"],
                    position=row["position"],
                    score_size=True,
                    score_position=True,
                    frame=vocab.FRAME,
                )
                generated = set()
                for family in FAMILY_NAMES[row["lang"]]:
                    generated.update(variants_for(task, row["lang"], family, self.lexicon))
                self.assertNotIn(row["text"], generated)


class ActionContrastDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_jsonl(DATA / "action_contrasts.jsonl")
        cls.lexicon = CategoryLexicon.builtin()

    def test_schema_and_at_least_32_bilingual_contrast_rows(self):
        self.assertGreaterEqual(len(self.rows), 32)
        self.assertEqual(len({row["text"] for row in self.rows}), len(self.rows))
        for index, row in enumerate(self.rows, 1):
            self.assertEqual(list(row.keys()), CONTRAST_FIELDS, index)
            self.assertIn(row["lang"], vocab.SUPPORTED_LANGS, index)
            self.assertIsInstance(row["valid"], bool, index)
            self.assertIsInstance(row["case"], str, index)
            self.assertTrue(row["case"].strip(), index)
            for key in ("asset", "category", "size", "position", "text"):
                self.assertIsInstance(row[key], str, (index, key))
                self.assertTrue(row[key].strip(), (index, key))
        self.assertEqual(Counter(row["lang"] for row in self.rows), {"en": 24, "zh": 24})
        self.assertEqual(Counter(row["valid"] for row in self.rows), {True: 24, False: 24})
        self.assertEqual(len({row["case"] for row in self.rows}), len(self.rows))

    def test_valid_flag_agrees_with_intent_and_four_slot_analysis(self):
        for row in self.rows:
            with self.subTest(text=row["text"]):
                reasons = check_intent(row["text"], row["lang"])
                if row["valid"]:
                    self.assertEqual(reasons, [])
                else:
                    self.assertTrue(reasons, f"marked invalid but passed: {row['text']}")
                    self.assertIn(MISSING_DRAW, reasons)
                analysis = analyze_instruction(row["text"], row["lang"], self.lexicon)
                self.assertEqual(assess_explicitness(analysis), [], f"{row['text']} :: {analysis.summary()}")
                self.assertEqual(list(analysis.size_values), [row["size"]])
                self.assertEqual(list(analysis.position_values), [row["position"]])
                self.assertEqual(list(analysis.category_values), [row["category"]])
                self.assertEqual(list(analysis.asset_values), [row["asset"]])

    def test_pairs_share_the_same_four_slots_and_language_with_opposite_validity(self):
        self.assertEqual(len(self.rows) % 2, 0)
        for index in range(0, len(self.rows), 2):
            good, bad = self.rows[index], self.rows[index + 1]
            self.assertIs(good["valid"], True, good["text"])
            self.assertIs(bad["valid"], False, bad["text"])
            for key in ("asset", "category", "size", "position", "lang"):
                self.assertEqual(good[key], bad[key], (index, key))
            self.assertNotEqual(good["text"], bad["text"])
            for key in ("asset", "category", "size", "position"):
                self.assertEqual(good[key], bad[key], (index, key))

    def test_all_eight_slots_have_both_languages_and_both_validities(self):
        seen = defaultdict(lambda: {"en": set(), "zh": set()})
        for row in self.rows:
            key = (row["asset"], row["category"], row["size"], row["position"])
            seen[key][row["lang"]].add(row["valid"])
        self.assertEqual(set(seen), EXPECTED_GROUPS)
        for key, langs in seen.items():
            self.assertEqual(langs, {"en": {True, False}, "zh": {True, False}}, key)


if __name__ == "__main__":
    unittest.main()
