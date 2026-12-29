"""Audit the 32 DeepSeek-generated real-task paraphrases in data/real_paraphrases.jsonl."""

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
from armplot.io_utils import read_jsonl
from armplot.lexicon import CategoryLexicon
from armplot.records import Task
from armplot.styles import FAMILY_NAMES, variants_for
from armplot.validator import assess_explicitness

DATA_FILE = ROOT / "data" / "real_paraphrases.jsonl"
FIELDS = ["asset", "category", "size", "position", "lang", "text"]
SEMANTIC_COMBOS = (
    ("fish", "large", "center"),
    ("fish", "medium", "lower left"),
    ("smiley face", "small", "upper right"),
    ("worm", "large", "center"),
)
EXPECTED_GROUPS = {
    (asset, category, size, position)
    for asset in ("bottle", "ycb_apple")
    for category, size, position in SEMANTIC_COMBOS
}


class RealParaphraseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_jsonl(DATA_FILE)
        cls.lexicon = CategoryLexicon.builtin()

    def test_file_has_exactly_32_unique_rows_with_only_the_six_fields(self):
        self.assertEqual(len(self.rows), 32)
        self.assertEqual(len({row["text"] for row in self.rows}), 32)
        for index, row in enumerate(self.rows, 1):
            self.assertIsInstance(row, dict, index)
            self.assertEqual(list(row.keys()), FIELDS, f"row {index}: unexpected fields or order")
            for key in FIELDS:
                self.assertIsInstance(row[key], str, (index, key))
                self.assertTrue(row[key].strip(), (index, key))

    def test_eight_groups_each_with_two_english_and_two_chinese_paraphrases(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[(row["asset"], row["category"], row["size"], row["position"])].append(row)
        self.assertEqual(set(groups), EXPECTED_GROUPS)
        self.assertEqual(len(groups), 8)
        for key, items in groups.items():
            self.assertEqual(len(items), 4, key)
            self.assertEqual(Counter(item["lang"] for item in items), {"en": 2, "zh": 2}, key)
            for item in items:
                self.assertEqual(
                    (item["asset"], item["category"], item["size"], item["position"]), key
                )

    def test_every_paraphrase_is_explicit_and_extracts_the_metadata_semantics(self):
        for row in self.rows:
            with self.subTest(text=row["text"]):
                analysis = analyze_instruction(row["text"], row["lang"], self.lexicon)
                codes = assess_explicitness(analysis)
                self.assertEqual(codes, [], f"{codes}; {analysis.summary()}")
                self.assertEqual(list(analysis.size_values), [row["size"]])
                self.assertEqual(list(analysis.position_values), [row["position"]])
                self.assertEqual(list(analysis.category_values), [row["category"]])
                self.assertEqual(list(analysis.asset_values), [row["asset"]])
                # No colour/style/count/tool/negation/meta issue is present
                # because assess_explicitness would have included its code.

    def test_none_is_an_existing_generator_surface_variant(self):
        for row in self.rows:
            task = Task(
                index=0,
                id="paraphrase-novelty-probe",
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
            self.assertNotIn(row["text"], generated, row["text"])

    def test_no_trajectory_orientation_action_or_stroke_order_vocabulary(self):
        banned = (
            "track",
            "trajectory",
            "mode",
            "policy",
            "upright",
            "摆正",
            "保持",
            "扶正",
            "轨迹",
            "模式",
            "策略",
            "控制器",
            "笔顺",
            "先画",
            "再画",
            "然后",
        )
        for row in self.rows:
            lowered = row["text"].casefold()
            for term in banned:
                self.assertNotIn(term, lowered, row["text"])


if __name__ == "__main__":
    unittest.main()
