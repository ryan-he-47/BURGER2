"""Check the DeepSeek-generated independent probes, minimal pairs and counterexamples."""

from __future__ import annotations

import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from armplot.analyzer import analyze_instruction
from armplot.io_utils import read_jsonl
from armplot.validator import assess_explicitness

DATA_FILE = ROOT / "data" / "manual_probes.jsonl"


class ManualProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_jsonl(DATA_FILE)
        cls.by_id = {row["case_id"]: row for row in cls.rows}

    def test_dataset_has_all_required_kinds_languages_and_pairs(self):
        counts = Counter((row["lang"], row["kind"]) for row in self.rows)
        for lang in ("en", "zh"):
            self.assertGreaterEqual(counts[(lang, "natural_positive")], 8)
            self.assertGreaterEqual(counts[(lang, "counterexample")], 10)
        pair_groups = defaultdict(list)
        for row in self.rows:
            if row["kind"] == "minimal_pair":
                pair_groups[row["pair_id"]].append(row)
        self.assertGreaterEqual(len(pair_groups), 6)
        for pair_id, rows in pair_groups.items():
            self.assertEqual(len(rows), 2, pair_id)
            a, b = rows
            diff = a["pair_diff"]
            self.assertEqual(a["pair_diff"], b["pair_diff"])
            for key in ("size", "position", "category", "asset"):
                if key == diff:
                    self.assertNotEqual(a["expected"][key], b["expected"][key], pair_id)
                else:
                    self.assertEqual(a["expected"][key], b["expected"][key], pair_id)

    def test_positive_and_minimal_pair_probes_parse_exactly(self):
        for row in self.rows:
            expected = row["expected"]
            if expected["verdict"] != "accept":
                continue
            with self.subTest(case=row["case_id"]):
                analysis = analyze_instruction(row["text"], row["lang"])
                codes = assess_explicitness(analysis)
                self.assertEqual(codes, [], f"{row['case_id']}: {codes}; {analysis.summary()}")
                self.assertEqual(list(analysis.size_values), [expected["size"]])
                self.assertEqual(list(analysis.position_values), [expected["position"]])
                self.assertEqual(list(analysis.category_values), [expected["category"]])
                self.assertEqual(list(analysis.asset_values), [expected["asset"]])

    def test_counterexamples_are_rejected_with_the_annotated_reason(self):
        for row in self.rows:
            expected = row["expected"]
            if expected["verdict"] != "reject":
                continue
            with self.subTest(case=row["case_id"]):
                analysis = analyze_instruction(row["text"], row["lang"])
                codes = set(assess_explicitness(analysis))
                self.assertTrue(codes, f"{row['case_id']} was unexpectedly accepted")
                self.assertTrue(
                    set(expected["codes"]).issubset(codes),
                    f"{row['case_id']}: expected {expected['codes']}, got {sorted(codes)}; {analysis.summary()}",
                )

    def test_small_square_traps_do_not_leak_size_into_motif(self):
        for case_id in ("en_ce_01", "en_ce_03", "zh_ce_03"):
            row = self.by_id[case_id]
            analysis = analyze_instruction(row["text"], row["lang"])
            self.assertEqual(analysis.size_values, (), case_id)
            self.assertEqual(list(analysis.position_values), ["lower left" if case_id == "en_ce_01" else "center"], case_id)

    def test_category_masking_does_not_glue_words_into_a_false_vague_position(self):
        # Regression: masking "fish" with spaces turned "a little fish down"
        # into "a little      down", which the vague-position rule matched.
        row = self.by_id["en_nat_01"]
        analysis = analyze_instruction(row["text"], row["lang"])
        self.assertNotIn("vague_position", analysis.issue_codes)
        self.assertEqual(assess_explicitness(analysis), [])
        self.assertEqual(list(analysis.size_values), ["small"])
        self.assertEqual(list(analysis.position_values), ["lower left"])


if __name__ == "__main__":
    unittest.main()
