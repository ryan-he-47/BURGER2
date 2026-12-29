"""Unit tests for counterpairs.

Run from the labels directory, for example:
    python -m unittest counterpairs.tests.test_counterpairs -v
No sys.path manipulation and no third-party dependencies are used.
"""
from __future__ import annotations

import copy
import unittest

import scalelex

from counterpairs import audit_pair, contrasts


AXES = ("asset", "category", "position", "size")
SLOTS = ("asset", "category", "size", "position")
COMMON_QUICKDRAW = frozenset(
    {
        "star", "bird", "flower", "cloud", "sun", "tree", "house", "cat",
        "dog", "fish", "butterfly", "apple", "banana", "circle", "triangle", "square",
    }
)
POSITION_MIRROR = {
    "lower left": "upper right",
    "bottom center": "top center",
    "lower right": "upper left",
    "middle left": "middle right",
    "center": "center",
    "middle right": "middle left",
    "upper left": "lower right",
    "top center": "bottom center",
    "upper right": "lower left",
}


def make_target(asset: str = "bottle", category: str = "fish", size: str = "small",
                position: str = "lower left") -> dict:
    return {"asset": asset, "category": category, "size": size, "position": position}


class ContrastsContractTests(unittest.TestCase):
    def assert_single_slot_change(self, base: dict, rows: list[dict]) -> None:
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), 4)
        self.assertEqual([row["axis"] for row in rows], list(AXES))
        for row in rows:
            self.assertEqual(list(row.keys()), ["axis", "target", "en", "zh"])
            changed = row["target"]
            self.assertIsInstance(changed, dict)
            self.assertEqual(list(changed.keys()), list(SLOTS))
            differences = [slot for slot in SLOTS if changed[slot] != base[slot]]
            self.assertEqual(differences, [row["axis"]], (row, base))
            self.assertIsInstance(row["en"], str)
            self.assertIsInstance(row["zh"], str)
            self.assertTrue(row["en"].strip())
            self.assertTrue(row["zh"].strip())
            self.assertEqual(row["en"], scalelex.canonical("en", changed))
            self.assertEqual(row["zh"], scalelex.canonical("zh", changed))

    def test_shape_axes_and_single_slot_changes_on_representative_targets(self):
        targets = [
            make_target(),
            make_target("ycb_apple", "apple", "medium", "center"),
            make_target("yellow_mug", "coffee cup", "large", "upper right"),
            make_target("jar", "snowman", "small", "bottom center"),
            make_target("omni_apple", "zebra", "large", "top center"),
        ]
        for base in targets:
            with self.subTest(target=base):
                snapshot = copy.deepcopy(base)
                rows = contrasts(base)
                self.assert_single_slot_change(base, rows)
                self.assertEqual(base, snapshot)

    def test_results_are_fresh_and_input_is_not_mutated(self):
        base = make_target()
        snapshot = copy.deepcopy(base)
        first = contrasts(base)
        second = contrasts(base)
        self.assertEqual(first, second)
        self.assertEqual(base, snapshot)
        first[0]["target"]["asset"] = "jar"
        first[0]["en"] = "changed"
        self.assertEqual(base, snapshot)
        self.assertEqual(second[0]["target"]["asset"], contrasts(base)[0]["target"]["asset"])
        self.assertNotEqual(first, second)

    def test_all_asset_alternatives_have_different_names_in_both_languages(self):
        for asset in scalelex.ASSETS:
            with self.subTest(asset=asset):
                base = make_target(asset=asset)
                row = contrasts(base)[0]
                alternate = row["target"]["asset"]
                self.assertNotEqual(alternate, asset)
                self.assertIn(alternate, scalelex.ASSETS)
                original_entry = scalelex.ASSETS[asset]
                alternate_entry = scalelex.ASSETS[alternate]
                self.assertNotEqual(
                    alternate_entry["en"].casefold(),
                    original_entry["en"].casefold(),
                )
                self.assertNotEqual(alternate_entry["zh"], original_entry["zh"])
        # The two apple keys share their natural names and must never pair.
        for asset in ("ycb_apple", "omni_apple"):
            alternate = contrasts(make_target(asset=asset))[0]["target"]["asset"]
            self.assertNotIn(alternate, {"ycb_apple", "omni_apple"})

    def test_all_category_alternatives_are_common_quickdraw_classes(self):
        self.assertTrue(COMMON_QUICKDRAW <= set(scalelex.CATEGORIES))
        for category in scalelex.CATEGORIES:
            with self.subTest(category=category):
                base = make_target(category=category)
                alternate = contrasts(base)[1]["target"]["category"]
                self.assertNotEqual(alternate, category)
                self.assertIn(alternate, COMMON_QUICKDRAW)
                self.assertIn(alternate, scalelex.CATEGORIES)

    def test_position_axis_prefers_central_mirror_and_changes_for_center(self):
        for position in scalelex.POSITIONS:
            with self.subTest(position=position):
                base = make_target(position=position)
                alternate = contrasts(base)[2]["target"]["position"]
                self.assertNotEqual(alternate, position)
                self.assertIn(alternate, scalelex.POSITIONS)
                if position == "center":
                    # The centre is its own mirror; the rule falls back to
                    # the first different entry in scalelex.POSITIONS.
                    self.assertEqual(alternate, "lower left")
                else:
                    self.assertEqual(alternate, POSITION_MIRROR[position])

    def test_size_axis_prefers_farthest_and_breaks_middle_tie_upward(self):
        order = list(scalelex.SIZES)
        for idx, size in enumerate(order):
            with self.subTest(size=size):
                base = make_target(size=size)
                alternate = contrasts(base)[3]["target"]["size"]
                self.assertNotEqual(alternate, size)
                self.assertIn(alternate, scalelex.SIZES)
                alternatives = [candidate for candidate in order if candidate != size]
                farthest = max(abs(order.index(candidate) - idx) for candidate in alternatives)
                self.assertEqual(abs(order.index(alternate) - idx), farthest)
                if size == "medium":
                    self.assertEqual(alternate, "large")

    def test_deterministic_matrix_over_all_assets_positions_and_sizes(self):
        for asset in scalelex.ASSETS:
            for position in scalelex.POSITIONS:
                for size in scalelex.SIZES:
                    base = make_target(asset=asset, size=size, position=position)
                    with self.subTest(asset=asset, position=position, size=size):
                        first = contrasts(base)
                        second = contrasts(base)
                        self.assertEqual(first, second)
                        self.assert_single_slot_change(base, first)

    def test_deterministic_matrix_over_all_categories(self):
        for category in scalelex.CATEGORIES:
            base = make_target(category=category)
            with self.subTest(category=category):
                first = contrasts(base)
                second = contrasts(base)
                self.assertEqual(first, second)
                self.assert_single_slot_change(base, first)

    def test_generated_bilingual_instructions_pass_scalelex(self):
        targets = [
            make_target(),
            make_target("yellow_mug", "coffee cup", "large", "upper right"),
            make_target("ycb_apple", "apple", "medium", "center"),
            make_target("omni_apple", "smiley face", "small", "top center"),
            make_target("white_mug", "pencil", "medium", "middle left"),
            make_target("tall_mug", "rainbow", "large", "lower right"),
            make_target("jar", "cat", "small", "bottom center"),
        ]
        for base in targets:
            for row in contrasts(base):
                with self.subTest(axis=row["axis"], target=row["target"]):
                    self.assertEqual(scalelex.validate(row["en"], "en", row["target"]), [])
                    self.assertEqual(scalelex.validate(row["zh"], "zh", row["target"]), [])


class AuditPairTests(unittest.TestCase):
    def setUp(self):
        self.base = make_target()
        self.rows = contrasts(self.base)

    def test_audit_delegates_to_scalelex_for_original_and_four_wrong_targets(self):
        for base in (
            self.base,
            make_target("yellow_mug", "coffee cup", "large", "upper right"),
            make_target("ycb_apple", "apple", "medium", "center"),
        ):
            for lang in ("en", "zh"):
                text = scalelex.canonical(lang, base)
                with self.subTest(lang=lang, target=base):
                    result = audit_pair(text, lang, base)
                    expected = {
                        "accepted": scalelex.validate(text, lang, base) == [],
                        "false_accept_axes": [
                            row["axis"]
                            for row in contrasts(base)
                            if scalelex.validate(text, lang, row["target"]) == []
                        ],
                    }
                    self.assertEqual(set(result), {"accepted", "false_accept_axes"})
                    self.assertIsInstance(result["accepted"], bool)
                    self.assertIsInstance(result["false_accept_axes"], list)
                    self.assertEqual(result, expected)
                    # A sentence canonical for its own target is strict:
                    # the wrong-target canonical sentences below are not.
                    self.assertTrue(result["accepted"])
                    self.assertEqual(result["false_accept_axes"], [])

    def test_audit_reports_the_one_axis_when_text_is_canonical_for_wrong_target(self):
        for row in self.rows:
            for lang in ("en", "zh"):
                with self.subTest(axis=row["axis"], lang=lang):
                    result = audit_pair(row[lang], lang, self.base)
                    self.assertFalse(result["accepted"])
                    self.assertEqual(result["false_accept_axes"], [row["axis"]])

    def test_audit_computes_false_axes_even_when_original_is_rejected(self):
        text = "Please place a cup somewhere."
        for lang in ("en", "zh"):
            with self.subTest(lang=lang):
                result = audit_pair(text, lang, self.base)
                expected_axes = [
                    row["axis"]
                    for row in contrasts(self.base)
                    if scalelex.validate(text, lang, row["target"]) == []
                ]
                self.assertEqual(result, {
                    "accepted": scalelex.validate(text, lang, self.base) == [],
                    "false_accept_axes": expected_axes,
                })
                self.assertFalse(result["accepted"])
                self.assertEqual(result["false_accept_axes"], [])

    def test_audit_does_not_mutate_target_and_handles_unknown_language(self):
        snapshot = copy.deepcopy(self.base)
        result = audit_pair(scalelex.canonical("en", self.base), "xx", self.base)
        self.assertEqual(self.base, snapshot)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["false_accept_axes"], [])
        self.assertEqual(
            set(result), {"accepted", "false_accept_axes"}
        )


class InvalidTargetTests(unittest.TestCase):
    def test_contrasts_rejects_invalid_target_contracts(self):
        bad_targets = [
            None,
            [],
            {},
            {"asset": "bottle", "category": "fish", "size": "small"},
            make_target(asset="missing"),
            make_target(category="unicorn"),
            make_target(size="enormous"),
            make_target(position="diagonal"),
            {"asset": 1, "category": "fish", "size": "small", "position": "center"},
        ]
        for bad in bad_targets:
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    contrasts(bad)

    def test_audit_pair_rejects_invalid_target_contracts(self):
        with self.assertRaises((TypeError, ValueError)):
            audit_pair("Draw it.", "en", make_target(asset="missing"))
        with self.assertRaises((TypeError, ValueError)):
            audit_pair("Draw it.", "en", None)


if __name__ == "__main__":
    unittest.main()
