"""Unit tests for the standalone scalelex module.

Run from the labels directory, for example:
    python -m unittest scalelex.tests.test_scalelex -v
No sys.path manipulation is used by the tests or by the package itself.
"""
from __future__ import annotations

import copy
import json
import unittest
from collections import Counter
from pathlib import Path

from scalelex import ASSETS, CATALOG, CATEGORIES, POSITIONS, SIZES, canonical, validate


ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = Path(__file__).with_name("cases.jsonl")
ITEM_KEYS = {"en", "zh", "zh_classifier", "en_aliases", "zh_aliases"}
ASSET_ORDER = ("bottle", "ycb_apple", "yellow_mug", "tall_mug", "white_mug", "jar", "omni_apple")
NATURAL_ASSET_NAMES = ("bottle", "apple", "yellow mug", "tall mug", "white mug", "coffee jar", "apple")
REQUIRED_CATEGORIES = {
    "fish", "smiley face", "worm", "heart", "star", "flower", "sun", "lightning", "cloud",
    "cat", "butterfly", "tree", "apple", "banana", "bee", "bird", "bowtie", "cactus", "car",
    "carrot", "clock", "crown", "diamond", "dog", "eye", "house", "leaf", "moon", "mushroom",
    "rabbit", "rain", "rainbow", "snowflake", "strawberry", "umbrella", "whale", "wine bottle",
    "coffee cup", "circle", "triangle", "square", "airplane", "bicycle", "boat", "bus", "cake",
    "camera", "candle", "crab", "dolphin", "duck", "elephant", "guitar", "key", "mountain",
    "octopus", "pencil", "pizza", "shark", "sheep", "snake", "spider", "turtle", "watermelon",
}
NATURAL_CLASSIFIERS = {
    "fish": "条", "smiley face": "个", "flower": "朵", "house": "栋", "rain": "场",
    "star": "颗", "horse": "匹", "violin": "把", "pizza": "张", "pencil": "支",
}
ALLOWED_CLASSIFIERS = {
    "个", "条", "颗", "朵", "只", "棵", "道", "张", "座", "把", "架", "辆", "杯", "块",
    "根", "头", "匹", "艘", "台", "支", "株", "顶", "场", "栋", "片",
}
ALLOWED_POSITIONS = {
    "lower left", "bottom center", "lower right", "middle left", "center", "middle right",
    "upper left", "top center", "upper right",
}


def target(asset: str, category: str, size: str = "medium", position: str = "center") -> dict:
    return {"asset": asset, "category": category, "size": size, "position": position}


def load_cases() -> list[dict]:
    rows = []
    with CASES_PATH.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                row["_line"] = number
                rows.append(row)
    return rows


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))

    def test_top_level_assets_and_categories(self):
        self.assertEqual(set(self.data), {"assets", "categories"})
        self.assertIsInstance(self.data["assets"], dict)
        self.assertIsInstance(self.data["categories"], dict)
        self.assertEqual(tuple(self.data["assets"]), ASSET_ORDER)
        self.assertEqual([item["en"] for item in self.data["assets"].values()], list(NATURAL_ASSET_NAMES))
        self.assertEqual(set(ASSETS), set(ASSET_ORDER))
        self.assertEqual(set(CATEGORIES), set(self.data["categories"]))

    def test_required_quickdraw_categories_are_present(self):
        self.assertTrue(REQUIRED_CATEGORIES <= set(self.data["categories"]))
        self.assertGreaterEqual(len(self.data["categories"]), len(REQUIRED_CATEGORIES))
        # Standard class names are distinct after removing prompt duplicates.
        self.assertEqual(len(set(self.data["categories"])), len(self.data["categories"]))
        # Optional useful extensions are in the catalogue too.
        self.assertIn("soccer ball", self.data["categories"])
        self.assertIn("penguin", self.data["categories"])

    def test_every_asset_and_category_has_the_five_required_fields(self):
        for section in ("assets", "categories"):
            for name, item in self.data[section].items():
                with self.subTest(section=section, name=name):
                    self.assertIsInstance(name, str)
                    self.assertIsInstance(item, dict)
                    self.assertEqual(set(item), ITEM_KEYS)
                    for key in ("en", "zh", "zh_classifier"):
                        self.assertIsInstance(item[key], str)
                        self.assertTrue(item[key].strip())
                    self.assertEqual(item["zh_classifier"], item["zh_classifier"].strip())
                    self.assertNotIn(item["zh_classifier"], item["zh"])
                    for key in ("en_aliases", "zh_aliases"):
                        aliases = item[key]
                        self.assertIsInstance(aliases, list)
                        self.assertGreater(len(aliases), 0)
                        self.assertTrue(all(isinstance(alias, str) and alias.strip() for alias in aliases))
                        self.assertNotIn(aliases[0].strip(), ("",))
                    # The catalogue includes the head noun in its alias array.
                    self.assertIn(item["en"], item["en_aliases"])
                    self.assertIn(item["zh"], item["zh_aliases"])

    def test_english_nouns_are_lowercase_singular_forms_and_classifiers_are_natural(self):
        for section in ("assets", "categories"):
            for name, item in self.data[section].items():
                with self.subTest(section=section, name=name):
                    self.assertEqual(item["en"], item["en"].lower())
                    self.assertEqual(item["en"], item["en"].strip())
                    self.assertNotIn("  ", item["en"])
                    self.assertIn(item["zh_classifier"], ALLOWED_CLASSIFIERS)
        for name, expected in NATURAL_CLASSIFIERS.items():
            self.assertEqual(self.data["categories"][name]["zh_classifier"], expected, name)

    def test_measure_words_are_not_accidentally_inside_the_chinese_noun(self):
        for section in ("assets", "categories"):
            for name, item in self.data[section].items():
                with self.subTest(section=section, name=name):
                    self.assertNotIn(item["zh_classifier"], item["zh"])
                    self.assertFalse(any(char.isdigit() for char in item["zh_classifier"]))


class CanonicalTests(unittest.TestCase):
    def test_all_sizes_and_positions_validate_in_both_languages(self):
        self.assertEqual(set(SIZES), {"small", "medium", "large"})
        self.assertEqual(set(POSITIONS), ALLOWED_POSITIONS)
        for lang in ("en", "zh"):
            for size in SIZES:
                for position in POSITIONS:
                    t = target("bottle", "fish", size, position)
                    text = canonical(lang, t)
                    with self.subTest(lang=lang, size=size, position=position, text=text):
                        self.assertIsInstance(text, str)
                        self.assertTrue(text.strip())
                        self.assertEqual(validate(text, lang, t), [])

    def test_every_category_has_a_valid_fallback_in_both_languages(self):
        for lang in ("en", "zh"):
            for category in CATEGORIES:
                t = target("bottle", category, "medium", "center")
                text = canonical(lang, t)
                with self.subTest(lang=lang, category=category, text=text):
                    self.assertEqual(validate(text, lang, t), [], msg=(lang, category, text))

    def test_every_asset_has_a_valid_fallback_in_both_languages(self):
        for lang in ("en", "zh"):
            for asset in ASSET_ORDER:
                t = target(asset, "fish", "small", "lower left")
                text = canonical(lang, t)
                with self.subTest(lang=lang, asset=asset, text=text):
                    self.assertEqual(validate(text, lang, t), [], msg=(lang, asset, text))

    def test_canonical_is_deterministic_and_does_not_mutate_target(self):
        t = target("yellow_mug", "coffee cup", "large", "upper right")
        before = copy.deepcopy(t)
        first = canonical("en", t)
        second = canonical("en", t)
        self.assertEqual(first, second)
        self.assertEqual(t, before)
        zh = canonical("zh", t)
        self.assertIn("黄色马克杯", zh)
        self.assertIn("咖啡杯", zh)

    def test_canonical_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            canonical("fr", target("bottle", "fish"))
        with self.assertRaises(ValueError):
            canonical("en", target("bottle", "not a real class"))
        with self.assertRaises(ValueError):
            canonical("en", target("bottle", "fish", "small", "diagonal"))


class ContrastCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_cases()
        cls.by_id = {row["id"]: row for row in cls.rows}

    def test_case_file_schema_and_unique_ids(self):
        self.assertGreaterEqual(len(self.rows), 50)
        self.assertEqual(len(self.rows), len(self.by_id))
        for row in self.rows:
            with self.subTest(id=row.get("id"), line=row.get("_line")):
                self.assertEqual(
                    set(row) - {"_line"},
                    {"id", "lang", "text", "target", "valid", "note"},
                )
                self.assertIn(row["lang"], ("en", "zh"))
                self.assertIsInstance(row["valid"], bool)
                self.assertIsInstance(row["text"], str)
                self.assertTrue(row["text"].strip())
                self.assertEqual(set(row["target"]), {"asset", "category", "size", "position"})
                self.assertIn(row["target"]["asset"], ASSET_ORDER)
                self.assertIn(row["target"]["category"], CATEGORIES)
                self.assertIn(row["target"]["size"], SIZES)
                self.assertIn(row["target"]["position"], ALLOWED_POSITIONS)

    def test_every_positive_and_negative_case_agrees_with_validate(self):
        for row in self.rows:
            with self.subTest(id=row["id"], text=row["text"]):
                reasons = validate(row["text"], row["lang"], row["target"])
                self.assertIsInstance(reasons, list)
                self.assertTrue(all(isinstance(reason, str) for reason in reasons))
                self.assertEqual(reasons == [], row["valid"], msg=(row["id"], reasons, row["note"]))
                self.assertEqual(len(reasons), len(set(reasons)), msg=row["id"])

    def test_bilingual_contrasts_and_ambiguity_pairs_are_present(self):
        valid_by_lang = Counter(row["lang"] for row in self.rows if row["valid"])
        invalid_by_lang = Counter(row["lang"] for row in self.rows if not row["valid"])
        self.assertGreaterEqual(valid_by_lang["en"], 15)
        self.assertGreaterEqual(valid_by_lang["zh"], 15)
        self.assertGreaterEqual(invalid_by_lang["en"], 20)
        self.assertGreaterEqual(invalid_by_lang["zh"], 20)
        for stem in (
            "apple_on_apple",
            "coffee_cup_on_yellow_mug",
            "square_in_marked_square",
            "wrong_asset_white_mug",
            "swapped_roles_mug_cup",
            "missing_square",
            "wrong_size",
            "missing_size",
            "wrong_position",
            "missing_position",
            "extra_color",
            "pencil_extra_tool_same_word",
        ):
            self.assertIn("en_" + stem, self.by_id)
            self.assertIn("zh_" + stem, self.by_id)
        self.assertTrue(self.by_id["en_apple_on_apple"]["valid"])
        self.assertTrue(self.by_id["zh_apple_on_apple"]["valid"])
        self.assertTrue(self.by_id["en_coffee_cup_on_yellow_mug"]["valid"])
        self.assertTrue(self.by_id["zh_coffee_cup_on_yellow_mug"]["valid"])
        self.assertTrue(self.by_id["en_square_in_marked_square"]["valid"])
        self.assertTrue(self.by_id["zh_square_in_marked_square"]["valid"])
        self.assertFalse(self.by_id["en_swapped_roles_mug_cup"]["valid"])
        self.assertFalse(self.by_id["zh_swapped_roles_mug_cup"]["valid"])

    def test_size_on_frame_counterexample_is_present(self):
        row = self.by_id["en_size_on_frame_trap"]
        self.assertFalse(row["valid"])
        self.assertFalse(validate(row["text"], row["lang"], row["target"]) == [])


class ContractTests(unittest.TestCase):
    def test_validate_returns_lists_and_never_mutates_target(self):
        t = target("bottle", "fish", "large", "center")
        before = copy.deepcopy(t)
        valid_text = canonical("en", t)
        reasons = validate(valid_text, "en", t)
        self.assertIsInstance(reasons, list)
        self.assertEqual(reasons, [])
        self.assertEqual(t, before)
        bad = validate("Draw something else.", "en", t)
        self.assertIsInstance(bad, list)
        self.assertTrue(bad)
        self.assertEqual(t, before)

    def test_empty_text_unknown_language_and_bad_target(self):
        t = target("bottle", "fish", "large", "center")
        for text in ("", "   ", "\n\t"):
            with self.subTest(text=text):
                self.assertTrue(validate(text, "en", t))
        self.assertTrue(validate("Draw a large fish.", "fr", t))
        broken_targets = [
            {"asset": "bottle", "category": "fish", "size": "large"},
            target("no_such_asset", "fish", "large", "center"),
            target("bottle", "no such class", "large", "center"),
            target("bottle", "fish", "enormous", "center"),
            target("bottle", "fish", "large", "diagonal"),
            None,
            ["bottle", "fish"],
        ]
        for broken in broken_targets:
            with self.subTest(broken=broken):
                reasons = validate("Draw a large fish in the center of the marked square on the bottle.", "en", broken)
                self.assertIsInstance(reasons, list)
                self.assertTrue(reasons)

    def test_unknown_extension_category_is_rejected_not_silently_accepted(self):
        t = target("bottle", "fish", "large", "center")
        text = "Draw a large unicorn in the center of the marked square on the bottle."
        self.assertTrue(validate(text, "en", t))
        self.assertNotIn("unicorn", CATEGORIES)

    def test_catalogue_is_shared_between_import_and_catalog_json(self):
        self.assertIs(CATALOG["assets"], ASSETS)
        self.assertIs(CATALOG["categories"], CATEGORIES)


if __name__ == "__main__":
    unittest.main()
