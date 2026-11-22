"""Regression tests for the shared LLM/CTC scorer (no GPU or external dataset)."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_asr import calculate, normalize, edit_distance


class ScoringTests(unittest.TestCase):
    def test_unicode_nfc_and_tibetan_punctuation(self):
        self.assertEqual(normalize("languageNone<asr_text>བོད་ ཡིག།"), "བོད ཡིག")
        self.assertEqual(normalize("ཀ༌ཁ༎"), "ཀ ཁ")
        self.assertEqual(normalize("e\u0301"), normalize("é"))

    def test_distance(self):
        self.assertEqual(edit_distance(["ཀ", "ཁ"], ["ཀ", "ག"]), 1)
        self.assertEqual(edit_distance([], ["x", "y"]), 2)
        self.assertEqual(edit_distance(["x"], []), 1)

    def test_corpus_micro_average(self):
        result = calculate(["one two", "three"], ["one", "four"])
        self.assertEqual(result["reference_word_tokens"], 3)
        self.assertEqual(result["word_errors"], 2)
        self.assertAlmostEqual(result["wer"], 2/3)
        self.assertEqual(result["blank_hypotheses"], 0)
        self.assertEqual(result["num_samples"], 2)

    def test_empty_and_mismatched(self):
        with self.assertRaises(ValueError): calculate([], [])
        with self.assertRaises(ValueError): calculate(["a", "b"], ["a"])

    def test_same_tibetan_result_after_normalization(self):
        result = calculate(["བོད་ ཡིག།"], ["བོད ཡིག"])
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["cer"], 0)


if __name__ == "__main__": unittest.main()
