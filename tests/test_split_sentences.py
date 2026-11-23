"""Tests du decoupage en phrases."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "split_sentences.py")


def load():
    spec = importlib.util.spec_from_file_location("split_sentences", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REVIEWS = [
    ("r1", "P1", "train", "2023-01", "5.0", "high", "Great fridge", "Quiet and reliable. Works great! Five stars."),
    ("r2", "P1", "train", "2023-01", "1.0", "low", "Noisy", "Doesn't work. It's too noisy and I can't sleep - not recommended"),
    ("r3", "P2", "val", "2023-02", "5.0", "high", "Perfect", "Perfect"),
    ("r4", "P2", "val", "2023-02", "2.0", "low", "Meh", "Fits well, would give 4 stars"),
    ("r5", "P3", "test", "2023-03", "3.0", "neutral", "", "one two three four five six seven eight nine ten eleven twelve"),
]


class SplitSentencesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.texts = os.path.join(self.tmp, "texts.tsv")
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for r in REVIEWS:
                f.write("\t".join(r) + "\n")

    def run_script(self, *extra, name="t"):
        return subprocess.run([sys.executable, SCRIPT, "--texts", self.texts, "--name", name, "--out-root",
                               os.path.join(self.tmp, "out")] + list(extra), capture_output=True, text=True,
                              encoding="utf-8")

    def rows(self, name="t"):
        with open(os.path.join(self.tmp, "out", name, "sentences.tsv"), encoding="utf-8") as f:
            return [l.rstrip("\n").split("\t") for l in f]

    def manifest(self, name="t"):
        with open(os.path.join(self.tmp, "out", name, "manifest.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_sentences_of_each_review(self):
        self.assertEqual(self.run_script().returncode, 0)
        by_review = {}
        for r in self.rows():
            by_review.setdefault(r[0].rsplit("_", 1)[0], []).append(r[7])
        self.assertEqual(by_review["r1"], ["Great fridge", "Quiet and reliable.", "Works great!"])   # "Five stars." effacee
        self.assertEqual(by_review["r2"], ["Doesn't work.", "It's too noisy and I can't sleep", "not recommended"])   # "Noisy" : 1 mot, ecarte
        self.assertNotIn("r3", by_review)                       # un seul mot : aucune phrase
        self.assertIn("Fits well, would give", by_review["r4"])   # la mention d'etoiles est effacee, le reste est garde

    def test_format_is_compatible_with_texts_tsv(self):
        self.run_script()
        for r in self.rows():
            self.assertEqual(len(r), 8)
            self.assertEqual(r[6], "")                          # titre vide
        first = self.rows()[0]
        self.assertEqual(first[:6], ["r1_0", "P1", "train", "2023-01", "5.0", "high"])

    def test_rating_and_split_are_inherited(self):
        self.run_script()
        for r in self.rows():
            if r[0].startswith("r4_"):
                self.assertEqual((r[2], r[4], r[5]), ("val", "2.0", "low"))

    def test_star_mention_statistics(self):
        self.run_script()
        sm = self.manifest()["star_mentions"]
        self.assertEqual(sm["reviews_with_mention"], 2)
        self.assertEqual(sm["first_mentioned_number_equals_rating"], 1)     # r1 : 5 = 5 ; r4 : 4 != 2
        self.assertEqual(sm["agreement_share"], 0.5)

    def test_long_sentences_are_chunked(self):
        self.run_script("--max-words", "5", name="c")
        chunks = [r[7] for r in self.rows("c") if r[0].startswith("r5_")]
        self.assertEqual(chunks, ["one two three four five", "six seven eight nine ten", "eleven twelve"])

    def test_counts_and_refusal_to_overwrite(self):
        self.run_script()
        m = self.manifest()
        self.assertEqual(m["reviews_in"], 5)
        self.assertEqual(m["reviews_with_sentences"], 4)
        self.assertEqual(m["sentences_out"], len(self.rows()))
        self.assertNotEqual(self.run_script().returncode, 0)

    def test_star_regex_and_numbers(self):
        mod = load()
        self.assertEqual([mod.star_number(m) for m in mod.STARS_RE.finditer("Four stars, then 5-star, one star")], [4, 5, 1])
        self.assertIsNone(mod.STARS_RE.search("starship 3 starters"))


if __name__ == "__main__":
    unittest.main()
