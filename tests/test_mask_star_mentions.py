"""Tests de l'effacement des mentions de note dans le texte."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "mask_star_mentions.py")


def load():
    spec = importlib.util.spec_from_file_location("mask_star_mentions", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ROWS = [
    ("k1", "P1", "train", "2023-01", "5.0", "high", "Five stars", "Great product"),
    ("k2", "P1", "train", "2023-01", "5.0", "high", "Good", "Works. 5/5 would buy"),
    ("k3", "P2", "val", "2023-02", "3.0", "neutral", "Ok", "3 out of 5, okay"),
    ("k4", "P2", "val", "2023-02", "4.0", "high", "Pack", "I bought 15/5 of them"),
    ("k5", "P3", "test", "2023-03", "2.0", "low", "Noisy", "Four stars but noisy"),
    ("k6", "P3", "test", "2023-03", "5.0", "high", "Ship", "starship 3 starters"),
    ("k7", "P3", "test", "2023-03", "5.0", "high", "5 stars", "5/5"),
]


class MaskStarMentionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.texts = os.path.join(self.tmp, "texts.tsv")
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for r in ROWS:
                f.write("\t".join(r) + "\n")

    def run_script(self, name="m"):
        return subprocess.run([sys.executable, SCRIPT, "--texts", self.texts, "--name", name, "--out-root",
                               os.path.join(self.tmp, "out")], capture_output=True, text=True, encoding="utf-8")

    def out_rows(self, name="m"):
        with open(os.path.join(self.tmp, "out", name, "texts.tsv"), encoding="utf-8") as f:
            return [l.rstrip("\n").split("\t") for l in f]

    def manifest(self, name="m"):
        with open(os.path.join(self.tmp, "out", name, "manifest.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_mentions_are_removed_and_text_otherwise_kept(self):
        self.assertEqual(self.run_script().returncode, 0)
        rows = {r[0]: r for r in self.out_rows()}
        self.assertEqual((rows["k1"][6], rows["k1"][7]), ("", "Great product"))
        self.assertEqual(rows["k2"][7], "Works. would buy")
        self.assertEqual(rows["k3"][7], ", okay")
        self.assertEqual(rows["k4"][7], "I bought 15/5 of them")           # 15/5 n'est pas une note
        self.assertEqual(rows["k5"][7], "but noisy")
        self.assertEqual(rows["k6"][7], "starship 3 starters")             # pas de faux positif

    def test_keys_order_ratings_and_splits_are_unchanged(self):
        self.run_script()
        for orig, new in zip(ROWS, self.out_rows()):
            self.assertEqual(list(orig[:6]), new[:6])
            self.assertEqual(len(new), 8)

    def test_statistics(self):
        self.run_script()
        m = self.manifest()
        self.assertEqual(m["reviews"], 7)
        self.assertEqual(m["reviews_modified"], 5)                           # k1, k2, k3, k5, k7
        self.assertEqual(m["reviews_empty_after_masking"], 1)                # k7
        self.assertEqual(m["mentions"]["stars"]["reviews"], 3)               # k1, k5, k7
        self.assertEqual(m["mentions"]["stars"]["first_number_equals_rating"], 2)    # k1 : 5=5 ; k7 : 5=5 ; k5 : 4!=2
        self.assertEqual(m["mentions"]["fraction"]["reviews"], 3)            # k2, k3, k7
        self.assertEqual(m["mentions"]["fraction"]["first_number_equals_rating"], 3)
        self.assertEqual(m["mentions"]["any"]["reviews"], 5)

    def test_refuses_to_overwrite(self):
        self.run_script()
        self.assertNotEqual(self.run_script().returncode, 0)

    def test_mask_function(self):
        mod = load()
        self.assertEqual(mod.mask("Loved it, 5 STARS!!"), "Loved it, !!")
        self.assertEqual(mod.mask("one star only"), "only")
        self.assertEqual(mod.mask("rated 4/5 overall"), "rated overall")


if __name__ == "__main__":
    unittest.main()
