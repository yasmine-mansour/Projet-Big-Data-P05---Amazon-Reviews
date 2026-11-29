"""Tests de l'export du decoupage pour le Lakehouse."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "export_splits.py")

ROWS = [
    ("k1", "P1", "train", "2023-01", "5.0", "high", "Titre un", "texte secret un"),
    ("k2", "P1", "train", "2023-02", "1.0", "low", "Titre deux", "texte secret deux"),
    ("k3", "P2", "val", "2023-03", "3.0", "neutral", "Titre trois", "texte secret trois"),
    ("k4", "P3", "test", "2023-04", "4.0", "high", "Titre quatre", "texte secret quatre"),
]


class ExportSplitsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.texts = os.path.join(self.tmp, "texts.tsv")
        self.write(ROWS)

    def write(self, rows):
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write("\t".join(r) + "\n")

    def run_script(self, name="s"):
        return subprocess.run([sys.executable, SCRIPT, "--texts", self.texts, "--name", name, "--out-root",
                               os.path.join(self.tmp, "out")], capture_output=True, text=True, encoding="utf-8")

    def test_output_has_four_columns_and_no_review_text(self):
        self.assertEqual(self.run_script().returncode, 0)
        with open(os.path.join(self.tmp, "out", "s", "splits.tsv"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], "k1\tP1\ttrain\thigh")
        self.assertTrue(all(len(l.split("\t")) == 4 for l in lines))
        self.assertNotIn("secret", "\n".join(lines))
        self.assertNotIn("Titre", "\n".join(lines))

    def test_manifest_counts(self):
        self.run_script()
        with open(os.path.join(self.tmp, "out", "s", "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.assertEqual(m["rows"], 4)
        self.assertEqual(m["per_split"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(m["per_split_and_class"]["train"], {"high": 1, "low": 1})

    def test_refuses_overwrite_duplicates_and_unknown_split(self):
        self.run_script()
        self.assertNotEqual(self.run_script().returncode, 0)
        self.write(ROWS + [ROWS[0]])
        r = self.run_script("dup")
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out", "dup")))
        self.write([("k9", "P9", "dev", "2023-01", "5.0", "high", "T", "x")])
        self.assertNotEqual(self.run_script("bad").returncode, 0)


if __name__ == "__main__":
    unittest.main()
