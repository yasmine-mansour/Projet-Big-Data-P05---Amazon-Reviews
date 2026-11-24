"""Tests du controle d'imbrication de lots."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "check_nested_lots.py")


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for key, prod, split in rows:
            f.write(f"{key}\t{prod}\t{split}\t2023-01\t5.0\thigh\tT\tbody\n")


class NestedLotsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.small, self.big = os.path.join(self.tmp, "s.tsv"), os.path.join(self.tmp, "b.tsv")

    def run_check(self):
        return subprocess.run([sys.executable, SCRIPT, "--small", self.small, "--big", self.big],
                              capture_output=True, text=True)

    def test_accepts_nested_lots(self):
        write(self.small, [("k1", "P1", "train"), ("k2", "P2", "test")])
        write(self.big, [("k1", "P1", "train"), ("k2", "P2", "test"), ("k3", "P3", "val"), ("k4", "P1", "train")])
        r = self.run_check()
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_rejects_product_changing_split(self):
        write(self.small, [("k1", "P1", "test")])
        write(self.big, [("k1", "P1", "train")])
        r = self.run_check()
        self.assertEqual(r.returncode, 1)
        self.assertIn("jeu differe", r.stdout)

    def test_rejects_missing_reviews_and_products(self):
        write(self.small, [("k1", "P1", "train"), ("k9", "P9", "train")])
        write(self.big, [("k1", "P1", "train")])
        r = self.run_check()
        self.assertEqual(r.returncode, 1)
        self.assertIn("absents", r.stdout)


if __name__ == "__main__":
    unittest.main()
