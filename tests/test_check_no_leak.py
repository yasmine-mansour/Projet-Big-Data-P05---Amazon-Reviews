"""Test T11 : le controle anti-fuite accepte un silver correct et refuse une fuite."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "check_no_leak.py")
TOY_FILE = os.path.join(ROOT, "tests", "toy", "toy_reviews.jsonl")
PREPARE = os.path.join(ROOT, "scripts", "prepare_silver.py")


class NoLeakTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def run_check(self, path):
        return subprocess.run([sys.executable, SCRIPT, path], capture_output=True, text=True)

    def test_T11_accepts_valid_silver(self):
        subprocess.run([sys.executable, PREPARE, TOY_FILE, "--level", "toy", "--rate", "1.0",
                        "--out-root", self.tmp], capture_output=True, text=True, check=True)
        r = self.run_check(os.path.join(self.tmp, "toy_r10000", "texts.tsv"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_T11_rejects_product_in_two_splits(self):
        path = os.path.join(self.tmp, "texts.tsv")
        rows = [
            "k1\tTOYA\ttrain\t2023-02\t5.0\thigh\tt\tx",
            "k2\tTOYA\ttest\t2023-03\t2.0\tlow\tt\ty",
        ]
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(rows) + "\n")
        r = self.run_check(path)
        self.assertEqual(r.returncode, 1)
        self.assertIn("FUITE", r.stdout)

    def test_T11_rejects_duplicate_review_key(self):
        path = os.path.join(self.tmp, "texts.tsv")
        row = "k1\tTOYA\ttrain\t2023-02\t5.0\thigh\tt\tx"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(row + "\n" + row + "\n")
        r = self.run_check(path)
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
