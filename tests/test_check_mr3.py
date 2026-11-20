"""Test T05 : le controle independant de MR3 accepte une sortie correcte et refuse les erreurs."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "check_mr3.py")
TOY = os.path.join(ROOT, "tests", "toy")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def write_tsv(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


class CheckMr3Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ratings = os.path.join(self.tmp, "ratings.tsv")
        self.mr3 = os.path.join(self.tmp, "mr3.tsv")
        # silver factice reconstruit depuis la table attendue des notes (cles d'avis fictives)
        rows = [f"k{i}\t" + l.replace("|", "\t") for i, l in
                enumerate(read_lines(os.path.join(TOY, "expected_ratings.txt")))]
        write_tsv(self.ratings, rows)
        self.good = [l.replace("|", "\t") for l in read_lines(os.path.join(TOY, "expected_mr3.txt"))]

    def run_check(self, *extra):
        cmd = [sys.executable, SCRIPT, "--input", self.mr3, "--ratings", self.ratings] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_T05_accepts_correct_output(self):
        write_tsv(self.mr3, self.good)
        r = self.run_check("--expected", os.path.join(TOY, "expected_mr3.txt"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_T05_rejects_wrong_mean(self):
        write_tsv(self.mr3, [l.replace("4.500000", "4.600000", 1) for l in self.good])
        self.assertEqual(self.run_check().returncode, 1)

    def test_T05_rejects_wrong_count(self):
        write_tsv(self.mr3, [l.replace("TOYA\t2023-02\t2\t", "TOYA\t2023-02\t3\t", 1) for l in self.good])
        self.assertEqual(self.run_check().returncode, 1)

    def test_T05_rejects_zero_row_for_month_without_reviews(self):
        write_tsv(self.mr3, self.good + ["TOYB\t2023-03\t0\t0.0\t0.000000\t0\t0\t0"])
        r = self.run_check()
        self.assertEqual(r.returncode, 1)
        self.assertIn("mois sans avis", r.stdout)

    def test_T05_rejects_missing_row(self):
        write_tsv(self.mr3, self.good[1:])
        self.assertEqual(self.run_check().returncode, 1)


if __name__ == "__main__":
    unittest.main()
