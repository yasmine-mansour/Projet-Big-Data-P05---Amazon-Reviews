"""Test T04 : le controle independant de MR2 accepte une sortie correcte et refuse les erreurs."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "check_mr2.py")
TOY = os.path.join(ROOT, "tests", "toy")


def pipe_to_tsv(src, dst, mutate=None):
    with open(src, encoding="utf-8") as f:
        lines = [l.rstrip("\n").replace("|", "\t") for l in f if l.strip()]
    if mutate:
        lines = mutate(lines)
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


class CheckMr2Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mr1 = os.path.join(self.tmp, "mr1.tsv")
        self.mr2 = os.path.join(self.tmp, "mr2.tsv")
        pipe_to_tsv(os.path.join(TOY, "expected_mr1.txt"), self.mr1)

    def run_check(self, *extra):
        cmd = [sys.executable, SCRIPT, "--input", self.mr2, "--mr1-input", self.mr1] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_T04_accepts_correct_output(self):
        pipe_to_tsv(os.path.join(TOY, "expected_mr2.txt"), self.mr2)
        r = self.run_check("--expected", os.path.join(TOY, "expected_mr2.txt"), "--n-products", "3", "--top", "2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("top 2 de TOYA : not", r.stdout)

    def test_T04_rejects_wrong_tfidf_value(self):
        pipe_to_tsv(os.path.join(TOY, "expected_mr2.txt"), self.mr2,
                    lambda ls: [l.replace("1.454647", "1.554647", 1) for l in ls])
        r = self.run_check()
        self.assertEqual(r.returncode, 1)

    def test_T04_rejects_wrong_df(self):
        pipe_to_tsv(os.path.join(TOY, "expected_mr2.txt"), self.mr2,
                    lambda ls: [l.replace("TOYA\tworks\t1\t2\t3", "TOYA\tworks\t1\t1\t3") for l in ls])
        r = self.run_check()
        self.assertEqual(r.returncode, 1)

    def test_T04_rejects_wrong_n(self):
        pipe_to_tsv(os.path.join(TOY, "expected_mr2.txt"), self.mr2)
        r = self.run_check("--n-products", "4")
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
