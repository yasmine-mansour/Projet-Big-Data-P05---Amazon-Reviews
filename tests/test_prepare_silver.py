import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "prepare_silver.py")
TOY = os.path.join(ROOT, "tests", "toy")
TOY_FILE = os.path.join(TOY, "toy_reviews.jsonl")


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def actual_rows(path):
    """Sorties reelles (TSV) : on retire la colonne review_key (empreinte)."""
    return [line.split("\t")[1:] for line in read_text(path).splitlines()]


def expected_rows(path):
    """Tables attendues ecrites a la main, separees par | (les tabulations se perdent au copier-coller)."""
    return [line.split("|") for line in read_text(path).splitlines()]


class PrepareSilverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, src, rate="1.0", level="toy", check=True):
        cmd = [sys.executable, SCRIPT, src, "--level", level, "--rate", rate, "--out-root", self.tmp]
        return subprocess.run(cmd, capture_output=True, text=True, check=check)

    def out(self, level="toy", rate="1.0"):
        return os.path.join(self.tmp, f"{level}_r{round(float(rate) * 10000):05d}")

    def test_T01_invalid_lines_are_counted_without_crash(self):
        self.run_script(TOY_FILE)
        got = json.loads(read_text(os.path.join(self.out(), "quality_report.json")))
        exp = json.loads(read_text(os.path.join(TOY, "expected_quality.json")))
        for k, v in exp.items():
            self.assertEqual(got[k], v, k)
        self.assertTrue(got["invariants_ok"])

    def test_T02_tokens_match_expected_table(self):
        self.run_script(TOY_FILE)
        got = actual_rows(os.path.join(self.out(), "tokens.tsv"))
        exp = expected_rows(os.path.join(TOY, "expected_tokens.txt"))
        self.assertEqual(got, exp)

    def test_ratings_and_months_match_expected_table(self):
        self.run_script(TOY_FILE)
        got = actual_rows(os.path.join(self.out(), "ratings.tsv"))
        exp = expected_rows(os.path.join(TOY, "expected_ratings.txt"))
        self.assertEqual(got, exp)

    def test_review_keys_unique_and_no_user_id_in_outputs(self):
        self.run_script(TOY_FILE)
        keys = [l.split("\t")[0] for l in read_text(os.path.join(self.out(), "tokens.tsv")).splitlines()]
        self.assertEqual(len(keys), len(set(keys)))
        for name in ("tokens.tsv", "ratings.tsv", "manifest.json", "quality_report.json"):
            self.assertNotIn("TOY_USER", read_text(os.path.join(self.out(), name)))

    def test_gzip_input_gives_same_result(self):
        gz = os.path.join(self.tmp, "toy.jsonl.gz")
        with open(TOY_FILE, "rb") as fi, gzip.open(gz, "wb") as fo:
            fo.write(fi.read())
        self.run_script(gz, level="toygz")
        got = actual_rows(os.path.join(self.out("toygz"), "tokens.tsv"))
        exp = expected_rows(os.path.join(TOY, "expected_tokens.txt"))
        self.assertEqual(got, exp)

    def test_selection_is_deterministic_and_selects_by_product(self):
        # a 0.4 : TOYB et TOYC sont retenus, TOYA est ecarte (hachage de parent_asin)
        self.run_script(TOY_FILE, rate="0.4", level="part")
        first = read_text(os.path.join(self.out("part", "0.4"), "tokens.tsv"))
        shutil.rmtree(self.out("part", "0.4"))
        self.run_script(TOY_FILE, rate="0.4", level="part")
        second = read_text(os.path.join(self.out("part", "0.4"), "tokens.tsv"))
        self.assertEqual(first, second)
        products = {l.split("\t")[1] for l in first.splitlines()}
        self.assertEqual(products, {"TOYB", "TOYC"})
        self.assertEqual(len(first.splitlines()), 4)  # tous les avis conserves de ces produits

    def test_refuses_to_overwrite_existing_run(self):
        self.run_script(TOY_FILE)
        r = self.run_script(TOY_FILE, check=False)
        self.assertNotEqual(r.returncode, 0)

    def test_truncated_gzip_leaves_no_valid_output(self):
        gz = os.path.join(self.tmp, "bad.jsonl.gz")
        with open(TOY_FILE, "rb") as fi, gzip.open(gz, "wb") as fo:
            fo.write(fi.read() * 200)
        with open(gz, "rb") as f:
            data = f.read()
        with open(gz, "wb") as f:
            f.write(data[: len(data) // 2])
        r = self.run_script(gz, level="bad", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(os.path.exists(self.out("bad")))
        self.assertFalse(os.path.exists(self.out("bad") + ".tmp"))


if __name__ == "__main__":
    unittest.main()
