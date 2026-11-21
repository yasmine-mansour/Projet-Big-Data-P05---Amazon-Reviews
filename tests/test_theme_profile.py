"""Tests du profil des themes."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "theme_profile.py")

ROWS = [
    ("k1", "5.0", "high", "Great", "Five stars perfect fit and easy to install on my old dryer"),
    ("k2", "1.0", "low", "Bad", "Stopped working after two months and the support never answered me at all"),
    ("k3", "5.0", "high", "Bueno", "Muy bueno"),
    ("k4", "5.0", "high", "Excelente", "Excelente producto, llegó rápido y funciona muy bien"),
    ("k5", "3.0", "neutral", "Ok", "It is okay but it makes a loud noise when running at night"),
]
LABELS = {"k1": 0, "k2": 1, "k3": 2, "k4": 2, "k5": 1}


class ThemeProfileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.texts = os.path.join(self.tmp, "texts.tsv")
        self.labels = os.path.join(self.tmp, "labels.tsv")
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for key, rating, label, title, body in ROWS:
                f.write(f"{key}\tP1\ttrain\t2023-01\t{rating}\t{label}\t{title}\t{body}\n")
        with open(self.labels, "w", encoding="utf-8", newline="\n") as f:
            for key, th in LABELS.items():
                f.write(f"{key}\ttrain\t{th}\n")

    def run_script(self, *extra):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run(
            [sys.executable, SCRIPT, "--texts", self.texts, "--labels", self.labels] + list(extra),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env
            )

    def line(self, out, name):
        return [l for l in out.splitlines() if l.split()[:1] == [name]][0].split()

    def test_table_values(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        t0, t1, t2, tous = (self.line(r.stdout, n) for n in ("0", "1", "2", "TOUS"))
        self.assertEqual(t0[1], "1")                    # un avis dans le theme 0
        self.assertEqual(t2[1], "2")                    # deux avis courts/espagnols dans le theme 2
        self.assertEqual(t2[7], "50%")                  # un des deux fait moins de 8 mots
        self.assertEqual(t2[9], "50%")                  # seul "llegó rápido" a des accents : "Muy bueno" n'en a pas (limite de l'indice)
        self.assertEqual(t0[8], "100.0%")               # "Five stars" est une mention d'etoiles
        self.assertEqual(t1[8], "0.0%")
        self.assertEqual(tous[1], "5")

    def test_samples_are_printed_only_when_asked(self):
        self.assertNotIn("LECTURE LOCALE", self.run_script().stdout)
        r = self.run_script("--theme", "2", "--samples", "2")
        self.assertIn("LECTURE LOCALE", r.stdout)
        self.assertIn("Excelente", r.stdout)

    def test_table_has_no_review_text(self):
        table = self.run_script().stdout
        for secret in ("dryer", "noise", "Excelente", "llegó"):
            self.assertNotIn(secret, table)


if __name__ == "__main__":
    unittest.main()
