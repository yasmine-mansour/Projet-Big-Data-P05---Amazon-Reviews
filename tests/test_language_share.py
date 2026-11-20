"""Tests de l'heuristique de langue (S5)."""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    spec = importlib.util.spec_from_file_location("language_share", os.path.join(ROOT, "scripts", "language_share.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LanguageShareTest(unittest.TestCase):
    def setUp(self):
        self.m = load()
        with open(os.path.join(ROOT, "config", "stopwords_en.txt"), encoding="utf-8") as f:
            self.stop = set(f.read().split())

    def test_english_text_has_high_share(self):
        n, s = self.m.english_stopword_share("This is the best filter that I have ever bought for my fridge", self.stop)
        self.assertGreater(s, 0.3)
        self.assertEqual(self.m.classify(n, s, 8, 0.12), "anglais_probable")

    def test_spanish_text_is_flagged(self):
        n, s = self.m.english_stopword_share(
            "Excelente producto llego rapido funciona perfecto lo recomiendo mucho para la cocina", self.stop)
        self.assertLess(s, 0.12)
        self.assertEqual(self.m.classify(n, s, 8, 0.12), "non_anglais_probable")

    def test_short_text_is_undetermined(self):
        n, s = self.m.english_stopword_share("Muy bueno", self.stop)
        self.assertEqual(self.m.classify(n, s, 8, 0.12), "indetermine")

    def test_empty_text(self):
        self.assertEqual(self.m.english_stopword_share("", self.stop), (0, 0.0))

    def test_accented_words_are_kept_as_words(self):
        n, _ = self.m.english_stopword_share("está perfecto, funciona très bien", self.stop)
        self.assertEqual(n, 5)


if __name__ == "__main__":
    unittest.main()
