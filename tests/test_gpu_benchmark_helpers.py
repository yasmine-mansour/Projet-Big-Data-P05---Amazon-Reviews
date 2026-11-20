"""Tests des fonctions utilitaires du test de vitesse GPU (sans GPU, sans modele)."""
import importlib.util
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    spec = importlib.util.spec_from_file_location("gpu_benchmark", os.path.join(ROOT, "scripts", "gpu_benchmark.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GpuBenchmarkHelpersTest(unittest.TestCase):
    def setUp(self):
        self.m = load()
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "texts.tsv")
        rows = [f"k{i}\tP{i % 7}\t{'train' if i % 5 else 'val'}\t2023-01\t5.0\thigh\tT{i}\tbody {i}" for i in range(200)]
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(rows) + "\n")

    def test_sample_is_random_not_first_lines_and_reproducible(self):
        a, n_train = self.m.read_train_texts(self.path, 20, 42)
        b, _ = self.m.read_train_texts(self.path, 20, 42)
        c, _ = self.m.read_train_texts(self.path, 20, 7)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 20)
        self.assertEqual(n_train, 160)
        first_lines = [f"T{i}. body {i}" for i in range(1, 21)]
        self.assertNotEqual(a, first_lines)

    def test_only_train_reviews_are_sampled(self):
        a, _ = self.m.read_train_texts(self.path, 200, 1)
        self.assertEqual(len(a), 160)

    def test_percentiles(self):
        p = self.m.percentiles(list(range(1, 101)))
        self.assertEqual(p["p50"], 51)
        self.assertEqual(p["p99"], 100)

    def test_gpu_state_never_raises(self):
        self.m.gpu_state()  # None si nvidia-smi absent : ne doit pas lever d'exception


if __name__ == "__main__":
    unittest.main()
