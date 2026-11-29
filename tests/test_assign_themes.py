"""Tests de l'application de centres de themes geles (corpus synthetique : 3 themes communs + un decalage par produit)."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "assign_themes.py")
CENTER = os.path.join(ROOT, "scripts", "center_embeddings.py")
HAVE_SKLEARN = importlib.util.find_spec("sklearn") is not None


def load_center():
    spec = importlib.util.spec_from_file_location("center_embeddings", CENTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(tmp, n_products=40, per_product=30, dim=16, k=3, tau=20.0, seed=0):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    topics = rng.normal(size=(k, dim)) * 2.0
    offsets = rng.normal(size=(n_products, dim)) * 1.0
    vecs, rows = [], []
    for p in range(n_products):
        for i in range(per_product):
            v = topics[i % k] + offsets[p] + rng.normal(scale=0.2, size=dim)
            vecs.append(v / np.linalg.norm(v))
            rows.append([f"s{p}_{i}", f"P{p}", "val" if p % 5 == 0 else "train", "2023-01", "4.0", "high"])
    raw = np.array(vecs, dtype=np.float32).astype(np.float16)
    d = os.path.join(tmp, "emb", "raw")
    os.makedirs(d)
    np.save(os.path.join(d, "embeddings.npy"), raw)
    with open(os.path.join(d, "index.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write("\t".join(r) + "\n")
    products = np.array([r[1] for r in rows])
    centered, _ = load_center().center_by_group(raw.astype(np.float32), products, tau)
    c16 = centered.astype(np.float16).astype(np.float32)
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(c16)
    cpath = os.path.join(tmp, "centroids.npy")
    np.save(cpath, km.cluster_centers_.astype(np.float32))
    ref = os.path.join(tmp, "ref_labels.tsv")
    with open(ref, "w", encoding="utf-8", newline="\n") as f:
        for r, lb in zip(rows, km.predict(c16)):
            f.write(f"{r[0]}\t{r[2]}\t{int(lb)}\n")
    return cpath, ref, len(rows)


@unittest.skipUnless(HAVE_SKLEARN, "scikit-learn requis")
class AssignThemesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cpath, self.ref, self.n = build(self.tmp)

    def run_assign(self, name, *extra, centroids=None):
        cmd = [sys.executable, SCRIPT, "--emb", "raw", "--centroids", centroids or self.cpath, "--tau", "20", "--name", name,
               "--emb-root", os.path.join(self.tmp, "emb"), "--out-root", os.path.join(self.tmp, "themes")] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    def labels(self, name):
        with open(os.path.join(self.tmp, "themes", name, "labels.tsv"), encoding="utf-8") as f:
            return f.read()

    def test_reproduces_the_original_assignment(self):
        r = self.run_assign("a", "--check-against", self.ref, "--min-agreement", "0.99")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(self.tmp, "themes", "a", "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.assertGreaterEqual(m["agreement_with_reference"]["share"], 0.99)
        self.assertEqual(sum(m["per_theme_counts"].values()), self.n)

    def test_labels_file_format_and_split_column(self):
        self.run_assign("f")
        lines = self.labels("f").splitlines()
        self.assertEqual(len(lines), self.n)
        first = lines[0].split("\t")
        self.assertEqual((len(first), first[0], first[1]), (3, "s0_0", "val"))

    def test_result_does_not_depend_on_chunk_size(self):
        self.run_assign("c1", "--chunk", "7")
        self.run_assign("c2", "--chunk", "100000")
        self.assertEqual(self.labels("c1"), self.labels("c2"))

    def test_refuses_overwrite_and_wrong_dimension(self):
        self.assertEqual(self.run_assign("o").returncode, 0)
        self.assertNotEqual(self.run_assign("o").returncode, 0)
        bad = os.path.join(self.tmp, "bad_centroids.npy")
        np.save(bad, np.zeros((3, 5), dtype=np.float32))
        self.assertNotEqual(self.run_assign("d", centroids=bad).returncode, 0)

    def test_low_agreement_returns_failure_code_but_writes_outputs(self):
        shuffled = os.path.join(self.tmp, "shuffled.tsv")
        with open(self.ref, encoding="utf-8") as f, open(shuffled, "w", encoding="utf-8", newline="\n") as g:
            for line in f:
                sid, split, lb = line.rstrip("\n").split("\t")
                g.write(f"{sid}\t{split}\t{(int(lb) + 1) % 3}\n")
        r = self.run_assign("s", "--check-against", shuffled, "--min-agreement", "0.97")
        self.assertEqual(r.returncode, 1)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "themes", "s", "labels.tsv")))


if __name__ == "__main__":
    unittest.main()
