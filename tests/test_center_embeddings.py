"""Tests du centrage des embeddings par produit."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "center_embeddings.py")
CHECK = os.path.join(ROOT, "scripts", "check_embeddings.py")


def load():
    spec = importlib.util.spec_from_file_location("center_embeddings", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_source(root, name="src", n_products=6, per_topic=15, dim=16, offset_scale=2.0, seed=0):
    """3 themes communs a tous les produits + un decalage propre a chaque produit (la 'categorie')."""
    rng = np.random.default_rng(seed)
    topics = rng.normal(size=(3, dim))
    offsets = rng.normal(size=(n_products, dim)) * offset_scale
    rows, vecs, topic_ids = [], [], []
    n = 0
    for p in range(n_products):
        for t in range(3):
            for _ in range(per_topic):
                v = topics[t] + offsets[p] + rng.normal(scale=0.2, size=dim)
                vecs.append(v / np.linalg.norm(v))
                rows.append([f"k{n}", f"P{p}", "train", "2023-01", "5.0", "high"])
                topic_ids.append(t)
                n += 1
    d = os.path.join(root, name)
    os.makedirs(d)
    emb = np.array(vecs, dtype=np.float32)
    np.save(os.path.join(d, "embeddings.npy"), emb.astype(np.float16))
    with open(os.path.join(d, "index.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write("\t".join(r) + "\n")
    man = {"name": name, "model": "fake:dim=16", "device": "cpu", "n_reviews": len(rows), "dim": dim, "batch_size": 64,
           "max_seq_length": 128, "fp16_inference": False, "reviews_per_second": 1.0, "elapsed_seconds": 1.0,
           "peak_gpu_memory_mb": None, "texts_sha256": "a" * 64, "versions": {}, "outputs_sha256": {}}
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f)
    return emb, np.array([r[1] for r in rows]), np.array(topic_ids)


def cross_product_same_topic_cosine(emb, products, topics):
    sims = []
    for t in range(3):
        idx = np.where(topics == t)[0]
        e, p = emb[idx], products[idx]
        s = e @ e.T
        mask = p[:, None] != p[None, :]
        sims.append(s[mask].mean())
    return float(np.mean(sims))


class CenterEmbeddingsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.emb, self.products, self.topics = make_source(self.tmp)

    def run_script(self, *extra, name="out"):
        return subprocess.run([sys.executable, SCRIPT, "--source", "src", "--name", name, "--emb-root", self.tmp] + list(extra),
                              capture_output=True, text=True)

    def test_centering_brings_same_topic_texts_of_different_products_closer(self):
        self.assertEqual(self.run_script().returncode, 0)
        out = np.load(os.path.join(self.tmp, "out", "embeddings.npy")).astype(np.float32)
        before = cross_product_same_topic_cosine(self.emb, self.products, self.topics)
        after = cross_product_same_topic_cosine(out, self.products, self.topics)
        self.assertGreater(after, before + 0.3)

    def test_output_is_valid_and_checkable(self):
        self.run_script()
        d = os.path.join(self.tmp, "out")
        out = np.load(os.path.join(d, "embeddings.npy"))
        self.assertEqual(out.dtype, np.float16)
        self.assertEqual(out.shape, self.emb.shape)
        r = subprocess.run([sys.executable, CHECK, d], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        self.assertEqual(man["centered_from"], "src")
        self.assertIn("centrage par produit", man["model"])

    def test_huge_tau_leaves_embeddings_almost_unchanged(self):
        self.run_script("--tau", "1e9")
        out = np.load(os.path.join(self.tmp, "out", "embeddings.npy")).astype(np.float32)
        cos = (out * self.emb).sum(axis=1)
        self.assertGreater(cos.min(), 0.99)

    def test_index_is_copied_and_no_overwrite(self):
        self.run_script()
        with open(os.path.join(self.tmp, "src", "index.tsv"), encoding="utf-8") as a, \
                open(os.path.join(self.tmp, "out", "index.tsv"), encoding="utf-8") as b:
            self.assertEqual(a.read(), b.read())
        self.assertNotEqual(self.run_script().returncode, 0)

    def test_single_text_group_is_safe(self):
        mod = load()
        emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
        out, stats = mod.center_by_group(emb, np.array(["A", "B", "C"]), 20.0)
        self.assertTrue(np.isfinite(out).all())
        self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1.0, places=5)
        self.assertEqual(stats["groups"], 3)


if __name__ == "__main__":
    unittest.main()
