"""Tests du regroupement en themes sur un corpus synthetique : 4 themes anglais + 1 theme espagnol."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "theme_clustering.py")

TOPICS = [
    ("filter water cartridge fits install replacement clean fridge dispenser taste ice flow pressure seal tubing", 5.0),
    ("noisy loud motor vibration rattles humming buzzing squeaks grinding vibrates compressor fan clicking rumble thumping", 2.0),
    ("broke cracked leaking returned refund defective stopped dead failed warranty faulty damaged useless waste junk", 1.0),
    ("delivery shipping package arrived late box carrier tracking damaged delayed courier wrapped shipped days sealed", 3.0),
    ("excelente producto funciona perfecto llego rapido calidad recomiendo precio bueno gracias envio nuevo tamano facil instalar", 5.0),
]
FILLER = "the and it was very but for with this that".split()


def build_corpus(tmp, per_topic=120, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(len(TOPICS), dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    rows, embs = [], []
    n = 0
    for t, (words, base_rating) in enumerate(TOPICS):
        vocab = words.split()
        for _ in range(per_topic):
            v = centers[t] + rng.normal(scale=0.08, size=dim)
            embs.append(v / np.linalg.norm(v))
            body = list(rng.choice(vocab, size=9, replace=True))
            if t < 4:
                body += list(rng.choice(FILLER, size=5, replace=True))   # texte anglais : mots vides presents
            rng.shuffle(body)
            r = min(5.0, max(1.0, base_rating + rng.choice([-0.0, 0.0])))
            sp = rng.choice(["train", "val", "test"], p=[0.7, 0.15, 0.15])
            rows.append([f"k{n}", f"P{n % 40}", sp, "2023-01", f"{r:.1f}", "high", "T", " ".join(body)])
            n += 1
    return np.array(embs, dtype=np.float32), rows


def write_model(root, name, embs, rows, order=None):
    d = os.path.join(root, name)
    os.makedirs(d)
    idx = order if order is not None else range(len(rows))
    np.save(os.path.join(d, "embeddings.npy"), embs[list(idx)].astype(np.float16))
    with open(os.path.join(d, "index.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for i in idx:
            f.write("\t".join(rows[i][:6]) + "\n")


class ThemeClusteringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.emb_root = os.path.join(self.tmp, "emb")
        os.makedirs(self.emb_root)
        embs, rows = build_corpus(self.tmp)
        self.embs, self.rows = embs, rows
        write_model(self.emb_root, "m_a", embs, rows)
        self.texts = os.path.join(self.tmp, "texts.tsv")
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write("\t".join(r) + "\n")
        self.exp = os.path.join(self.tmp, "exp")

    def run_script(self, *extra, models=("m_a",)):
        cmd = [sys.executable, SCRIPT, "--models", *models, "--texts", self.texts, "--emb-root", self.emb_root,
               "--exp-dir", self.exp, "--themes-docs", os.path.join(self.tmp, "docs_themes"),
               "--themes-data", os.path.join(self.tmp, "data_themes"), "--seeds", "2",
               "--silhouette-sample", "200"] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True)

    def log(self):
        files = [f for f in os.listdir(self.exp) if f.endswith("_themes_grid.json")]
        with open(os.path.join(self.exp, sorted(files)[-1]), encoding="utf-8") as f:
            return json.load(f)

    def test_well_separated_themes_are_stable_coherent_and_language_cluster_is_found(self):
        r = self.run_script("--k-grid", "5", "3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = {x["k"]: x for x in self.log()["results"]}
        self.assertGreater(res[5]["stability_ari_train_mean"], 0.9)
        self.assertGreater(res[5]["coherence_npmi_mean"], 0.2)
        self.assertGreater(res[5]["coherence_npmi_val_mean"], 0.2)      # reference non vue lors du choix des termes
        self.assertIsNone(res[5]["coherence_npmi_within_cluster_mean_diagnostic"])
        self.assertLess(res[5]["largest_cluster_share"], 0.4)
        self.assertEqual(len(res[5]["language_dominated_clusters"]), 1)
        self.assertGreater(res[5]["share_of_non_english_in_those_clusters"], 0.9)
        self.assertGreater(res[5]["rating_variance_explained_val"], 0.8)
        self.assertGreaterEqual(res[5]["product_nmi_train"], 0.0)
        self.assertLess(res[5]["product_nmi_train"], 0.2)   # les produits du corpus synthetique n'ont aucun lien avec les themes

    def test_dump_writes_terms_and_assignments_without_review_text(self):
        r = self.run_script("--k-grid", "5", "--dump", "m_a:5")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        terms = os.path.join(self.tmp, "docs_themes", "m_a_k5_terms.txt")
        with open(terms, encoding="utf-8") as f:
            content = f.read()
        self.assertIn("water", content)
        labels = os.path.join(self.tmp, "data_themes", "m_a_k5", "labels.tsv")
        with open(labels, encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(len(lines), len(self.rows))
        self.assertTrue(all(len(l.split("\t")) == 3 for l in lines))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "data_themes", "m_a_k5", "centroids.npy")))

    def test_within_cluster_diagnostic_is_optional(self):
        r = self.run_script("--k-grid", "5", "--also-within-cluster")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNotNone(self.log()["results"][0]["coherence_npmi_within_cluster_mean_diagnostic"])
    
    def test_dump_refuses_to_overwrite(self):
        self.assertEqual(self.run_script("--k-grid", "5", "--dump", "m_a:5").returncode, 0)
        self.assertNotEqual(self.run_script("--k-grid", "5", "--dump", "m_a:5").returncode, 0)

    def test_refuses_models_with_different_review_order(self):
        order = list(range(len(self.rows)))[::-1]
        write_model(self.emb_root, "m_b", self.embs, self.rows, order=order)
        r = self.run_script("--k-grid", "5", models=("m_a", "m_b"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("differe", r.stdout + r.stderr)

    def test_two_models_are_compared_in_one_log(self):
        write_model(self.emb_root, "m_c", self.embs, self.rows)
        r = self.run_script("--k-grid", "4", models=("m_a", "m_c"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual({x["model"] for x in self.log()["results"]}, {"m_a", "m_c"})


if __name__ == "__main__":
    unittest.main()
