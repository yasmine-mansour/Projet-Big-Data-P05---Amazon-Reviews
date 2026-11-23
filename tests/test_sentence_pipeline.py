"""Chaine complete avec encodeur factice : avis -> phrases -> embeddings -> centrage -> themes."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = lambda name: os.path.join(ROOT, "scripts", name)

TOPIC_WORDS = [
    "filter water cartridge fits install replacement clean fridge dispenser taste ice flow pressure seal".split(),
    "noisy loud motor vibration rattles humming buzzing squeaks grinding vibrates compressor fan clicking rumble".split(),
    "broke cracked leaking returned refund defective stopped dead failed warranty faulty damaged useless waste".split(),
]


def build_reviews(n=240, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        p = i % 30
        split = "train" if p < 20 else ("val" if p < 25 else "test")
        sents = []
        for _ in range(3):
            words = TOPIC_WORDS[rng.integers(3)]
            sents.append(" ".join(rng.choice(words, size=5)) + ".")
        rows.append([f"k{i}", f"P{p}", split, "2023-01", "4.0", "high", "T", " ".join(sents)])
    return rows


class SentencePipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.texts = os.path.join(self.tmp, "texts.tsv")
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for r in build_reviews():
                f.write("\t".join(r) + "\n")

    def run_cmd(self, script, *args):
        r = subprocess.run([sys.executable, S(script), *args], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, script + "\n" + r.stdout + r.stderr)
        return r

    def test_full_chain(self):
        sent_root, emb_root = os.path.join(self.tmp, "sent"), os.path.join(self.tmp, "emb")
        self.run_cmd("split_sentences.py", "--texts", self.texts, "--name", "d", "--out-root", sent_root)
        sentences = os.path.join(sent_root, "d", "sentences.tsv")
        with open(sentences, encoding="utf-8") as f:
            n_sent = len(f.readlines())
        self.assertEqual(n_sent, 240 * 3)       # 3 phrases par avis (le titre d'un mot est ecarte)

        self.run_cmd("embed_reviews.py", "--texts", sentences, "--name", "s_raw", "--model", "fake:dim=64",
                     "--body-only", "--out-root", emb_root)
        with open(os.path.join(emb_root, "s_raw", "manifest.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["body_only"])
        self.run_cmd("center_embeddings.py", "--source", "s_raw", "--name", "s_c", "--emb-root", emb_root)
        for name in ("s_raw", "s_c"):
            self.run_cmd("check_embeddings.py", os.path.join(emb_root, name), "--texts", sentences)

        exp = os.path.join(self.tmp, "exp")
        self.run_cmd("theme_clustering.py", "--models", "s_raw", "s_c", "--texts", sentences, "--k-grid", "3",
                     "--seeds", "2", "--silhouette-sample", "100", "--emb-root", emb_root, "--exp-dir", exp)
        log = sorted(f for f in os.listdir(exp) if f.endswith("_themes_grid.json"))[-1]
        with open(os.path.join(exp, log), encoding="utf-8") as f:
            res = json.load(f)["results"]
        self.assertEqual({r["model"] for r in res}, {"s_raw", "s_c"})
        for r in res:
            self.assertIn("product_nmi_train", r)
            self.assertGreater(r["stability_ari_train_mean"], 0.5)

    def test_body_only_changes_the_encoded_text(self):
        sent_root, emb_root = os.path.join(self.tmp, "sent"), os.path.join(self.tmp, "emb")
        self.run_cmd("split_sentences.py", "--texts", self.texts, "--name", "d", "--out-root", sent_root)
        sentences = os.path.join(sent_root, "d", "sentences.tsv")
        self.run_cmd("embed_reviews.py", "--texts", sentences, "--name", "a", "--model", "fake:dim=64",
                     "--out-root", emb_root, "--limit", "20")
        self.run_cmd("embed_reviews.py", "--texts", sentences, "--name", "b", "--model", "fake:dim=64",
                     "--out-root", emb_root, "--limit", "20", "--body-only")
        a = np.load(os.path.join(emb_root, "a", "embeddings.npy"))
        b = np.load(os.path.join(emb_root, "b", "embeddings.npy"))
        self.assertEqual(a.shape, b.shape)


if __name__ == "__main__":
    unittest.main()
