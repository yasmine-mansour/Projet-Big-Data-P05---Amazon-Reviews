"""Tests de la chaine d'embeddings avec l'encodeur factice (aucun telechargement, aucun GPU)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBED = os.path.join(ROOT, "scripts", "embed_reviews.py")
CHECK = os.path.join(ROOT, "scripts", "check_embeddings.py")
PREPARE = os.path.join(ROOT, "scripts", "prepare_silver.py")
TOY = os.path.join(ROOT, "tests", "toy", "toy_reviews.jsonl")


class EmbeddingsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        subprocess.run([sys.executable, PREPARE, TOY, "--level", "toy", "--rate", "1.0", "--out-root", self.tmp],
                       capture_output=True, text=True, check=True)
        self.texts = os.path.join(self.tmp, "toy_r10000", "texts.tsv")
        self.root = os.path.join(self.tmp, "emb")

    def embed(self, name="t1", *extra, check=True):
        cmd = [sys.executable, EMBED, "--texts", self.texts, "--name", name, "--model", "fake:dim=16",
               "--out-root", self.root] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, check=check)

    def test_embeddings_are_valid_and_checkable(self):
        self.embed()
        d = os.path.join(self.root, "t1")
        emb = np.load(os.path.join(d, "embeddings.npy"))
        self.assertEqual(emb.shape, (7, 16))
        self.assertEqual(emb.dtype, np.float16)
        r = subprocess.run([sys.executable, CHECK, d, "--texts", self.texts], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_no_user_id_or_text_in_outputs(self):
        self.embed()
        d = os.path.join(self.root, "t1")
        for n in ("index.tsv", "manifest.json"):
            with open(os.path.join(d, n), encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("TOY_USER", content)
            self.assertNotIn("fridge", content)

    def test_same_input_same_embeddings(self):
        self.embed("a")
        self.embed("b")
        hashes = []
        for name in ("a", "b"):
            with open(os.path.join(self.root, name, "manifest.json"), encoding="utf-8") as f:
                hashes.append(json.load(f)["outputs_sha256"])
        self.assertEqual(hashes[0], hashes[1])

    def test_refuses_to_overwrite(self):
        self.embed()
        self.assertNotEqual(self.embed(check=False).returncode, 0)

    def test_check_detects_corruption(self):
        self.embed()
        d = os.path.join(self.root, "t1")
        emb = np.load(os.path.join(d, "embeddings.npy"))
        emb[0, 0] = np.nan
        np.save(os.path.join(d, "embeddings.npy"), emb)
        r = subprocess.run([sys.executable, CHECK, d], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)

    def test_limit_draws_random_subset_reproducibly(self):
        self.embed("l1", "--limit", "3")
        self.embed("l2", "--limit", "3")
        contents = []
        for name in ("l1", "l2"):
            with open(os.path.join(self.root, name, "index.tsv"), encoding="utf-8") as f:
                contents.append(f.read())
        self.assertEqual(contents[0], contents[1])
        self.assertEqual(len(contents[0].splitlines()), 3)

if __name__ == "__main__":
    unittest.main()
