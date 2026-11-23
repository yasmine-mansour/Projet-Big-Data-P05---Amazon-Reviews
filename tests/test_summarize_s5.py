"""Test du resume de la semaine 5 : il lit les journaux des autres scripts et n'ecrit jamais de texte d'avis."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARIZE = os.path.join(ROOT, "scripts", "summarize_s5.py")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_embeddings(root, name, seed, noise):
    d = os.path.join(root, name)
    os.makedirs(d)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5, 8)).astype("float32")
    if noise:
        base = base + np.random.default_rng(seed).normal(scale=noise, size=base.shape).astype("float32")
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    np.save(os.path.join(d, "embeddings.npy"), base.astype("float16"))
    with open(os.path.join(d, "index.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for i in range(5):
            f.write(f"k{i}\tP{i}\ttrain\t2023-01\t5.0\thigh\n")
    man = {"name": name, "model": "fake:dim=8", "device": "cpu", "n_reviews": 5, "dim": 8, "batch_size": 64,
           "max_seq_length": 128, "fp16_inference": False, "reviews_per_second": 100.0, "elapsed_seconds": 0.1,
           "peak_gpu_memory_mb": None, "texts_sha256": "a" * 64, "versions": {"python": "3.13"},
           "outputs_sha256": {n: sha(os.path.join(d, n)) for n in ("embeddings.npy", "index.tsv")}}
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f)


class SummarizeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.emb_root = os.path.join(self.tmp, "emb")
        self.exp = os.path.join(self.tmp, "exp")
        self.pipe = os.path.join(self.tmp, "pipe")
        for d in (self.emb_root, self.exp, self.pipe):
            os.makedirs(d)
        write_embeddings(self.emb_root, "rep_a", 1, 0.0)
        write_embeddings(self.emb_root, "rep_b", 2, 0.01)
        self.texts = os.path.join(self.tmp, "texts.tsv")
        with open(self.texts, "w", encoding="utf-8", newline="\n") as f:
            for i in range(5):
                f.write(f"k{i}\tP{i}\ttrain\t2023-01\t5.0\thigh\tSECRET TITLE\tSECRET BODY TEXT\n")
        with open(os.path.join(self.exp, "20261115T000000Z_gpu_benchmark.json"), "w", encoding="utf-8") as f:
            json.dump({"gpu": "FAKE GPU", "sample_size": 10, "versions": {"torch": "x"},
                       "initial_gpu_state": {"temp_c": 50.0}, "final_gpu_state": {"temp_c": 70.0},
                       "token_length_percentiles": {"p50": 40, "p95": 200},
                       "embedding_benchmark": [{"model": "a/b", "dtype": "fp16", "max_seq_length": 128, "batch_size": 64,
                                                "status": "ok", "reviews_per_second": 900.0, "peak_gpu_mb": 300.0,
                                                "gpu_after": {"temp_c": 70.0, "power_w": 35.0, "sm_clock_mhz": 1500.0}},
                                               {"model": "a/b", "dtype": "fp32", "max_seq_length": 256, "batch_size": 128,
                                                "status": "OOM"}]}, f)
        with open(os.path.join(self.exp, "20261115T000100Z_language_share.json"), "w", encoding="utf-8") as f:
            json.dump({"threshold": 0.12, "min_words": 8, "reviews": 100, "undetermined": 10, "determinable": 90,
                       "non_english_probable": 9, "share_non_english": 0.1, "per_split": {"train": {"indetermine": 10}},
                       "histogram": {"[0.00,0.05)": 5}}, f)
        with open(os.path.join(self.exp, "20261115T000200Z_base_x.json"), "w", encoding="utf-8") as f:
            json.dump({"split_sizes": {"train": 10}, "class_distribution": {}, "seed": 42, "final_test_evaluated": False,
                       "versions": {}, "results": {"majority": {"val": {"macro_f1": 0.288}},
                                                   "tfidf_logreg": {"grid": [{"C": 1.0, "class_weight": None, "val_macro_f1": 0.65}],
                                                                    "best": {"C": 1.0, "class_weight": None},
                                                                    "val": {"macro_f1": 0.65, "per_class": {"low": {"f1-score": 0.8}},
                                                                            "confusion_matrix_rows_true_cols_pred": {"labels": ["low"], "matrix": [[1]]}}}}}, f)
        with open(os.path.join(self.pipe, "run_t.json"), "w", encoding="utf-8") as f:
            json.dump({"tag": "run_t", "mode": "sequentiel", "final_status": "VALID", "total_seconds": 40.0,
                       "steps": [{"step": "MR1", "status": "VALID", "seconds": 12.0}],
                       "observed_concurrency": {"yarn_samples": 3}}, f)

    def run_summary(self, *extra):
        cmd = [sys.executable, SUMMARIZE, "--exp-dir", self.exp, "--pipeline-dir", self.pipe, "--emb-root", self.emb_root,
               "--embeddings", "rep_a", "--repro", "rep_a", "rep_b", "--texts", self.texts] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_summary_contains_all_sections_and_no_review_text(self):
        r = self.run_summary()
        self.assertEqual(r.returncode, 0, r.stderr)
        for token in ("TEST DE VITESSE GPU", "FAKE GPU", "OOM", "PART D'AVIS NON ANGLAIS", "rep_a", "cosinus min",
                      "meme index : True", "OK : embeddings coherents", "MODELES DE BASE", "macro-F1 val = 0.65",
                      "ORCHESTRATION", "run_t"):
            self.assertIn(token, r.stdout)
        self.assertNotIn("SECRET", r.stdout)

    def test_out_file_written_once_never_overwritten(self):
        out = os.path.join(self.tmp, "logs", "envoi.txt")
        self.assertEqual(self.run_summary("--out", out).returncode, 0)
        self.assertTrue(os.path.isfile(out))
        with open(out, encoding="utf-8") as f:
            self.assertNotIn("SECRET", f.read())
        self.assertNotEqual(self.run_summary("--out", out).returncode, 0)

    def test_missing_inputs_do_not_crash(self):
        empty = os.path.join(self.tmp, "vide")
        os.makedirs(empty)
        r = subprocess.run([sys.executable, SUMMARIZE, "--exp-dir", empty, "--pipeline-dir", empty,
                            "--emb-root", empty], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("aucun journal", r.stdout)

    def test_theme_grid_journals_do_not_break_the_baselines_section(self):
        with open(os.path.join(self.exp, "20261115T000300Z_themes_grid.json"), "w", encoding="utf-8") as f:
            json.dump({"results": [{"model": "m", "k": 10}]}, f)      # ici "results" est une LISTE
        r = self.run_summary()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MODELES DE BASE", r.stdout)


    def test_does_not_modify_existing_files(self):
        before = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f))
                  for dp, _d, fs in os.walk(self.tmp) for f in fs}
        self.run_summary()
        after = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f))
                 for dp, _d, fs in os.walk(self.tmp) for f in fs}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
