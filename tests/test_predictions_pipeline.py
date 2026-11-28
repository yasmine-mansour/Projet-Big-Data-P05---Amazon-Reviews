"""Tests S6.2-S6.4 : modele de base, fine-tuning (petit modele aleatoire sur CPU), comparaison avec incertitude."""
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = lambda n: os.path.join(ROOT, "scripts", n)
WORDS = {"low": ["bad", "broken", "return"], "neutral": ["okay", "average", "fine"], "high": ["great", "love", "perfect"]}
FILL = ["the", "item", "it", "was", "very"]


def make_texts(path, n_products=30, per=12, seed=0):
    rnd = random.Random(seed)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in range(n_products):
            split = "train" if p % 3 != 2 else "val"
            for i in range(per):
                c = rnd.choice(["low", "neutral", "high"])
                body = " ".join(rnd.choices(FILL, k=3) + rnd.choices(WORDS[c], k=2))
                f.write("\t".join([f"k{p}_{i}", f"P{p}", split, "2023-01", "3.0", c, "", body]) + "\n")


def run(cmd):
    return subprocess.run([sys.executable] + cmd, capture_output=True, text=True, encoding="utf-8")


def preds(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n").split("\t") for l in f][1:]


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.texts = os.path.join(cls.tmp, "texts.tsv")
        make_texts(cls.texts)
        cls.out = os.path.join(cls.tmp, "pred")

    def test_1_baseline_writes_val_predictions_only(self):
        r = run([S("baseline_predictions.py"), "--texts", self.texts, "--name", "base", "--grid", "1,10", "--out-root", self.out])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = preds(os.path.join(self.out, "base", "val_predictions.tsv"))
        self.assertEqual(len(rows), 10 * 12)                                   # 10 produits de val x 12 avis
        self.assertTrue(all(r_[1] in {f"P{p}" for p in range(30) if p % 3 == 2} for r_ in rows))
        self.assertAlmostEqual(sum(float(x) for x in rows[0][4:]), 1.0, places=3)
        self.assertNotEqual(run([S("baseline_predictions.py"), "--texts", self.texts, "--name", "base",
                                 "--out-root", self.out]).returncode, 0)    # pas d'ecrasement

    def test_2_finetune_loop_learns_on_tiny_random_model(self):
        try:
            import torch
            from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
        except ImportError:
            self.skipTest("torch/transformers absents")
        d = os.path.join(self.tmp, "tiny")
        os.makedirs(d)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "."] + sorted({w for v in WORDS.values() for w in v} | set(FILL))
        with open(os.path.join(d, "vocab.txt"), "w") as f:
            f.write("\n".join(vocab) + "\n")
        BertTokenizerFast(os.path.join(d, "vocab.txt")).save_pretrained(d)
        torch.manual_seed(0)
        BertForSequenceClassification(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                                 num_attention_heads=2, intermediate_size=64, num_labels=3)).save_pretrained(d)
        r = run([S("finetune_polarity.py"), "--texts", self.texts, "--model", d, "--name", "ft", "--epochs", "6",
                 "--lr", "3e-3", "--batch", "16", "--max-len", "16", "--out-root", self.out])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(self.out, "ft", "log.json"), encoding="utf-8") as f:
            log = json.load(f)
        self.assertGreater(log["macro_f1_val"], 0.9)                           # la boucle apprend vraiment (hasard ~ 0,33)
        self.assertLess(log["epochs"][-1]["train_loss"], log["epochs"][0]["train_loss"])
        rows = preds(os.path.join(self.out, "ft", "val_predictions.tsv"))
        self.assertEqual([r_[0] for r_ in rows], [r_[0] for r_ in preds(os.path.join(self.out, "base", "val_predictions.tsv"))])

    def test_3_compare_identical_models_gives_zero_difference(self):
        p = os.path.join(self.out, "base", "val_predictions.tsv")
        r = run([S("compare_models.py"), "--baseline", f"a={p}", "--model", f"b={p}", "--tag", "t", "--reps", "200",
                 "--out-root", os.path.join(self.tmp, "cmp")])
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.tmp, "cmp", "t.json"), encoding="utf-8") as f:
            res = json.load(f)
        m = res["models"]["b"]
        self.assertEqual(m["diff_macro_f1_vs_base"], 0.0)
        self.assertEqual(m["diff_macro_f1_ci95"], [0.0, 0.0])
        self.assertEqual(res["products"], 10)

    def test_4_compare_detects_better_model_and_refuses_unpaired(self):
        base = os.path.join(self.tmp, "weak.tsv")
        good = preds(os.path.join(self.out, "base", "val_predictions.tsv"))
        with open(base, "w", encoding="utf-8", newline="\n") as f:
            f.write("review_key\tproduct\ty_true\ty_pred\tp_low\tp_neutral\tp_high\n")
            for r_ in good:                                                      # modele faible : predit toujours "high"
                f.write("\t".join(r_[:3] + ["high", "0", "0", "1"]) + "\n")
        ref = os.path.join(self.out, "base", "val_predictions.tsv")
        r = run([S("compare_models.py"), "--baseline", f"weak={base}", "--model", f"base={ref}", "--tag", "t2", "--reps", "300",
                 "--out-root", os.path.join(self.tmp, "cmp")])
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.tmp, "cmp", "t2.json"), encoding="utf-8") as f:
            m = json.load(f)["models"]["base"]
        self.assertGreater(m["diff_macro_f1_ci95"][0], 0)
        self.assertEqual(m["share_draws_better_than_base"], 1.0)
        short = os.path.join(self.tmp, "short.tsv")
        with open(short, "w", encoding="utf-8", newline="\n") as f:
            f.write("review_key\tproduct\ty_true\ty_pred\tp_low\tp_neutral\tp_high\n")
            f.write("\t".join(good[0][:4] + ["0", "0", "1"]) + "\n")
        r = run([S("compare_models.py"), "--baseline", f"a={ref}", "--model", f"b={short}", "--tag", "t3",
                 "--out-root", os.path.join(self.tmp, "cmp")])
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
