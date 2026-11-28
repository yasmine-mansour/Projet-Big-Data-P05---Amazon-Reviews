"""Tests du test d'intrus : generation, repetition, annotation par entree standard, notation."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "intrusion_test.py")
N_THEMES, PER_THEME = 4, 60


def build_inputs(tmp):
    sentences = os.path.join(tmp, "sentences.tsv")
    labels = os.path.join(tmp, "labels.tsv")
    products = {}
    with open(sentences, "w", encoding="utf-8", newline="\n") as fs, \
            open(labels, "w", encoding="utf-8", newline="\n") as fl:
        for t in range(N_THEMES):
            for i in range(PER_THEME):
                sid = f"r{t}_{i}_0"
                product = f"P{(t * PER_THEME + i) % 50}"
                products[sid] = product
                fs.write("\t".join([sid, product, "val", "2023-01", "4.0", "high", "",
                                    f"theme{t} mot{i % 9} alpha beta gamma"]) + "\n")
                fl.write(f"{sid}\tval\t{t}\n")
    return sentences, labels, products


class IntrusionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sentences, self.labels, self.products = build_inputs(self.tmp)
        self.root = os.path.join(self.tmp, "annotation")

    def run_cmd(self, *args, stdin=None, check=True):
        r = subprocess.run([sys.executable, SCRIPT, *args], input=stdin, capture_output=True, text=True, encoding="utf-8")
        if check:
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r

    def make(self, session=1, check=True):
        return self.run_cmd("make", "--name", "cfg", "--root", self.root, "--sentences", self.sentences,
                            "--labels", self.labels, "--session", str(session), "--items-per-theme", "3",
                            "--seed", "1", check=check)

    def repeat(self, session=2):
        return self.run_cmd("repeat", "--name", "cfg", "--root", self.root, "--sentences", self.sentences,
                            "--from-session", "1", "--session", str(session))

    def load(self, kind, session):
        with open(os.path.join(self.root, "cfg", f"{kind}_session{session}.json"), encoding="utf-8") as f:
            return json.load(f)

    def answer_all(self, session, mode):
        key = self.load("key", session)["items"]
        path = os.path.join(self.root, "cfg", f"answers_session{session}.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("item_id\tanswer\tseconds\ttimestamp_utc\n")
            for e in key:
                letter = e["intruder_letter"] if mode == "perfect" else "?"
                f.write(f"{e['item_id']}\t{letter}\t5.0\tx\n")

    def score(self, sessions, out_name):
        out_dir = os.path.join(self.tmp, out_name)
        self.run_cmd("score", "--name", "cfg", "--root", self.root, "--sessions", *[str(s) for s in sessions],
                     "--out-dir", out_dir)
        with open(os.path.join(out_dir, os.listdir(out_dir)[0]), encoding="utf-8") as f:
            return json.load(f)

    def test_make_builds_valid_hidden_items(self):
        self.make()
        items, key = self.load("items", 1)["items"], self.load("key", 1)["items"]
        self.assertEqual(len(items), N_THEMES * 3)
        used = set()
        for it, k in zip(items, key):
            self.assertEqual(len(it["options"]), 6)
            self.assertNotIn("theme", it)                       # ce que tu vois ne contient pas la reponse
            self.assertIn(k["intruder_letter"], "ABCDEF")
            self.assertNotEqual(k["theme"], k["intruder_theme"])
            self.assertEqual(len({self.products[s] for s in k["option_sids"]}), 6)   # 6 produits distincts
            self.assertFalse(used & set(k["option_sids"]))      # aucune phrase reutilisee
            used |= set(k["option_sids"])

    def test_make_refuses_to_overwrite(self):
        self.make()
        self.assertNotEqual(self.make(check=False).returncode, 0)

    def test_repeat_keeps_the_same_items_in_new_order(self):
        self.make()
        self.repeat()
        k1 = {e["uid"]: e for e in self.load("key", 1)["items"]}
        k2 = {e["uid"]: e for e in self.load("key", 2)["items"]}
        self.assertEqual(set(k1), set(k2))
        for uid, e in k2.items():
            self.assertEqual(e["intruder_sid"], k1[uid]["intruder_sid"])
            self.assertEqual(set(e["option_sids"]), set(k1[uid]["option_sids"]))
            self.assertEqual(e["option_sids"]["ABCDEF".index(e["intruder_letter"])], e["intruder_sid"])

    def test_annotate_saves_each_answer_and_resumes(self):
        self.make()
        args = ["annotate", "--name", "cfg", "--root", self.root, "--session", "1"]
        self.run_cmd(*args, stdin="a\nB\nq\n")
        path = os.path.join(self.root, "cfg", "answers_session1.tsv")
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual([l.split("\t")[:2] for l in lines[1:]], [["1", "A"], ["2", "B"]])
        self.run_cmd(*args, stdin="C\n")                        # reprise : fin de l'entree = quitter apres l'item 3
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual([l.split("\t")[0] for l in lines[1:]], ["1", "2", "3"])

    def test_score_perfect_and_unknown_answers(self):
        self.make()
        self.repeat()
        self.answer_all(1, "perfect")
        self.answer_all(2, "unknown")
        perfect = self.score([1], "out_perfect")["sessions"][0]
        unknown = self.score([2], "out_unknown")["sessions"][0]
        self.assertEqual(perfect["accuracy"], 1.0)
        self.assertEqual(perfect["answered"], N_THEMES * 3)
        self.assertEqual(unknown["accuracy"], 0.0)
        self.assertEqual(unknown["unknown"], N_THEMES * 3)

    def test_agreement_between_two_perfect_sessions(self):
        self.make()
        self.repeat()
        self.answer_all(1, "perfect")
        self.answer_all(2, "perfect")
        result = self.score([1, 2], "out_agreement")
        agr = result["agreement"]
        self.assertEqual(agr["common_items"], N_THEMES * 3)
        self.assertEqual(agr["same_chosen_sentence_share"], 1.0)
        self.assertNotIn("alpha beta", json.dumps(result))      # aucun texte de phrase dans le journal


if __name__ == "__main__":
    unittest.main()
