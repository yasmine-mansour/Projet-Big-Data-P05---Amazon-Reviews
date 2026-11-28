#!/usr/bin/env python3
"""Modele de base (TF-IDF + regression logistique) avec SAUVEGARDE des predictions de validation (S6.2).

Le C est choisi sur la validation parmi la grille ; seules les predictions de validation sont ecrites
(le test reste intact jusqu'a l'evaluation finale). Meme format que le fine-tuning : comparaison appariee possible.
Usage : py scripts\\baseline_predictions.py --texts data\\derived\\mid_masked\\texts.tsv --name base_mid_masque
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_preds import CLASSES, read_texts, write_predictions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--grid", default="1,3,10,30,100")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "predictions"))
    a = ap.parse_args()
    out = os.path.join(a.out_root, a.name)
    if os.path.exists(out):
        ap.error(f"Le dossier existe deja : {out}")
    rows = read_texts(a.texts)
    text = lambda r: (r[6] + " " + r[7]).strip()
    tr = [r for r in rows if r[2] == "train"]
    va = [r for r in rows if r[2] == "val"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr = vec.fit_transform([text(r) for r in tr])
    xva = vec.transform([text(r) for r in va])
    ytr = np.array([CLASSES.index(r[5]) for r in tr])
    yva = np.array([CLASSES.index(r[5]) for r in va])
    best, grid = None, []
    for c in [float(x) for x in a.grid.split(",")]:
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=1000).fit(xtr, ytr)
        proba = m.predict_proba(xva)
        f1 = f1_score(yva, proba.argmax(1), average="macro")
        grid.append({"C": c, "macro_f1_val": round(float(f1), 4)})
        print(f"C={c:<6} macro-F1 val = {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, c, proba)
    f1, c, proba = best
    write_predictions(os.path.join(out, "val_predictions.tsv"), [r[0] for r in va], [r[1] for r in va],
                      yva, proba.argmax(1), proba)
    per = f1_score(yva, proba.argmax(1), average=None)
    with open(os.path.join(out, "log.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"model": "tfidf_logreg", "texts": a.texts, "grid": grid, "best_C": c, "macro_f1_val": round(float(f1), 4),
                   "f1_per_class": dict(zip(CLASSES, [round(float(x), 4) for x in per])),
                   "train": len(tr), "val": len(va)}, f, indent=2)
        f.write("\n")
    print(f"meilleur C={c} ; macro-F1 val = {f1:.4f} ; par classe : " +
          ", ".join(f"{k} {v:.4f}" for k, v in zip(CLASSES, per)))
    print("sortie :", out)


if __name__ == "__main__":
    main()
