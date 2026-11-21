#!/usr/bin/env python3
"""Modeles de base (S3) : classe majoritaire et TF-IDF + regression logistique.

Tache : predire la classe de notation (low / neutral / high) d'un avis a partir de son texte.
Les classes derivent des etoiles : ce sont des etiquettes proxy, pas un sentiment prouve.

Protocole :
  - entree : texts.tsv du silver v2 (decoupage train/val/test deja fixe par produit) ;
  - le vectoriseur et le modele sont ajustes sur train UNIQUEMENT ;
  - le choix des hyperparametres se fait sur val ; test n'est utilise qu'avec --final ;
  - metrique principale : macro-F1 ; on rapporte aussi precision/rappel/F1 par classe et la matrice de confusion ;
  - chaque execution ecrit un journal JSON (empreinte des donnees, parametres, graine, versions, resultats).

Exemples :
  py scripts\\baselines.py --texts data\\silver\\dev2_r00200\\texts.tsv --name base_dev2
  py scripts\\baselines.py --texts data\\silver\\dev2_r00200\\texts.tsv --name base_dev2_final --final
"""
import argparse
import collections
import csv
import datetime
import hashlib
import itertools
import json
import os
import platform
import sys

LABELS = ["low", "neutral", "high"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    data = {"train": ([], []), "val": ([], []), "test": ([], [])}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {path} : {len(row)} colonnes")
            split, label, title, body = row[2], row[5], row[6], row[7]
            texts, labels = data[split]
            texts.append((title + ". " + body).strip())
            labels.append(label)
    return data


def metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "per_class": {c: {k: round(rep[c][k], 4) for k in ("precision", "recall", "f1-score")} | {"support": int(rep[c]["support"])}
                      for c in LABELS},
        "confusion_matrix_rows_true_cols_pred": {"labels": LABELS,
                                                  "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "experiments"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final", action="store_true", help="evalue AUSSI sur test (une seule fois, a la fin)")
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")

    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    data = load(a.texts)
    (xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
    if not xtr or not xva:
        raise SystemExit("train et val doivent etre non vides (lot trop petit ?)")
    dist = {s: dict(collections.Counter(data[s][1])) for s in data}
    print("effectifs :", {s: len(data[s][0]) for s in data})
    print("classes   :", dist)

    results = {}
    majority = collections.Counter(ytr).most_common(1)[0][0]
    results["majority"] = {"class": majority, "val": metrics(yva, [majority] * len(yva))}
    print(f"majoritaire ({majority}) : macro-F1 val = {results['majority']['val']['macro_f1']}")

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
    Xtr = vec.fit_transform(xtr)          # ajuste sur train uniquement
    Xva, Xte = vec.transform(xva), vec.transform(xte)

    grid, best = [], None
    for c, cw in itertools.product([0.1, 1.0, 10.0, 30.0, 100.0], [None, "balanced"]):
        clf = LogisticRegression(C=c, class_weight=cw, max_iter=1000, random_state=a.seed)
        clf.fit(Xtr, ytr)
        m = metrics(yva, clf.predict(Xva))
        grid.append({"C": c, "class_weight": cw, "val_macro_f1": m["macro_f1"]})
        print(f"LR C={c:<5} class_weight={str(cw):<8} macro-F1 val = {m['macro_f1']}")
        if best is None or m["macro_f1"] > best[0]:
            best = (m["macro_f1"], c, cw, clf, m)
    results["tfidf_logreg"] = {"grid": grid, "best": {"C": best[1], "class_weight": best[2]}, "val": best[4]}
    c_values = sorted({g["C"] for g in grid})
    results["tfidf_logreg"]["best_c_at_grid_edge"] = best[1] in (c_values[0], c_values[-1])
    if results["tfidf_logreg"]["best_c_at_grid_edge"]:
        print("ATTENTION : le meilleur C est au bord de la grille : elargis-la avant de conclure.")

    if a.final:
        if not xte:
            raise SystemExit("test est vide : --final impossible")
        pred = best[3].predict(Xte)
        results["tfidf_logreg"]["test"] = metrics(yte, pred)
        results["majority"]["test"] = metrics(yte, [majority] * len(yte))
        print(f"TEST (final) : macro-F1 = {results['tfidf_logreg']['test']['macro_f1']}")

    os.makedirs(a.out, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(a.out, f"{stamp}_{a.name}.json")
    if os.path.exists(path):
        raise SystemExit(f"Journal deja existant : {path}")
    log = {
        "name": a.name, "created_utc": stamp, "task": "polarite de notation (low/neutral/high), etiquettes proxy",
        "texts_file": os.path.basename(a.texts), "texts_sha256": sha256_file(a.texts),
        "seed": a.seed, "final_test_evaluated": bool(a.final),
        "split_sizes": {s: len(data[s][0]) for s in data}, "class_distribution": dist,
        "vectorizer": {"type": "TfidfVectorizer", "ngram_range": [1, 2], "min_df": 2,
                       "max_features": 200000, "sublinear_tf": True},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "results": results,
    }
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("journal :", path)


if __name__ == "__main__":
    main()
