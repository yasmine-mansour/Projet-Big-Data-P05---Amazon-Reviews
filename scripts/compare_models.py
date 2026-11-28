#!/usr/bin/env python3
"""Comparaison de modeles avec incertitude : rééchantillonnage par PRODUITS (bootstrap) sur la validation (S6.4).

Les avis d'un meme produit ne sont pas independants : on tire donc des produits (avec remise), pas des avis.
Pour chaque modele : macro-F1 et F1 par classe avec intervalle a 95 %. Pour chaque modele contre la reference :
difference appariee (memes produits tires) avec intervalle, et part des tirages ou le modele fait mieux.
Usage : py scripts\\compare_models.py --baseline base=data\\predictions\\base_mid_masque\\val_predictions.tsv
        --model distil=data\\predictions\\ft_distilbert\\val_predictions.tsv --tag g3_mid
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_preds import CLASSES, read_predictions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(spec):
    name, path = spec.split("=", 1)
    return name, read_predictions(path)


def product_confusions(rows, products):
    """Matrice (produits, 3, 3) de confusion par produit."""
    idx = {p: i for i, p in enumerate(products)}
    c = np.zeros((len(products), 3, 3))
    for r in rows:
        c[idx[r[1]], CLASSES.index(r[2]), CLASSES.index(r[3])] += 1
    return c


def f1_from_conf(conf):
    """conf (..., 3, 3) -> F1 par classe (..., 3) ; classe absente -> 0."""
    tp = np.einsum("...ii->...i", conf)
    pred, true = conf.sum(-2), conf.sum(-1)
    return np.where(pred + true > 0, 2 * tp / np.maximum(pred + true, 1e-12), 0.0)


def ci(x):
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="nom=chemin de la reference")
    ap.add_argument("--model", action="append", required=True, help="nom=chemin (repetable)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "docs", "comparisons"))
    a = ap.parse_args()
    specs = [load(a.baseline)] + [load(m) for m in a.model]
    keys0 = [r[0] for r in specs[0][1]]
    for name, rows in specs[1:]:
        if [r[0] for r in rows] != keys0 or [r[2] for r in rows] != [r[2] for r in specs[0][1]]:
            raise SystemExit(f"{name} : avis ou classes reelles differents de la reference (comparaison non appariee)")
    products = sorted({r[1] for r in specs[0][1]})
    conf = {name: product_confusions(rows, products) for name, rows in specs}
    rng = np.random.default_rng(a.seed)
    counts = rng.multinomial(len(products), np.full(len(products), 1 / len(products)), size=a.reps)   # (reps, produits)
    boot = {n: f1_from_conf(np.tensordot(counts, c, axes=(1, 0))) for n, c in conf.items()}          # (reps, 3)
    point = {n: f1_from_conf(c.sum(0)) for n, c in conf.items()}
    res = {"tag": a.tag, "products": len(products), "reviews": len(keys0), "reps": a.reps, "seed": a.seed, "models": {}}
    base = specs[0][0]
    print(f"{len(keys0)} avis de validation, {len(products)} produits, {a.reps} tirages ; reference : {base}")
    for name, _ in specs:
        m = {"macro_f1": round(float(point[name].mean()), 4), "macro_f1_ci95": ci(boot[name].mean(1)),
             "f1_per_class": {c: round(float(point[name][i]), 4) for i, c in enumerate(CLASSES)},
             "f1_per_class_ci95": {c: ci(boot[name][:, i]) for i, c in enumerate(CLASSES)}}
        if name != base:
            d = boot[name].mean(1) - boot[base].mean(1)
            m["diff_macro_f1_vs_base"] = round(float(point[name].mean() - point[base].mean()), 4)
            m["diff_macro_f1_ci95"] = ci(d)
            m["share_draws_better_than_base"] = round(float((d > 0).mean()), 4)
            m["diff_per_class_ci95"] = {c: ci(boot[name][:, i] - boot[base][:, i]) for i, c in enumerate(CLASSES)}
            m["diff_per_class"] = {c: round(float(point[name][i] - point[base][i]), 4) for i, c in enumerate(CLASSES)}
        res["models"][name] = m
        print(f"\n{name}: macro-F1 {m['macro_f1']} IC95 {m['macro_f1_ci95']}")
        for c in CLASSES:
            print(f"   {c:<8} F1 {m['f1_per_class'][c]} IC95 {m['f1_per_class_ci95'][c]}")
        if name != base:
            print(f"   difference vs {base} : {m['diff_macro_f1_vs_base']:+} IC95 {m['diff_macro_f1_ci95']} ; "
                  f"meilleur dans {m['share_draws_better_than_base']:.1%} des tirages")
            for c in CLASSES:
                print(f"     {c:<8} diff {m['diff_per_class'][c]:+} IC95 {m['diff_per_class_ci95'][c]}")
    os.makedirs(a.out_root, exist_ok=True)
    path = os.path.join(a.out_root, a.tag + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("\nsortie :", path)


if __name__ == "__main__":
    main()
