#!/usr/bin/env python3
"""T11 - aucune fuite d'information entre train, val et test (texts.tsv).

Verifie : 8 colonnes par ligne ; jeux valides ; un produit n'apparait que dans un seul jeu ;
review_key unique ; jeu conforme a la regle de decoupage (hachage de parent_asin, config/prep_params.json).
Sortie : effectifs et classes par jeu. Code de sortie 1 si une verification echoue.

Usage : py scripts\\check_no_leak.py data\\silver\\dev2_r00200\\texts.tsv
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALID_SPLITS = ("train", "val", "test")
VALID_LABELS = ("low", "neutral", "high")


def load_prepare_module():
    spec = importlib.util.spec_from_file_location("prepare_silver", os.path.join(ROOT, "scripts", "prepare_silver.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts")
    ap.add_argument("--params", default=os.path.join(ROOT, "config", "prep_params.json"))
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")

    with open(a.params, encoding="utf-8") as f:
        params = json.load(f)
    mod = load_prepare_module()
    buckets = params["selection"]["buckets"]

    errors = []
    product_split = {}
    keys = set()
    reviews = collections.Counter()
    classes = collections.Counter()
    products = collections.defaultdict(set)
    n = 0
    with open(a.texts, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            cols = line.rstrip("\r\n").split("\t")
            n += 1
            if len(cols) != 8:
                errors.append(f"ligne {lineno} : {len(cols)} colonnes au lieu de 8")
                continue
            key, pa, split, _month, _rating, label = cols[:6]
            if split not in VALID_SPLITS:
                errors.append(f"ligne {lineno} : jeu invalide {split!r}")
                continue
            if label not in VALID_LABELS:
                errors.append(f"ligne {lineno} : classe invalide {label!r}")
            if key in keys:
                errors.append(f"ligne {lineno} : review_key en double {key}")
            keys.add(key)
            prev = product_split.setdefault(pa, split)
            if prev != split:
                errors.append(f"FUITE : le produit {pa} est dans {prev} et {split}")
            expected = mod.split_of(pa, params["split"], buckets)
            if expected != split:
                errors.append(f"ligne {lineno} : produit {pa} dans {split}, la regle donne {expected}")
            reviews[split] += 1
            classes[f"{split}/{label}"] += 1
            products[split].add(pa)

    print(f"lignes lues : {n}")
    for s in VALID_SPLITS:
        print(f"  {s:<5} avis={reviews[s]:>8} produits={len(products[s]):>7} "
              f"low={classes[s + '/low']} neutral={classes[s + '/neutral']} high={classes[s + '/high']}")
    if errors:
        print(f"ECHEC T11 : {len(errors)} probleme(s)")
        for e in errors[:20]:
            print("  -", e)
        sys.exit(1)
    print("OK T11 : aucun produit partage entre jeux, cles uniques, decoupage conforme a la regle")


if __name__ == "__main__":
    main()
