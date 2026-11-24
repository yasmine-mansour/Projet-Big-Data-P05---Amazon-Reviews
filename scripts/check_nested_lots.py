#!/usr/bin/env python3
"""Controle d'imbrication de deux lots silver (S6) : le petit lot est-il INCLUS dans le grand, sans fuite ?

Verifie : chaque review_key du petit lot existe dans le grand ; chaque produit du petit lot a le MEME jeu
(train/val/test) dans le grand ; et que les produits de test/val du petit lot ne sont jamais en train dans le grand.
C'est la preuve qu'on peut changer de taille de lot sans que le test d'hier devienne l'entrainement d'aujourd'hui.

Usage : py scripts\\check_nested_lots.py --small data\\silver\\dev2_r00200\\texts.tsv --big data\\silver\\mid_r01000\\texts.tsv
"""
import argparse
import collections
import csv
import os
import sys


def read(path):
    keys, prod_split = set(), {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {path} : {len(row)} colonnes")
            keys.add(row[0])
            prod_split.setdefault(row[1], set()).add(row[2])
    return keys, prod_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small", required=True)
    ap.add_argument("--big", required=True)
    a = ap.parse_args()
    for p in (a.small, a.big):
        if not os.path.isfile(p):
            ap.error(f"Fichier introuvable : {p}")
    ks, ps = read(a.small)
    kb, pb = read(a.big)
    problems = []
    missing = len(ks - kb)
    if missing:
        problems.append(f"{missing} review_key du petit lot absents du grand lot")
    absent_products = [p for p in ps if p not in pb]
    if absent_products:
        problems.append(f"{len(absent_products)} produits du petit lot absents du grand lot")
    changed = [p for p in ps if p in pb and (len(ps[p]) != 1 or len(pb[p]) != 1 or ps[p] != pb[p])]
    if changed:
        problems.append(f"{len(changed)} produits dont le jeu differe entre les deux lots (ou plusieurs jeux)")
    count = collections.Counter(next(iter(v)) for v in ps.values() if len(v) == 1)
    print(f"petit lot : {len(ks)} avis, {len(ps)} produits {dict(count)} ; grand lot : {len(kb)} avis, {len(pb)} produits")
    if problems:
        print("ECHEC :")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("OK : le petit lot est inclus dans le grand, avec les memes jeux pour chaque produit (aucune fuite)")


if __name__ == "__main__":
    main()
