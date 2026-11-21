#!/usr/bin/env python3
"""Profil chiffre des themes (S5.5) : taille, notes, longueur des avis, mentions d'etoiles, accents.

Pour chaque theme (fichier data/themes/<modele>_k<k>/labels.tsv ecrit par theme_clustering.py --dump) :
  n ; note moyenne ; part de classes low / neutral / high ; mediane de mots ; part d'avis courts (< 8 mots) ;
  part d'avis qui MENTIONNENT UN NOMBRE D'ETOILES dans le texte ("five stars", "4 star") ;
  part d'avis avec des lettres accentuees ou la ponctuation espagnole (indice de langue, pas un detecteur).
Le tableau ne contient que des nombres : il peut etre colle dans un message.
Option --theme T --samples N : affiche N avis au hasard de ce theme, pour LECTURE LOCALE (ne pas les copier).

Usage :
  py scripts\\theme_profile.py --texts data\\silver\\dev2_r00200\\texts.tsv --labels data\\themes\\dev2_minilm_en_k20\\labels.tsv
  py scripts\\theme_profile.py --texts ... --labels ... --theme 14 --samples 15
"""
import argparse
import collections
import csv
import os
import random
import re
import statistics

WORD_RE = re.compile(r"[^\W\d_]+")
ACCENT_RE = re.compile(r"[áéíóúñ¿¡üàèçêâîôû]", re.I)
STARS_RE = re.compile(r"\b(?:[1-5]|one|two|three|four|five)\s*-?\s*stars?\b", re.I)


def new_acc():
    return {"n": 0, "rating": 0.0, "low": 0, "neutral": 0, "high": 0, "words": [], "short": 0, "stars": 0, "accent": 0}


def update(acc, rating, label, text):
    n_words = len(WORD_RE.findall(text))
    acc["n"] += 1
    acc["rating"] += rating
    acc[label] += 1
    acc["words"].append(n_words)
    acc["short"] += n_words < 8
    acc["stars"] += bool(STARS_RE.search(text))
    acc["accent"] += bool(ACCENT_RE.search(text))


def fmt(name, acc):
    n = max(acc["n"], 1)
    return (f"{name:>7} {acc['n']:>7} {acc['rating'] / n:>7.2f} {acc['low'] / n:>6.0%} {acc['neutral'] / n:>7.0%} "
            f"{acc['high'] / n:>6.0%} {statistics.median(acc['words']) if acc['words'] else 0:>8.0f} "
            f"{acc['short'] / n:>7.0%} {acc['stars'] / n:>9.1%} {acc['accent'] / n:>8.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--theme", type=int)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for p in (a.texts, a.labels):
        if not os.path.isfile(p):
            ap.error(f"Fichier introuvable : {p}")
    labels = {}
    with open(a.labels, encoding="utf-8") as f:
        for line in f:
            key, _sp, th = line.rstrip("\r\n").split("\t")
            labels[key] = int(th)

    per = collections.defaultdict(new_acc)
    overall = new_acc()
    chosen = []
    missing = 0
    with open(a.texts, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            th = labels.get(row[0])
            if th is None:
                missing += 1
                continue
            text = (row[6] + " " + row[7]).strip()
            update(per[th], float(row[4]), row[5], text)
            update(overall, float(row[4]), row[5], text)
            if a.theme is not None and th == a.theme:
                chosen.append((row[4], text))
    print(f"{'theme':>7} {'avis':>7} {'note':>7} {'%low':>6} {'%neutre':>7} {'%high':>6} {'mots med':>8} "
          f"{'%<8mots':>7} {'%etoiles':>9} {'%accents':>8}")
    for th in sorted(per):
        print(fmt(th, per[th]))
    print(fmt("TOUS", overall))
    if missing:
        print(f"({missing} avis du fichier de textes sans theme : ignores)")
    if a.theme is not None and a.samples:
        random.Random(a.seed).shuffle(chosen)
        print(f"\n{min(a.samples, len(chosen))} avis du theme {a.theme} (LECTURE LOCALE, ne pas copier) :")
        for rating, text in chosen[: a.samples]:
            print(f"  [{rating}] {text[:200]}")


if __name__ == "__main__":
    main()
