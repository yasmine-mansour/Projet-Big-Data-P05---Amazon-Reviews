#!/usr/bin/env python3
"""Estimation de la part d'avis probablement NON anglais (S5), sans bibliotheque externe.

Methode (une HEURISTIQUE, pas un detecteur de langue) : pour chaque avis, part des mots qui sont des
mots vides anglais (config/stopwords_en.txt). Un texte anglais en contient typiquement une proportion
elevee ; un texte espagnol ou francais presque aucune. Les textes trop courts (moins de --min-words mots)
sont classes "indetermines" et exclus du calcul de la part.
A faire : relire a la main les echantillons affiches pour valider le seuil (ne pas les copier dans un message).

Usage : py scripts\\language_share.py --texts data\\silver\\dev2_r00200\\texts.tsv
"""
import argparse
import collections
import csv
import datetime
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORD_RE = re.compile(r"[^\W\d_]+")
BINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 1.01]


def english_stopword_share(text, stop):
    """Retourne (nombre de mots, part de mots vides anglais)."""
    words = WORD_RE.findall(text.lower())
    if not words:
        return 0, 0.0
    return len(words), sum(1 for w in words if w in stop) / len(words)


def classify(n_words, share, min_words, threshold):
    if n_words < min_words:
        return "indetermine"
    return "non_anglais_probable" if share < threshold else "anglais_probable"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--threshold", type=float, default=0.12)
    ap.add_argument("--min-words", type=int, default=8)
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stopwords", default=os.path.join(ROOT, "config", "stopwords_en.txt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "experiments"))
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")
    with open(a.stopwords, encoding="utf-8") as f:
        stop = set(f.read().split())

    per_split = collections.defaultdict(collections.Counter)
    hist = collections.Counter()
    flagged = []
    total = 0
    with open(a.texts, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee : {len(row)} colonnes")
            total += 1
            text = (row[6] + " " + row[7]).strip()
            n, share = english_stopword_share(text, stop)
            cls = classify(n, share, a.min_words, a.threshold)
            per_split[row[2]][cls] += 1
            if cls != "indetermine":
                for i in range(len(BINS) - 1):
                    if BINS[i] <= share < BINS[i + 1]:
                        hist[i] += 1
                        break
            if cls == "non_anglais_probable":
                flagged.append(text)

    overall = collections.Counter()
    for c in per_split.values():
        overall.update(c)
    determinable = overall["anglais_probable"] + overall["non_anglais_probable"]
    share_non_en = overall["non_anglais_probable"] / determinable if determinable else 0.0
    print(f"avis lus : {total} ; indetermines (moins de {a.min_words} mots) : {overall['indetermine']} "
          f"({overall['indetermine'] / max(total, 1):.1%})")
    print(f"parmi les {determinable} avis determinables : non anglais probable = {overall['non_anglais_probable']} "
          f"({share_non_en:.2%}) au seuil {a.threshold}")
    for s in ("train", "val", "test"):
        c = per_split.get(s, collections.Counter())
        d = c["anglais_probable"] + c["non_anglais_probable"]
        print(f"  {s:<5} determinables={d:>7} non_anglais_probable={c['non_anglais_probable']:>6} "
              f"({c['non_anglais_probable'] / max(d, 1):.2%})")
    print("repartition de la part de mots vides anglais (avis determinables) :")
    for i in range(len(BINS) - 1):
        lo, hi = BINS[i], min(BINS[i + 1], 1.0)
        print(f"  [{lo:.2f}, {hi:.2f}) : {hist[i]:>7} ({hist[i] / max(determinable, 1):.1%})")

    rng = random.Random(a.seed)
    rng.shuffle(flagged)
    print(f"\n{min(a.samples, len(flagged))} avis signales au hasard (relecture manuelle ; NE PAS copier dans un message) :")
    for t in flagged[: a.samples]:
        print("  -", t[:120].replace("\n", " "))

    os.makedirs(a.out, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(a.out, f"{stamp}_language_share.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "texts_file": os.path.basename(a.texts), "method": "part de mots vides anglais (heuristique)",
            "threshold": a.threshold, "min_words": a.min_words, "reviews": total,
            "undetermined": overall["indetermine"], "determinable": determinable,
            "non_english_probable": overall["non_anglais_probable"], "share_non_english": round(share_non_en, 6),
            "per_split": {s: dict(c) for s, c in per_split.items()},
            "histogram": {f"[{BINS[i]:.2f},{min(BINS[i + 1], 1.0):.2f})": hist[i] for i in range(len(BINS) - 1)},
        }, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("\njournal :", path)


if __name__ == "__main__":
    main()
