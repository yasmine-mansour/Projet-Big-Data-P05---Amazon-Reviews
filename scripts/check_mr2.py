#!/usr/bin/env python3
"""T04 - controle independant de la sortie de MR2 (TF-IDF).

Recalcule tout depuis la sortie de MR1 (--mr1-input), SANS utiliser le code Java :
  - N = nombre de produits distincts de MR1 ; df(terme) = nombre de produits distincts du terme ;
  - tfidf = (1 + ln(tf)) * ln((N + 1) / (df + 1)) ;
et compare ligne par ligne a la sortie de MR2 (--input), avec une tolerance fixe de 1e-6.
Verifie aussi : 1 <= df <= N, aucun NaN/infini, aucun tfidf negatif, aucune ligne manquante ou en trop.
Option --expected : table attendue ecrite a la main (lignes parent_asin|terme|tf|df|N|tfidf).
Option --top K : affiche les K termes les plus caracteristiques de quelques produits
(ordre decroissant par tfidf, departage stable par ordre alphabetique du terme).

Exemple (PowerShell) :
  py scripts\\check_mr2.py --input data\\mr2_run_dev2_001.tsv --mr1-input data\\mr1_run_dev2_001.tsv --top 5

Attention : ne pas passer les fichiers par un tube PowerShell (les accents sont abimes) :
copier avec docker compose cp, puis utiliser --input / --mr1-input.
"""
import argparse
import collections
import math
import os
import sys

TOL = 1e-6


def read_mr1(path):
    rows = {}
    df = collections.Counter()
    products = set()
    with open(path, encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            c = line.split("\t")
            if len(c) != 3:
                raise SystemExit(f"Ligne MR1 mal formee : {line!r}")
            key = (c[0], c[1])
            if key in rows:
                raise SystemExit(f"Cle en double dans MR1 : {key}")
            rows[key] = int(c[2])
            df[c[1]] += 1
            products.add(c[0])
    return rows, df, len(products)


def read_mr2(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            c = line.split("\t")
            if len(c) != 6:
                raise SystemExit(f"Ligne MR2 mal formee (6 colonnes attendues) : {line!r}")
            key = (c[0], c[1])
            if key in out:
                raise SystemExit(f"Cle en double dans MR2 : {key}")
            out[key] = (int(c[2]), int(c[3]), int(c[4]), float(c[5]))
    return out


def read_expected(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip():
                pa, term, tf, df, n, w = line.split("|")
                out[(pa, term)] = (int(tf), int(df), int(n), float(w))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="sortie de MR2 (TSV UTF-8)")
    ap.add_argument("--mr1-input", required=True, help="sortie de MR1 (TSV UTF-8)")
    ap.add_argument("--expected")
    ap.add_argument("--n-products", type=int, help="N attendu (champ N_products du manifest.json du silver)")
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args()
    for p in (a.input, a.mr1_input):
        if not os.path.isfile(p):
            ap.error(f"Fichier introuvable : {p}")

    mr1, df_ref, n_ref = read_mr1(a.mr1_input)
    mr2 = read_mr2(a.input)
    ok = True
    problems = []
    print(f"MR1 : {len(mr1)} couples, N = {n_ref} produits, {len(df_ref)} termes distincts")
    print(f"MR2 : {len(mr2)} lignes")

    if a.n_products is not None and a.n_products != n_ref:
        ok = False
        problems.append(f"N attendu = {a.n_products} mais MR1 contient {n_ref} produits distincts")

    missing = sorted(set(mr1) - set(mr2))
    extra = sorted(set(mr2) - set(mr1))
    if missing or extra:
        ok = False
        problems.append(f"lignes manquantes : {len(missing)}, lignes en trop : {len(extra)}")

    bad = 0
    max_err = 0.0
    for key, (tf, df, n, w) in mr2.items():
        if key not in mr1:
            continue
        exp_df = df_ref[key[1]]
        exp_w = (1.0 + math.log(mr1[key])) * math.log((n_ref + 1.0) / (exp_df + 1.0))
        err = abs(w - exp_w)
        max_err = max(max_err, err)
        reasons = []
        if tf != mr1[key]:
            reasons.append(f"tf {tf} != {mr1[key]}")
        if df != exp_df:
            reasons.append(f"df {df} != {exp_df}")
        if n != n_ref:
            reasons.append(f"N {n} != {n_ref}")
        if not 1 <= df <= n:
            reasons.append("df hors de [1, N]")
        if math.isnan(w) or math.isinf(w) or w < 0:
            reasons.append("tfidf invalide")
        if err > TOL:
            reasons.append(f"tfidf {w} != {exp_w:.6f}")
        if reasons:
            bad += 1
            if bad <= 10:
                problems.append(f"{key} : " + "; ".join(reasons))
    if bad:
        ok = False
        problems.append(f"{bad} ligne(s) incorrecte(s) au total")
    print(f"ecart maximal sur tfidf par rapport au recalcul independant : {max_err:.2e} (tolerance {TOL:.0e})")

    if a.expected:
        exp = read_expected(a.expected)
        diff = [k for k in set(exp) | set(mr2)
                if k not in exp or k not in mr2 or exp[k][:3] != mr2[k][:3] or abs(exp[k][3] - mr2[k][3]) > TOL]
        if diff:
            ok = False
            problems.append(f"{len(diff)} difference(s) avec la table attendue, par exemple {sorted(diff)[:3]}")
        else:
            print(f"OK : {len(exp)} lignes identiques a la table attendue (tolerance {TOL:.0e})")

    if a.top > 0:
        per = collections.defaultdict(list)
        for (pa, term), (_tf, _df, _n, w) in mr2.items():
            per[pa].append((-w, term))
        biggest = sorted(per, key=lambda p: -len(per[p]))[:3]
        for pa in biggest:
            best = sorted(per[pa])[: a.top]
            print(f"top {a.top} de {pa} : " + ", ".join(f"{t} ({-w:.3f})" for w, t in best))

    if ok:
        print("OK T04 : df, N et tfidf identiques au recalcul independant ; aucune valeur invalide")
        sys.exit(0)
    print("ECHEC T04 :")
    for p in problems:
        print("  -", p)
    sys.exit(1)


if __name__ == "__main__":
    main()
