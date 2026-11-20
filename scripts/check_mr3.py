#!/usr/bin/env python3
"""T05 - controle independant de la sortie de MR3 (profils mensuels des notes).

Recalcule tout depuis le silver ratings.tsv (--ratings), SANS utiliser le code Java :
effectif, somme exacte des notes (en dixiemes), moyenne et effectifs low / neutral / high
(low : notes 1-2 ; neutral : note 3 ; high : notes 4-5) pour chaque couple (produit, mois), puis compare
a la sortie de MR3 (--input). Verifie aussi : total des classes = effectif, moyenne dans [1, 5],
somme des effectifs = nombre d'avis du silver, et qu'un mois sans avis est ABSENT (jamais une ligne a zero).
Option --expected : table ecrite a la main (lignes parent_asin|mois|n|somme|moyenne|low|neutral|high).
Affiche aussi la densite des couples (produit, mois) : elle decide si l'on peut analyser par mois.

Exemple (PowerShell) :
  py scripts\\check_mr3.py --input data\\mr3_run_dev2_001.tsv --ratings data\\silver\\dev2_r00200\\ratings.tsv

Attention : copier les fichiers avec docker compose cp, sans tube PowerShell (accents abimes).
"""
import argparse
import collections
import os
import statistics
import sys
from decimal import Decimal, InvalidOperation

TOL = 1e-6


def valid_month(m):
    if len(m) != 7 or m[4] != "-" or not (m[:4] + m[5:]).isdigit():
        return False
    return 1990 <= int(m[:4]) <= 2099 and 1 <= int(m[5:]) <= 12


def tenths_of(s):
    """Note en dixiemes entiers, ou None si invalide / hors [1, 5]."""
    try:
        t = Decimal(s) * 10
    except InvalidOperation:
        return None
    if t != t.to_integral_value() or not 10 <= t <= 50:
        return None
    return int(t)


def klass(t):
    return "low" if t < 25 else ("neutral" if t < 35 else "high")


def read_ratings(path):
    groups = {}
    total = rejected = 0
    with open(path, encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            total += 1
            c = line.split("\t")
            if len(c) != 4 or not c[0].strip() or not c[1].strip() or not valid_month(c[2].strip()):
                rejected += 1
                continue
            t = tenths_of(c[3].strip())
            if t is None:
                rejected += 1
                continue
            g = groups.setdefault((c[1].strip(), c[2].strip()), [0, 0, 0, 0, 0])
            g[0] += 1
            g[1] += t
            g["low neutral high".split().index(klass(t)) + 2] += 1
    return groups, total, rejected


def read_mr3(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            c = line.split("\t")
            if len(c) != 8:
                raise SystemExit(f"Ligne MR3 mal formee (8 colonnes attendues) : {line!r}")
            key = (c[0], c[1])
            if key in out:
                raise SystemExit(f"Cle en double dans MR3 : {key}")
            out[key] = (int(c[2]), c[3], float(c[4]), int(c[5]), int(c[6]), int(c[7]))
    return out


def read_expected(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip():
                pa, month, n, s, mean, lo, ne, hi = line.split("|")
                out[(pa, month)] = (int(n), s, float(mean), int(lo), int(ne), int(hi))
    return out


def fmt_sum(t):
    return f"{t // 10}.{t % 10}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="sortie de MR3 (TSV UTF-8)")
    ap.add_argument("--ratings", required=True, help="silver ratings.tsv (TSV UTF-8)")
    ap.add_argument("--expected")
    a = ap.parse_args()
    for p in (a.input, a.ratings):
        if not os.path.isfile(p):
            ap.error(f"Fichier introuvable : {p}")

    ref, total, rejected = read_ratings(a.ratings)
    got = read_mr3(a.input)
    valid_reviews = total - rejected
    ok = True
    problems = []
    print(f"silver : {total} lignes, {rejected} rejetee(s) par les regles de MR3, {valid_reviews} avis valides, "
          f"{len(ref)} couples (produit, mois)")
    print(f"MR3 : {len(got)} lignes")

    missing = sorted(set(ref) - set(got))
    extra = sorted(set(got) - set(ref))
    if missing or extra:
        ok = False
        problems.append(f"lignes manquantes : {len(missing)} ; lignes en trop (dont mois sans avis) : {len(extra)}")

    bad = 0
    sum_n = 0
    max_mean_err = 0.0
    for key, (n, s, mean, lo, ne, hi) in got.items():
        sum_n += n
        reasons = []
        if lo + ne + hi != n:
            reasons.append("total des classes != effectif")
        if not 1.0 <= mean <= 5.0:
            reasons.append("moyenne hors de [1, 5]")
        if key in ref:
            rn, rs, rlo, rne, rhi = ref[key]
            if (n, lo, ne, hi) != (rn, rlo, rne, rhi):
                reasons.append(f"effectifs {(n, lo, ne, hi)} != {(rn, rlo, rne, rhi)}")
            if s != fmt_sum(rs):
                reasons.append(f"somme {s} != {fmt_sum(rs)}")
            exp_mean = rs / (10.0 * rn)
            max_mean_err = max(max_mean_err, abs(mean - exp_mean))
            if abs(mean - exp_mean) > TOL:
                reasons.append(f"moyenne {mean} != {exp_mean:.6f}")
        if reasons:
            bad += 1
            if bad <= 10:
                problems.append(f"{key} : " + "; ".join(reasons))
    if bad:
        ok = False
        problems.append(f"{bad} ligne(s) incorrecte(s) au total")
    if sum_n != valid_reviews:
        ok = False
        problems.append(f"somme des effectifs MR3 = {sum_n} mais le silver contient {valid_reviews} avis valides")
    print(f"somme des effectifs : {sum_n} ; ecart maximal sur les moyennes : {max_mean_err:.2e}")

    if a.expected:
        exp = read_expected(a.expected)
        diff = [k for k in set(exp) | set(got)
                if k not in exp or k not in got or exp[k][:2] != got[k][:2] or exp[k][3:] != got[k][3:]
                or abs(exp[k][2] - got[k][2]) > TOL]
        if diff:
            ok = False
            problems.append(f"{len(diff)} difference(s) avec la table attendue, par exemple {sorted(diff)[:3]}")
        else:
            print(f"OK : {len(exp)} lignes identiques a la table attendue")

    if ref:
        counts = sorted(v[0] for v in ref.values())
        months_per_product = collections.Counter(p for (p, _m) in ref)
        n_prod = len(months_per_product)
        print("densite des couples (produit, mois) :")
        print(f"  produits : {n_prod} ; mois actifs par produit : mediane {statistics.median(months_per_product.values())}, "
              f"max {max(months_per_product.values())}")
        print(f"  avis par couple : mediane {statistics.median(counts)}, max {counts[-1]}")
        for thr in (2, 5, 20):
            share = sum(1 for c in counts if c >= thr) / len(counts)
            print(f"  couples avec au moins {thr:>2} avis : {share:6.1%}")
        for thr in (6, 12):
            share = sum(1 for m in months_per_product.values() if m >= thr) / n_prod
            print(f"  produits avec au moins {thr:>2} mois actifs : {share:6.1%}")

    if ok:
        print("OK T05 : effectifs, sommes, moyennes et classes identiques au recalcul independant ; "
              "mois sans avis absents")
        sys.exit(0)
    print("ECHEC T05 :")
    for p in problems:
        print("  -", p)
    sys.exit(1)


if __name__ == "__main__":
    main()
