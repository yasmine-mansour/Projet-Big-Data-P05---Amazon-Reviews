#!/usr/bin/env python3
"""T03 - controle de la sortie de MR1.

Lit la sortie de MR1 (lignes : parent_asin TAB terme TAB tf_raw), depuis un fichier UTF-8 (--input,
recommande sous Windows) ou depuis l'entree standard, et :
  1. la compare a une table attendue (--expected, lignes parent_asin|terme|tf), si fournie ;
  2. verifie que la somme des tf egale le nombre de tokens de tokens.tsv (--tokens), si fourni.

Exemple (PowerShell) :
  py scripts\\check_mr1.py --input data\\mr1_run_dev2_001.tsv --tokens data\\silver\\dev2_r00200\\tokens.tsv

Attention : un tube PowerShell (|) peut abimer les caracteres non ASCII (par exemple "esta" avec accent
devient "est??"), ce qui cree de fausses cles en double. Preferer --input avec un fichier copie par docker cp.
"""
import argparse
import os
import sys


def read_mr1(lines):
    out = {}
    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) != 3:
            raise SystemExit(f"Ligne de sortie MR1 mal formee : {line!r}")
        key = (cols[0], cols[1])
        if key in out:
            raise SystemExit(f"Cle en double dans la sortie MR1 : {key}")
        out[key] = int(cols[2])
    return out


def read_expected(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip():
                pa, term, tf = line.split("|")
                out[(pa, term)] = int(tf)
    return out


def count_tokens(path):
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) == 3 and cols[2].strip():
                total += len(cols[2].split())
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="fichier de sortie MR1 en UTF-8 (sinon : entree standard)")
    ap.add_argument("--expected")
    ap.add_argument("--tokens")
    a = ap.parse_args()
    if a.input:
        if not os.path.isfile(a.input):
            ap.error(f"Fichier introuvable : {a.input}")
        with open(a.input, encoding="utf-8", newline="") as f:
            got = read_mr1(f)
    else:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        got = read_mr1(sys.stdin)
    ok = True
    print(f"couples (produit, terme) lus : {len(got)} ; somme des tf : {sum(got.values())}")
    if any(v <= 0 for v in got.values()):
        print("ECHEC : tf nul ou negatif")
        ok = False
    if a.expected:
        exp = read_expected(a.expected)
        missing = sorted(set(exp) - set(got))
        extra = sorted(set(got) - set(exp))
        diff = sorted(k for k in set(exp) & set(got) if exp[k] != got[k])
        if missing or extra or diff:
            ok = False
            print("ECHEC : difference avec la table attendue")
            for k in missing:
                print("  manquant  :", k, "attendu", exp[k])
            for k in extra:
                print("  inattendu :", k, "obtenu", got[k])
            for k in diff:
                print("  different :", k, "attendu", exp[k], "obtenu", got[k])
        else:
            print(f"OK : {len(exp)} couples identiques a la table attendue")
    if a.tokens:
        n = count_tokens(a.tokens)
        if n == sum(got.values()):
            print(f"OK : somme des tf = nombre de tokens du silver = {n}")
        else:
            ok = False
            print(f"ECHEC : somme des tf = {sum(got.values())} mais tokens.tsv contient {n} tokens "
                  "(normal seulement si p05.mr1.min_tf > 1)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
