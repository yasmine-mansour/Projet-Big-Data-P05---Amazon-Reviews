#!/usr/bin/env python3
"""Controle d'un dossier d'embeddings (S5) : forme, valeurs, normes, index, empreintes.

Verifie : float16 ; nombre de lignes = lignes de index.tsv ; aucune valeur NaN/infinie ; normes proches de 1 ;
review_key uniques ; empreintes SHA256 du manifest ; et (option --texts) que l'index correspond au silver.

Usage : py scripts\\check_embeddings.py data\\embeddings\\dev2_minilm --texts data\\silver\\dev2_r00200\\texts.tsv
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory")
    ap.add_argument("--texts")
    ap.add_argument("--norm-tol", type=float, default=0.01)
    a = ap.parse_args()
    d = a.directory
    problems = []
    for n in ("embeddings.npy", "index.tsv", "manifest.json"):
        if not os.path.isfile(os.path.join(d, n)):
            raise SystemExit(f"Fichier manquant : {os.path.join(d, n)}")
    emb = np.load(os.path.join(d, "embeddings.npy"))
    with open(os.path.join(d, "index.tsv"), encoding="utf-8", newline="") as f:
        index = [line.rstrip("\r\n").split("\t") for line in f if line.strip()]
    with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)

    print(f"forme : {emb.shape}, dtype : {emb.dtype}, index : {len(index)} lignes, modele : {man['model']}")
    if emb.dtype != np.float16:
        problems.append(f"dtype {emb.dtype} au lieu de float16")
    if emb.shape[0] != len(index):
        problems.append(f"{emb.shape[0]} embeddings mais {len(index)} lignes d'index")
    if emb.shape[0] != man["n_reviews"] or emb.shape[1] != man["dim"]:
        problems.append("forme differente de celle du manifest")
    if not np.isfinite(emb.astype(np.float32)).all():
        problems.append("valeurs NaN ou infinies")
    norms = np.linalg.norm(emb.astype(np.float32), axis=1)
    print(f"normes : min {norms.min():.4f}, max {norms.max():.4f}")
    if np.abs(norms - 1.0).max() > a.norm_tol:
        problems.append(f"normes hors de 1 +/- {a.norm_tol}")
    keys = [r[0] for r in index]
    if len(set(keys)) != len(keys):
        problems.append("review_key en double dans l'index")
    for n, h in man["outputs_sha256"].items():
        if sha256_file(os.path.join(d, n)) != h:
            problems.append(f"empreinte differente pour {n}")
    if a.texts:
        with open(a.texts, encoding="utf-8", newline="") as f:
            silver = {line.split("\t")[0]: line.split("\t")[1:3] for line in f if line.strip()}
        missing = [k for k in keys if k not in silver]
        if missing:
            problems.append(f"{len(missing)} review_key absents du silver")
        else:
            wrong = [r[0] for r in index if silver[r[0]] != r[1:3]]
            if wrong:
                problems.append(f"{len(wrong)} avis dont produit ou jeu differe du silver")
    if problems:
        print("ECHEC :")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("OK : embeddings coherents (forme, valeurs, normes, index, empreintes)")


if __name__ == "__main__":
    main()
