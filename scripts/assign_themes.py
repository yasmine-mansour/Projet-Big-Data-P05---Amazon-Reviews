#!/usr/bin/env python3
"""assign_themes.py - applique des centres de themes GELES (appris sur un autre lot) a de nouvelles phrases (7B).

Reproduit la chaine de dev2 sans rien reapprendre :
  1. moyenne des embeddings de chaque produit (sur les phrases du lot fourni, sans aucune note) ;
  2. centrage partiel : x - lambda_p * moyenne_p, lambda_p = n_p / (n_p + tau), puis renormalisation (comme center_embeddings.py) ;
  3. arrondi en float16 (comme les fichiers d'embeddings de dev2), puis affectation au centre le plus proche (distance euclidienne,
     comme KMeans.predict).
Traitement par blocs (--chunk) : la memoire reste bornee.
Controle d'exactitude (--check-against) : les phrases deja presentes dans un autre fichier labels.tsv (par ex. dev2) doivent recevoir
le meme theme ; l'accord est calcule et le script ECHOUE (code 1) s'il est inferieur a --min-agreement (fixe a 0,97 AVANT de voir le
resultat : de petits ecarts sont attendus pour les phrases proches d'une frontiere, car les embeddings GPU peuvent varier un peu
d'une execution a l'autre).
Sortie : <out-root>/<name>/labels.tsv (sentence_id, jeu, theme : meme format que theme_clustering.py --dump), distances.npy et manifest.json.
Aucun texte d'avis. Refuse d'ecraser un dossier existant.

Usage :
  py scripts\\assign_themes.py --emb mid_sent_en --centroids data\\themes\\dev2_sent_en_c_k30\\centroids.npy ^
      --tau-from-manifest data\\embeddings\\dev2_sent_en_c\\manifest.json --name mid_sent_en_c_k30_frozen ^
      --check-against data\\themes\\dev2_sent_en_c_k30\\labels.tsv
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_index(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [line.rstrip("\r\n").split("\t") for line in f if line.strip()]


def product_sums(emb, inv, n_products, chunk):
    """Somme des embeddings par produit, par blocs (matrice creuse produit x phrase)."""
    from scipy import sparse
    sums = np.zeros((n_products, emb.shape[1]), dtype=np.float64)
    for a in range(0, emb.shape[0], chunk):
        b = min(a + chunk, emb.shape[0])
        block = np.asarray(emb[a:b], dtype=np.float64)
        m = sparse.csr_matrix((np.ones(b - a), (inv[a:b], np.arange(b - a))), shape=(n_products, b - a))
        sums += m @ block
    return sums


def assign(emb, inv, means, lam, centroids, chunk):
    n = emb.shape[0]
    labels = np.empty(n, dtype=np.int32)
    dist = np.empty(n, dtype=np.float32)
    c = centroids.astype(np.float32)
    c_sq = (c.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        orig = np.asarray(emb[a:b], dtype=np.float64)
        x = orig - lam[inv[a:b]][:, None] * means[inv[a:b]]
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = np.where(norms > 1e-6, x / np.maximum(norms, 1e-12), orig)         # meme garde-fou que center_embeddings.py
        x32 = x.astype(np.float16).astype(np.float32)                            # arrondi identique aux fichiers de dev2
        d2 = (x32 ** 2).sum(axis=1, keepdims=True) - 2.0 * (x32 @ c.T) + c_sq[None, :]
        labels[a:b] = d2.argmin(axis=1)
        dist[a:b] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return labels, dist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", required=True, help="dossier d'embeddings NON centres (sous --emb-root)")
    ap.add_argument("--centroids", required=True, help="centroids.npy du theme de reference")
    ap.add_argument("--tau", type=float)
    ap.add_argument("--tau-from-manifest", help="manifest.json du dossier centre de reference (champ centering.tau)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--check-against", help="labels.tsv de reference (sentence_id, jeu, theme)")
    ap.add_argument("--min-agreement", type=float, default=0.97)
    ap.add_argument("--emb-root", default=os.path.join(ROOT, "data", "embeddings"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "themes"))
    a = ap.parse_args()

    tau = a.tau
    if a.tau_from_manifest:
        with open(a.tau_from_manifest, encoding="utf-8") as f:
            manifest_tau = json.load(f)["centering"]["tau"]
        if tau is not None and abs(tau - manifest_tau) > 1e-9:
            ap.error(f"--tau ({tau}) differe du tau du manifeste ({manifest_tau})")
        tau = manifest_tau
    if tau is None or tau < 0:
        ap.error("donne --tau ou --tau-from-manifest (valeur positive ou nulle)")

    src = os.path.join(a.emb_root, a.emb)
    out_dir = os.path.join(a.out_root, a.name)
    for p in (os.path.join(src, "embeddings.npy"), os.path.join(src, "index.tsv"), a.centroids):
        if not os.path.isfile(p):
            ap.error(f"Fichier introuvable : {p}")
    if os.path.exists(out_dir):
        ap.error(f"Le dossier existe deja (pas d'ecrasement) : {out_dir}")

    emb = np.load(os.path.join(src, "embeddings.npy"), mmap_mode="r")
    index = read_index(os.path.join(src, "index.tsv"))
    centroids = np.load(a.centroids)
    if emb.shape[0] != len(index):
        raise SystemExit(f"{emb.shape[0]} embeddings mais {len(index)} lignes d'index")
    if emb.shape[1] != centroids.shape[1]:
        raise SystemExit(f"Dimensions differentes : embeddings {emb.shape[1]}, centres {centroids.shape[1]}")
    products = np.array([r[1] for r in index])
    _, inv, counts = np.unique(products, return_inverse=True, return_counts=True)
    print(f"{emb.shape[0]} phrases, {len(counts)} produits, {centroids.shape[0]} themes, tau = {tau:g}")

    means = product_sums(emb, inv, len(counts), a.chunk) / counts[:, None]
    lam = counts / (counts + tau)
    labels, dist = assign(emb, inv, means, lam, centroids, a.chunk)
    if not np.isfinite(dist).all():
        raise SystemExit("Distances non finies : aucune sortie ecrite")

    k = centroids.shape[0]
    per_theme = np.bincount(labels, minlength=k)
    q50, q95, q99 = (float(x) for x in np.percentile(dist, [50, 95, 99]))
    manifest = {
        "name": a.name, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "embeddings": a.emb, "embeddings_manifest_outputs_sha256": None,
        "centroids_file": a.centroids.replace("\\", "/"), "centroids_sha256": sha256_file(a.centroids),
        "tau": tau, "sentences": int(emb.shape[0]), "products": int(len(counts)), "themes": int(k),
        "per_theme_counts": {str(t): int(c) for t, c in enumerate(per_theme)},
        "distance_to_centroid": {"mean": round(float(dist.mean()), 5), "p50": round(q50, 5), "p95": round(q95, 5), "p99": round(q99, 5)},
    }
    man_path = os.path.join(src, "manifest.json")
    if os.path.isfile(man_path):
        with open(man_path, encoding="utf-8") as f:
            manifest["embeddings_manifest_outputs_sha256"] = json.load(f).get("outputs_sha256")

    exit_code = 0
    if a.check_against:
        ref = {}
        with open(a.check_against, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) == 3:
                    ref[parts[0]] = int(parts[2])
        common = [(i, ref[r[0]]) for i, r in enumerate(index) if r[0] in ref]
        same = sum(1 for i, t in common if int(labels[i]) == t)
        share = same / len(common) if common else None
        in_ref = np.zeros(len(index), dtype=bool)
        for i, _ in common:
            in_ref[i] = True
        props_ref = np.bincount(labels[in_ref], minlength=k) / max(in_ref.sum(), 1)
        props_new = np.bincount(labels[~in_ref], minlength=k) / max((~in_ref).sum(), 1)
        manifest["agreement_with_reference"] = {
            "reference_file": a.check_against.replace("\\", "/"), "common_sentences": len(common), "same_theme": same,
            "share": round(share, 4) if share is not None else None, "min_required": a.min_agreement,
            "mean_distance_common": round(float(dist[in_ref].mean()), 5) if in_ref.any() else None,
            "mean_distance_new": round(float(dist[~in_ref].mean()), 5) if (~in_ref).any() else None,
            "max_abs_difference_of_theme_shares_common_vs_new": round(float(np.abs(props_ref - props_new).max()), 4),
        }
        print(f"accord avec la reference : {same}/{len(common)} = {share if share is None else round(share, 4)} "
              f"(minimum exige {a.min_agreement})")
        if share is None or share < a.min_agreement:
            print("ECHEC : accord insuffisant. Les sorties sont tout de meme ecrites pour inspection.")
            exit_code = 1

    tmp = out_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    with open(os.path.join(tmp, "labels.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for r, lb in zip(index, labels):
            f.write(f"{r[0]}\t{r[2]}\t{int(lb)}\n")
    np.save(os.path.join(tmp, "distances.npy"), dist)
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.replace(tmp, out_dir)
    print("tailles des themes :", manifest["per_theme_counts"])
    print("distance au centre :", manifest["distance_to_centroid"])
    print("ecrit :", out_dir)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
