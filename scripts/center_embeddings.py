#!/usr/bin/env python3
"""Centrage des embeddings par PRODUIT (S5.5b) : retire la composante "ce produit / cette categorie".

Pour chaque produit p, on soustrait lambda_p * (moyenne des embeddings de ses textes), avec
lambda_p = n_p / (n_p + tau) (retrait partiel pour les produits peu commentes : leur moyenne est bruitee),
puis on renormalise. Aucune note, aucune etiquette n'est utilisee : seulement le texte et l'identifiant du produit
(les produits sont disjoints entre train, val et test : la moyenne d'un produit n'utilise que ses propres textes).
Effet attendu : les vecteurs different surtout par ce qu'on DIT du produit (bruit, installation, livraison...)
et moins par le produit lui-meme. A verifier par les mesures (NMI produit, coherence) et par la lecture.
Sortie : un nouveau dossier d'embeddings, au meme format que embed_reviews.py (utilisable par theme_clustering.py).

Usage :
  py scripts\\center_embeddings.py --source dev2_sent_en --name dev2_sent_en_c
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def center_by_group(emb, groups, tau):
    """Retourne (embeddings centres normalises, statistiques)."""
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(uniq), emb.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, emb.astype(np.float64))
    means = sums / counts[:, None]
    lam = counts / (counts + tau)
    centered = emb.astype(np.float64) - lam[inv][:, None] * means[inv]
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    centered = np.where(norms > 1e-6, centered / np.maximum(norms, 1e-12), emb)   # garde-fou : vecteur nul
    cos = (centered * emb).sum(axis=1)
    stats = {
        "groups": int(len(uniq)), "tau": tau,
        "groups_with_fewer_than_tau_texts": int((counts < tau).sum()),
        "mean_cosine_original_vs_centered": round(float(cos.mean()), 4),
        "min_cosine_original_vs_centered": round(float(cos.min()), 4),
        "mean_norm_of_group_means": round(float(np.linalg.norm(means, axis=1).mean()), 4),
    }
    return centered.astype(np.float32), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="dossier d'embeddings a centrer (sous --emb-root)")
    ap.add_argument("--name", required=True, help="nom du nouveau dossier")
    ap.add_argument("--tau", type=float, default=20.0)
    ap.add_argument("--emb-root", default=os.path.join(ROOT, "data", "embeddings"))
    a = ap.parse_args()
    if a.tau < 0:
        ap.error("--tau doit etre positif ou nul")
    src, dst = os.path.join(a.emb_root, a.source), os.path.join(a.emb_root, a.name)
    for n in ("embeddings.npy", "index.tsv", "manifest.json"):
        if not os.path.isfile(os.path.join(src, n)):
            ap.error(f"Fichier manquant : {os.path.join(src, n)}")
    if os.path.exists(dst):
        ap.error(f"Le dossier existe deja (pas d'ecrasement silencieux) : {dst}")

    emb = np.load(os.path.join(src, "embeddings.npy")).astype(np.float32)
    with open(os.path.join(src, "index.tsv"), encoding="utf-8", newline="") as f:
        index = [line.rstrip("\r\n").split("\t") for line in f if line.strip()]
    if emb.shape[0] != len(index):
        raise SystemExit(f"{emb.shape[0]} embeddings mais {len(index)} lignes d'index")
    with open(os.path.join(src, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    products = np.array([r[1] for r in index])
    centered, stats = center_by_group(emb, products, a.tau)
    print(f"{stats['groups']} produits ; cosinus moyen original/centre : {stats['mean_cosine_original_vs_centered']} "
          f"(min {stats['min_cosine_original_vs_centered']}) ; produits avec moins de {a.tau:g} textes : "
          f"{stats['groups_with_fewer_than_tau_texts']}")

    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    np.save(os.path.join(tmp, "embeddings.npy"), centered.astype(np.float16))
    shutil.copyfile(os.path.join(src, "index.tsv"), os.path.join(tmp, "index.tsv"))
    man.update({
        "name": a.name, "model": f"{man['model']} + centrage par produit (tau={a.tau:g})",
        "centering": stats, "centered_from": a.source,
        "outputs_sha256": {n: sha256_file(os.path.join(tmp, n)) for n in ("embeddings.npy", "index.tsv")},
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    })
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, dst)
    print("ecrit :", dst)


if __name__ == "__main__":
    main()
