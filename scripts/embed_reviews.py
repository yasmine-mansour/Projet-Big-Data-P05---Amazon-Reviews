#!/usr/bin/env python3
"""Embeddings des avis (S5) : un vecteur de phrase par avis, avec un modele pre-entraine.

Entree : texts.tsv du silver v2. Sortie dans <out-root>/<name>/ :
  embeddings.npy   matrice float16 (n_avis x dim), vecteurs NORMALISES (produit scalaire = cosinus)
  index.tsv        ligne i = embedding i : review_key, parent_asin, split, month, rating, label3
  manifest.json    modele, parametres, versions, empreinte du fichier d'entree, debit, memoire GPU
Aucun texte d'avis ni user_id dans les sorties. Refuse d'ecraser un dossier existant.

Modele "fake:dim=16" : encodeur factice (hachage de mots) pour tester la chaine sans telechargement.

Usage :
  py scripts\\embed_reviews.py --texts data\\silver\\dev2_r00200\\texts.tsv --name dev2_minilm
  py scripts\\embed_reviews.py --texts data\\silver\\dev2_r00200\\texts.tsv --name essai --limit 500
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import random
import re
import shutil
import sys
import time
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_texts(path, body_only=False):
    """Retourne (lignes d'index, textes) dans l'ordre du fichier."""
    index, texts = [], []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {path} : {len(row)} colonnes")
            index.append(row[:6])  # review_key, parent_asin, split, month, rating, label3
            texts.append(row[7].strip() if body_only else (row[6] + ". " + row[7]).strip())
    return index, texts


class FakeEncoder:
    """Encodeur factice deterministe : sac de mots hache dans `dim` dimensions."""

    def __init__(self, dim):
        self.dim = dim

    def encode(self, texts, batch_size=64, **_kw):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def load_encoder(model_name, max_seq_length, fp16):
    if model_name.startswith("fake:dim="):
        return FakeEncoder(int(model_name.split("=")[1])), "cpu"
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if fp16 and device == "cuda":
        model.half()
    return model, device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--name", required=True, help="nom du dossier de sortie")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--body-only", action="store_true", help="texte = colonne 8 seulement (fichier de phrases)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None,help="nombre maximal de textes à encoder")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "embeddings"))
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")
    out_dir = os.path.join(a.out_root, a.name)
    if os.path.exists(out_dir):
        ap.error(f"Le dossier existe deja (pas d'ecrasement silencieux) : {out_dir}")

    index, texts = read_texts(a.texts, a.body_only)
    if a.limit and a.limit < len(texts):
        pick = sorted(random.Random(a.seed).sample(range(len(texts)), a.limit))
        index, texts = [index[i] for i in pick], [texts[i] for i in pick]
    print(f"{len(texts)} avis a encoder avec {a.model}")

    encoder, device = load_encoder(a.model, a.max_seq_length, not a.no_fp16)
    peak_mb = None
    t0 = time.perf_counter()
    if device == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()
    emb = encoder.encode(texts, batch_size=a.batch_size, show_progress_bar=True,
                         convert_to_numpy=True, normalize_embeddings=True)
    if device == "cuda":
        import torch
        torch.cuda.synchronize()
        peak_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    elapsed = time.perf_counter() - t0
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[0] != len(texts) or not np.isfinite(emb).all():
        raise SystemExit("Embeddings invalides (nombre de lignes ou valeurs non finies) : aucune sortie ecrite")

    tmp = out_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    np.save(os.path.join(tmp, "embeddings.npy"), emb.astype(np.float16))
    with open(os.path.join(tmp, "index.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for row in index:
            f.write("\t".join(row) + "\n")
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    if not a.model.startswith("fake:"):
        import sentence_transformers
        import torch
        import transformers
        versions.update({"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                         "transformers": transformers.__version__})
        if device == "cuda":
            versions["gpu"] = torch.cuda.get_device_name(0)
    manifest = {
        "name": a.name, "model": a.model, "device": device, "dtype_saved": "float16", "normalized": True,
        "n_reviews": int(emb.shape[0]), "dim": int(emb.shape[1]),
        "batch_size": a.batch_size, "max_seq_length": a.max_seq_length, "body_only": a.body_only,
        "fp16_inference": (not a.no_fp16) and device == "cuda", "limit": a.limit, "seed": a.seed,
        "texts_file": os.path.basename(a.texts), "texts_sha256": sha256_file(a.texts),
        "outputs_sha256": {n: sha256_file(os.path.join(tmp, n)) for n in ("embeddings.npy", "index.tsv")},
        "elapsed_seconds": round(elapsed, 1), "reviews_per_second": round(len(texts) / max(elapsed, 1e-9), 1),
        "peak_gpu_memory_mb": peak_mb, "versions": versions,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, out_dir)
    print(f"OK : {emb.shape} en {elapsed:.1f} s ({manifest['reviews_per_second']} avis/s) -> {out_dir}")


if __name__ == "__main__":
    main()
