#!/usr/bin/env python3
"""export_splits.py - extrait (review_id, product_id, split, label3) d'un texts.tsv pour le Lakehouse (7A).

Entree : data/silver/<lot>/texts.tsv (8 colonnes : review_key, parent_asin, split, month, rating, label3, titre, texte).
Sortie : <out-root>/<name>/splits.tsv (4 colonnes separees par TAB, sans en-tete, SANS titre ni texte d'avis)
         + manifest.json (comptes par jeu et par classe, empreintes).
Refuse d'ecraser un dossier existant, refuse les cles en double et les jeux inconnus.

Usage :
  py scripts\\export_splits.py --texts data\\silver\\mid_r01000\\texts.tsv --name mid_r01000_splits
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "derived"))
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")
    out_dir = os.path.join(a.out_root, a.name)
    if os.path.exists(out_dir):
        ap.error(f"Le dossier existe deja (pas d'ecrasement) : {out_dir}")
    tmp = out_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    seen = set()
    per_split = collections.Counter()
    per_class = collections.defaultdict(collections.Counter)
    with open(a.texts, encoding="utf-8", newline="") as fin, \
            open(os.path.join(tmp, "splits.tsv"), "w", encoding="utf-8", newline="\n") as fout:
        for row in csv.reader(fin, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {a.texts} : {len(row)} colonnes")
            key, product, split, _month, _rating, label3 = row[:6]
            if key in seen:
                raise SystemExit(f"review_key en double : {key}")
            if split not in ("train", "val", "test"):
                raise SystemExit(f"Jeu inconnu '{split}' pour {key}")
            seen.add(key)
            fout.write(f"{key}\t{product}\t{split}\t{label3}\n")
            per_split[split] += 1
            per_class[split][label3] += 1
    manifest = {
        "name": a.name, "texts_file": os.path.basename(a.texts), "texts_sha256": sha256_file(a.texts),
        "rows": len(seen), "per_split": dict(per_split), "per_split_and_class": {k: dict(v) for k, v in per_class.items()},
        "splits_sha256": sha256_file(os.path.join(tmp, "splits.tsv")),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.replace(tmp, out_dir)
    print(f"{manifest['rows']} lignes ; par jeu : {manifest['per_split']}")
    print(f"par jeu et classe : {manifest['per_split_and_class']}")
    print("sortie :", out_dir)


if __name__ == "__main__":
    main()
    