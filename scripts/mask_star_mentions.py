#!/usr/bin/env python3
"""Efface dans le TEXTE des avis les mentions de la note (fuite de la cible) : S6.

Deux familles de motifs :
  etoiles  : "five stars", "4 star", "3-stars"           (celle mesuree par split_sentences.py)
  fraction : "5/5", "4 / 5", "3 out of 5", "five out of five"
Entree : texts.tsv. Sortie : <out-root>/<name>/texts.tsv (meme format, MEME ordre, memes cles, memes notes et jeux ;
seuls le titre et le texte changent) + manifest.json (comptes, accord entre le nombre cite et la note, avis devenus vides).
Un avis devenu vide est CONSERVE (la composition de val et de test ne change pas : comparaison equitable).
Les textes contiennent du texte d'avis : fichiers sous data/ (ignore par Git).

Usage :
  py scripts\\mask_star_mentions.py --texts data\\silver\\dev2_r00200\\texts.tsv --name dev2_masked
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES_VERSION = "v1"
NUM = r"(?:[1-5]|one|two|three|four|five)"
STARS_RE = re.compile(rf"\b({NUM})\s*-?\s*stars?\b", re.I)
FRACTION_RE = re.compile(rf"\b({NUM})\s*(?:/|out\s+of)\s*(?:5|five)\b", re.I)
WORD_RE = re.compile(r"\w+", re.UNICODE)
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_int(token):
    t = token.lower()
    return NUMBERS.get(t) or int(t)


def mask(text):
    """Texte sans mention de note, espaces normalises."""
    text = STARS_RE.sub(" ", text)
    text = FRACTION_RE.sub(" ", text)
    return " ".join(text.split())


def first_number(regex, text):
    m = regex.search(text)
    return to_int(m.group(1)) if m else None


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
        ap.error(f"Le dossier existe deja (pas d'ecrasement silencieux) : {out_dir}")
    tmp = out_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    n = changed = empty = 0
    fam = {"stars": [0, 0], "fraction": [0, 0], "any": [0, 0]}      # [avis avec mention, accords]
    with open(a.texts, encoding="utf-8", newline="") as fin, \
            open(os.path.join(tmp, "texts.tsv"), "w", encoding="utf-8", newline="\n") as fout:
        for row in csv.reader(fin, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {a.texts} : {len(row)} colonnes")
            n += 1
            title, body = row[6], row[7]
            full = title + " " + body
            rating = int(round(float(row[4])))
            hits = {"stars": first_number(STARS_RE, full), "fraction": first_number(FRACTION_RE, full)}
            for k, v in hits.items():
                if v is not None:
                    fam[k][0] += 1
                    fam[k][1] += v == rating
            present = [v for v in hits.values() if v is not None]
            if present:
                fam["any"][0] += 1
                fam["any"][1] += present[0] == rating
            new_title, new_body = mask(title), mask(body)
            if (new_title, new_body) != (" ".join(title.split()), " ".join(body.split())):
                changed += 1
            if not WORD_RE.search(new_title + new_body):
                empty += 1
            fout.write("\t".join(row[:6] + [new_title, new_body]) + "\n")
    share = lambda x: round(x[1] / x[0], 4) if x[0] else None
    manifest = {
        "name": a.name, "rules_version": RULES_VERSION, "texts_file": os.path.basename(a.texts),
        "texts_sha256": sha256_file(a.texts), "reviews": n, "reviews_modified": changed,
        "reviews_empty_after_masking": empty,
        "mentions": {k: {"reviews": v[0], "share_of_reviews": round(v[0] / max(n, 1), 4),
                         "first_number_equals_rating": v[1], "agreement_share": share(v)} for k, v in fam.items()},
        "output_sha256": sha256_file(os.path.join(tmp, "texts.tsv")),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, out_dir)
    m = manifest["mentions"]
    print(f"{n} avis ; modifies : {changed} ; devenus vides : {empty}")
    for k in ("stars", "fraction", "any"):
        print(f"  {k:<9} {m[k]['reviews']:>6} avis ({m[k]['share_of_reviews']:.1%}) ; nombre cite = note : {m[k]['agreement_share']}")
    print("sortie :", out_dir)


if __name__ == "__main__":
    main()
