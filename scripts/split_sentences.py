#!/usr/bin/env python3
"""Decoupe les avis en PHRASES (S5.5b) : un aspect se joue au niveau de la phrase, pas de l'avis entier.

Entree : texts.tsv du silver v2. Sortie dans <out-root>/<name>/ :
  sentences.tsv   meme format que texts.tsv (8 colonnes) : sentence_id (= review_key_numero), parent_asin, split,
                  month, rating, label3, titre vide, PHRASE. La note et le jeu sont ceux de l'avis d'origine.
  manifest.json   parametres, comptes, et mesure des MENTIONS D'ETOILES (fuite potentielle de la cible).
Regles (documentees, versionnees dans le manifeste) :
  - titre et texte sont decoupes separement ; coupures : . ! ? ; et les tirets entoures d'espaces ;
  - phrases dedoublonnees dans un meme avis ; moins de --min-words mots : ecartee ; plus de --max-words : coupee en blocs ;
  - une mention de nombre d'etoiles ("five stars", "4 star") est EFFACEE de la phrase (le reste est garde s'il est assez long).
Les phrases contiennent du texte d'avis : fichiers sous data/ (ignore par Git), a ne pas copier dans un message.
Refuse d'ecraser un dossier existant.

Usage :
  py scripts\\split_sentences.py --texts data\\silver\\dev2_r00200\\texts.tsv --name dev2
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES_VERSION = "v1"
SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s*;\s*|\s+[-\u2013\u2014]\s+")
WORD_RE = re.compile(r"\w+", re.UNICODE)
STARS_RE = re.compile(r"\b([1-5]|one|two|three|four|five)\s*-?\s*stars?\b", re.I)
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s):
    return " ".join(s.split())


def star_number(match):
    g = match.group(1).lower()
    return NUMBERS.get(g) or int(g)


def sentences_of(title, body, min_words, max_words, stats):
    """Liste ordonnee de phrases propres d'un avis (titre puis texte)."""
    out, seen = [], set()
    for text in (title, body):
        for part in SPLIT_RE.split(text):
            part = norm(part)
            if not part:
                continue
            if STARS_RE.search(part):
                stats["star_sentences"] += 1
                part = norm(STARS_RE.sub(" ", part))
            words = part.split()
            if len(WORD_RE.findall(part)) < min_words:
                stats["dropped_too_short"] += 1
                continue
            chunks = [part]
            if len(words) > max_words:
                stats["chunked_long"] += 1
                chunks = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
            for c in chunks:
                k = c.lower()
                if k in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(k)
                out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--min-words", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=60)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "sentences"))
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

    stats = collections.Counter()
    per_review, split_counts = [], collections.Counter()
    star_reviews = star_agree = 0
    star_by_rating = collections.defaultdict(lambda: [0, 0])
    with open(a.texts, encoding="utf-8", newline="") as fin, \
            open(os.path.join(tmp, "sentences.tsv"), "w", encoding="utf-8", newline="\n") as fout:
        for row in csv.reader(fin, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {a.texts} : {len(row)} colonnes")
            key, pa, split, month, rating, label, title, body = row
            stats["reviews_in"] += 1
            mentions = [star_number(m) for m in STARS_RE.finditer(title + " " + body)]
            if mentions:
                star_reviews += 1
                ok = mentions[0] == int(round(float(rating)))
                star_agree += ok
                star_by_rating[rating][0] += 1
                star_by_rating[rating][1] += ok
            sents = sentences_of(title, body, a.min_words, a.max_words, stats)
            per_review.append(len(sents))
            if sents:
                stats["reviews_with_sentences"] += 1
            for i, s in enumerate(sents):
                fout.write("\t".join([f"{key}_{i}", pa, split, month, rating, label, "", s]) + "\n")
                split_counts[split] += 1
    manifest = {
        "name": a.name, "rules_version": RULES_VERSION, "min_words": a.min_words, "max_words": a.max_words,
        "texts_file": os.path.basename(a.texts), "texts_sha256": sha256_file(a.texts),
        "reviews_in": stats["reviews_in"], "reviews_with_sentences": stats["reviews_with_sentences"],
        "sentences_out": sum(per_review), "sentences_per_split": dict(split_counts),
        "sentences_per_review": {"mean": round(statistics.mean(per_review), 2) if per_review else 0,
                                 "median": statistics.median(per_review) if per_review else 0,
                                 "max": max(per_review) if per_review else 0},
        "dropped_too_short": stats["dropped_too_short"], "chunked_long": stats["chunked_long"],
        "duplicates_removed": stats["duplicates"], "star_mentions_masked_in_sentences": stats["star_sentences"],
        "star_mentions": {
            "reviews_with_mention": star_reviews,
            "share_of_reviews": round(star_reviews / max(stats["reviews_in"], 1), 4),
            "first_mentioned_number_equals_rating": star_agree,
            "agreement_share": round(star_agree / star_reviews, 4) if star_reviews else None,
            "by_rating_[mentions, agreements]": {k: v for k, v in sorted(star_by_rating.items())},
        },
        "sentences_sha256": sha256_file(os.path.join(tmp, "sentences.tsv")),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, out_dir)
    m = manifest
    print(f"{m['reviews_in']} avis -> {m['sentences_out']} phrases ({m['sentences_per_review']['mean']} par avis en moyenne) ; "
          f"avis sans aucune phrase : {m['reviews_in'] - m['reviews_with_sentences']}")
    sm = m["star_mentions"]
    print(f"mentions d'etoiles : {sm['reviews_with_mention']} avis ({sm['share_of_reviews']:.1%}) ; le premier nombre cite "
          f"egale la note dans {sm['agreement_share']} des cas")
    print("sortie :", out_dir)


if __name__ == "__main__":
    main()
