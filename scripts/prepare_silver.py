#!/usr/bin/env python3
"""prepare_silver.py - extracteur silver P05 (lecture en streaming, ni Spark ni Pandas).

Lit les avis JSONL(.gz), selectionne des produits de facon deterministe (hachage de
parent_asin), valide, deduplique, nettoie (regles NLP versionnees) et ecrit dans
<out-root>/<run-id>/ :
  tokens.tsv         review_key <TAB> parent_asin <TAB> tokens separes par des espaces   (MR1/MR2)
  ratings.tsv        review_key <TAB> parent_asin <TAB> YYYY-MM <TAB> rating             (MR3)
  texts.tsv          review_key, parent_asin, split, month, rating, label3, title, text  (modeles)
  manifest.json      parametres, versions, comptes, empreintes SHA256 des sorties
  quality_report.json  compteurs de rejets par motif et controles d'invariants

Aucune statistique distribuee n'est calculee ici : MR1/MR2/MR3 (Java) s'en chargent.
N'ecrit jamais user_id. Refuse d'ecraser un run existant. Un run interrompu ne laisse
aucun dossier de sortie valide (ecriture dans <run-id>.tmp puis renommage).

Exemple :
  py scripts\\prepare_silver.py data\\raw\\Appliances.jsonl.gz --level dev --rate 0.02 ^
     --out-root data\\silver --input-sha256 <SHA256>
"""
import argparse
import collections
import datetime
import gzip
import hashlib
import html
import json
import os
import platform
import re
import shutil
import statistics
import sys
import time
import unicodedata

SCRIPT_VERSION = "1.1.0"
TS_SEC = (6.3e8, 4.1e9)     # 1990 .. 2099 en secondes
TS_MS = (6.3e11, 4.1e12)    # idem en millisecondes
TAG_RE = re.compile(r"<[^>]*>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TOKEN_RE = re.compile(r"[^\W_]+")
WS_RE = re.compile(r"\s+")
ASIN_RE = re.compile(r"[A-Za-z0-9_\-]+")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_params(params_path):
    with open(params_path, encoding="utf-8") as f:
        params = json.load(f)
    sw_path = os.path.join(ROOT, params["stopwords_file"])
    with open(sw_path, encoding="utf-8") as f:
        stop = set(f.read().split())
    neg = set(params["keep_negations"])
    stop -= neg
    return params, stop, neg, sw_path


def tokenize(text, params, stop, neg):
    t = html.unescape(text)
    t = TAG_RE.sub(" ", t)
    t = unicodedata.normalize("NFKC", t).lower().replace("\u2019", "'")
    t = URL_RE.sub(" ", t)
    t = re.sub(r"\bcan't\b|\bcannot\b", "can not", t)
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"n't\b", " not", t)
    out = []
    for tok in TOKEN_RE.findall(t):
        if tok in neg:
            out.append(tok)
            continue
        if params["drop_pure_numbers"] and tok.isdigit():
            continue
        if len(tok) < params["min_token_length"] or len(tok) > params["max_token_length"]:
            continue
        if tok in stop:
            continue
        out.append(tok)
    return out


def minimal_text(s):
    """Texte peu transforme pour les modeles : HTML retire, casse et ponctuation conservees."""
    t = html.unescape(s)
    t = TAG_RE.sub(" ", t)
    t = unicodedata.normalize("NFKC", t)
    return WS_RE.sub(" ", t).strip()


def split_of(parent_asin, cfg, buckets):
    """Jeu d'appartenance determine par le produit : un produit n'est jamais dans deux jeux."""
    b = bucket_of(parent_asin, cfg["salt"], buckets)
    if b < cfg["train_max"]:
        return "train"
    if b < cfg["val_max"]:
        return "val"
    return "test"


def label3(rating):
    """Classe de notation (etiquette proxy) : low < 2.5 <= neutral < 3.5 <= high."""
    return "low" if rating < 2.5 else ("neutral" if rating < 3.5 else "high")


def to_month(ts, now):
    """Retourne (YYYY-MM, None) ou (None, motif)."""
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return None, "timestamp_invalide"
    if TS_SEC[0] <= ts < TS_SEC[1]:
        sec = ts
    elif TS_MS[0] <= ts < TS_MS[1]:
        sec = ts / 1000
    else:
        return None, "timestamp_invalide"
    if sec > now:
        return None, "date_future"
    d = datetime.datetime.fromtimestamp(sec, datetime.timezone.utc)
    return f"{d.year:04d}-{d.month:02d}", None


def bucket_of(parent_asin, salt, buckets):
    h = hashlib.sha256(f"{salt}|{parent_asin}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) % buckets


def review_digest(r, pa):
    parts = [str(r.get("user_id") or ""), str(r.get("asin") or ""), pa,
             str(r.get("timestamp")), str(r.get("title") or ""), str(r.get("text") or "")]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--level", required=True, help="nom du lot : toy, dev, mid, full")
    ap.add_argument("--rate", type=float, required=True, help="part des produits conserves, 0 < rate <= 1")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--params", default=os.path.join(ROOT, "config", "prep_params.json"))
    ap.add_argument("--input-sha256", default=None, help="empreinte du fichier d'entree (provenance)")
    ap.add_argument("--min-reviews", type=int, default=20, help="seuil d'effectif (statistique seulement)")
    a = ap.parse_args()

    if not 0 < a.rate <= 1:
        ap.error("--rate doit etre dans ]0, 1]")
    if not os.path.isfile(a.input):
        ap.error(f"Fichier introuvable : {a.input}")
    params, stop, neg, sw_path = load_params(a.params)

    run_id = a.run_id or f"{a.level}_r{round(a.rate * 10000):05d}"
    out_dir = os.path.join(a.out_root, run_id)
    tmp_dir = out_dir + ".tmp"
    if os.path.exists(out_dir):
        ap.error(f"Le run existe deja (pas d'ecrasement silencieux) : {out_dir}")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)

    salt = params["selection"]["salt"]
    buckets = params["selection"]["buckets"]
    threshold = round(a.rate * buckets)
    now = time.time()
    started = utc_now_iso()
    t0 = time.time()

    lines_read = not_selected = in_selection = 0
    unassignable = collections.Counter()   # lignes sans parent_asin exploitable (tout le fichier)
    rej = collections.Counter()            # rejets parmi les lignes de la selection
    seen = {}                              # clef courte -> reste de l'empreinte
    all_products, selected_products = set(), set()
    per_product = collections.Counter()
    kept = 0

    tokens_path = os.path.join(tmp_dir, "tokens.tsv")
    ratings_path = os.path.join(tmp_dir, "ratings.tsv")
    texts_path = os.path.join(tmp_dir, "texts.tsv")
    split_reviews = collections.Counter()
    split_products = collections.defaultdict(set)
    label_counts = collections.Counter()
    opener = gzip.open if a.input.endswith(".gz") else open
    try:
        with opener(a.input, "rb") as fin, \
                open(tokens_path, "w", encoding="utf-8", newline="\n") as ft, \
                open(ratings_path, "w", encoding="utf-8", newline="\n") as fr, \
                open(texts_path, "w", encoding="utf-8", newline="\n") as fx:
            for raw in fin:
                lines_read += 1
                if not raw.strip():
                    unassignable["ligne_vide"] += 1
                    continue
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    unassignable["encodage_invalide"] += 1
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    unassignable["json_invalide"] += 1
                    continue
                if not isinstance(r, dict):
                    unassignable["json_non_objet"] += 1
                    continue
                pa = r.get("parent_asin")
                if not (isinstance(pa, str) and pa.strip()):
                    unassignable["parent_asin_absent"] += 1
                    continue
                pa = pa.strip()
                if not ASIN_RE.fullmatch(pa):
                    unassignable["parent_asin_format_invalide"] += 1
                    continue
                all_products.add(pa)
                if bucket_of(pa, salt, buckets) >= threshold:
                    not_selected += 1
                    continue
                in_selection += 1
                selected_products.add(pa)

                rt = r.get("rating")
                if isinstance(rt, bool) or not isinstance(rt, (int, float)) or not 1 <= rt <= 5:
                    rej["rating_invalide"] += 1
                    continue
                month, why = to_month(r.get("timestamp"), now)
                if why:
                    rej[why] += 1
                    continue
                text = " ".join(x for x in (r.get("title"), r.get("text")) if isinstance(x, str))
                if not text.strip():
                    rej["texte_vide"] += 1
                    continue

                digest = review_digest(r, pa)
                k, v = int(digest[:16], 16), int(digest[16:32], 16)
                prev = seen.get(k)
                if prev is None:
                    seen[k] = v
                elif prev == v:
                    rej["doublon_exact"] += 1
                    continue
                else:
                    raise SystemExit("Collision de review_key detectee : changer le schema de cle.")

                toks = tokenize(text, params, stop, neg)
                if not toks:
                    rej["texte_vide_apres_nettoyage"] += 1
                    continue

                key = digest[:16]
                ft.write(f"{key}\t{pa}\t{' '.join(toks)}\n")
                fr.write(f"{key}\t{pa}\t{month}\t{float(rt):.1f}\n")
                sp = split_of(pa, params["split"], buckets)
                lb = label3(float(rt))
                title_t = minimal_text(r["title"]) if isinstance(r.get("title"), str) else ""
                body_t = minimal_text(r["text"]) if isinstance(r.get("text"), str) else ""
                fx.write(f"{key}\t{pa}\t{sp}\t{month}\t{float(rt):.1f}\t{lb}\t{title_t}\t{body_t}\n")
                split_reviews[sp] += 1
                split_products[sp].add(pa)
                label_counts[f"{sp}/{lb}"] += 1
                per_product[pa] += 1
                kept += 1
    except (EOFError, OSError, ValueError) as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise SystemExit(f"Entree corrompue ou illisible, run invalide (aucune sortie conservee) : {e}")

    assert lines_read == sum(unassignable.values()) + not_selected + in_selection, "invariant 1"
    assert in_selection == kept + sum(rej.values()), "invariant 2"

    counts = sorted(per_product.values())
    quality = {
        "lignes_lues": lines_read,
        "lignes_sans_parent_asin_exploitable": dict(unassignable),
        "lignes_hors_selection": not_selected,
        "lignes_dans_selection": in_selection,
        "rejets_dans_selection": dict(rej),
        "avis_conserves": kept,
        "avis_par_jeu": dict(split_reviews),
        "produits_par_jeu": {k: len(v) for k, v in split_products.items()},
        "classes_par_jeu": dict(label_counts),
        "invariants_ok": True,
        "produits_vus_dans_le_fichier": len(all_products),
        "produits_selectionnes": len(selected_products),
        "produits_avec_au_moins_un_document": len(per_product),
        "avis_par_produit_min": counts[0] if counts else None,
        "avis_par_produit_median": statistics.median(counts) if counts else None,
        "avis_par_produit_max": counts[-1] if counts else None,
        f"produits_avec_au_moins_{a.min_reviews}_avis": sum(1 for c in counts if c >= a.min_reviews),
        "taux_conservation_produits": round(len(selected_products) / max(len(all_products), 1), 6),
        "taux_conservation_avis_dans_selection": round(kept / max(in_selection, 1), 6),
    }
    with open(os.path.join(tmp_dir, "quality_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(quality, f, ensure_ascii=False, indent=2)
        f.write("\n")

    manifest = {
        "run_id": run_id,
        "level": a.level,
        "rate": a.rate,
        "selection": {"unit": "parent_asin", "salt": salt, "buckets": buckets, "threshold": threshold},
        "script": {"name": "prepare_silver.py", "version": SCRIPT_VERSION},
        "prep_params_file": os.path.basename(a.params),
        "prep_params_sha256": sha256_file(a.params),
        "stopwords_sha256": sha256_file(sw_path),
        "prep_params": params,
        "input": {"file": os.path.basename(a.input), "size_bytes": os.path.getsize(a.input),
                  "sha256": a.input_sha256},
        "N_products": len(per_product),
        "N_reviews": kept,
        "outputs": {n: {"size_bytes": os.path.getsize(os.path.join(tmp_dir, n)),
                        "sha256": sha256_file(os.path.join(tmp_dir, n))}
                    for n in ("tokens.tsv", "ratings.tsv", "texts.tsv", "quality_report.json")},
        "python": platform.python_version(),
        "started_utc": started,
        "finished_utc": utc_now_iso(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(tmp_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")

    os.replace(tmp_dir, out_dir)
    print(f"run={run_id} lignes={lines_read} dans_selection={in_selection} conserves={kept} "
          f"produits(N)={len(per_product)}")
    print("rejets dans la selection :", dict(rej))
    print("lignes sans parent_asin exploitable :", dict(unassignable))
    print("sortie :", out_dir)


if __name__ == "__main__":
    main()
