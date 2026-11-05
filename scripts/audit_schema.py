#!/usr/bin/env python3
"""Audit de schéma S1 (lecture en streaming).

Audit seulement : aucune ligne n'est supprimée ni corrigée. Ne sert PAS à choisir
le corpus de travail (sélection par hachage prévue en S2).
N'affiche et n'enregistre jamais user_id.

Usage :
  py scripts\\audit_schema.py data\\raw\\Appliances.jsonl.gz --max-lines 200000
  py scripts\\audit_schema.py data\\raw\\Appliances.jsonl.gz --max-lines 0 --measure-memory --out docs\\audit_schema_report.json

--max-lines 0 : fichier entier.
"""
import argparse
import collections
import datetime
import gzip
import json
import os
import time
import tracemalloc
import zlib

SEC = (6.3e8, 4.1e9)    # 1990 .. 2099, en secondes
MS = (6.3e11, 4.1e12)   # idem, en millisecondes


def classify_ts(ts):
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return "invalide_type"
    if SEC[0] <= ts < SEC[1]:
        return "secondes"
    if MS[0] <= ts < MS[1]:
        return "millisecondes"
    return "hors_plage"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--max-lines", type=int, default=200000, help="0 = fichier entier")
    p.add_argument("--out", help="chemin d'un rapport JSON (sans user_id)")
    p.add_argument("--measure-memory", action="store_true")
    a = p.parse_args()

    if a.max_lines < 0:
        p.error("--max-lines doit etre positif ou egal a 0")
    if not os.path.isfile(a.path):
        p.error(f"Fichier introuvable : {a.path}")

    if a.measure_memory:
        tracemalloc.start()

    keys = collections.Counter()
    ratings = collections.Counter()
    ts_kinds = collections.Counter()
    years = collections.Counter()
    anomalies = collections.Counter()
    products = set()
    ts_range = {"secondes": [None, None], "millisecondes": [None, None]}
    n = conformes = 0
    now = time.time()
    truncated = None

    try:
        with gzip.open(a.path, "rt", encoding="utf-8") as f:
            for line in f:
                if a.max_lines and n >= a.max_lines:
                    break
                n += 1
                if not line.strip():
                    anomalies["ligne_vide"] += 1
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    anomalies["json_invalide"] += 1
                    continue
                if not isinstance(r, dict):
                    anomalies["json_non_objet"] += 1
                    continue

                keys.update(r.keys())
                motifs = []

                pa = r.get("parent_asin")
                if isinstance(pa, str) and pa.strip():
                    products.add(pa)
                else:
                    motifs.append("parent_asin_absent")

                rt = r.get("rating")
                if isinstance(rt, bool) or not isinstance(rt, (int, float)):
                    motifs.append("rating_non_numerique")
                    ratings["non_numerique"] += 1
                else:
                    ratings[rt] += 1
                    if not 1 <= rt <= 5:
                        motifs.append("rating_hors_1_5")

                has_text = any(
                    isinstance(x, str) and x.strip()
                    for x in (r.get("text"), r.get("title"))
                )
                if not has_text:
                    motifs.append("texte_vide")

                ts = r.get("timestamp")
                kind = classify_ts(ts)
                ts_kinds[kind] += 1
                if kind in ts_range:
                    sec = ts / 1000 if kind == "millisecondes" else ts
                    lo, hi = ts_range[kind]
                    ts_range[kind][0] = sec if lo is None else min(lo, sec)
                    ts_range[kind][1] = sec if hi is None else max(hi, sec)
                    if sec > now:
                        motifs.append("date_future")
                    year = datetime.datetime.fromtimestamp(sec, datetime.timezone.utc).year
                    years[year] += 1
                else:
                    motifs.append("timestamp_" + kind)

                if motifs:
                    for m in motifs:
                        anomalies[m] += 1
                else:
                    conformes += 1
    except (EOFError, OSError, zlib.error, UnicodeDecodeError) as e:
        truncated = f"{type(e).__name__}: {e}"

    def fmt(sec):
        if sec is None:
            return None
        return datetime.datetime.fromtimestamp(sec, datetime.timezone.utc).strftime("%Y-%m-%d")

    avec_anomalies = n - conformes
    report = {
        "fichier": os.path.basename(a.path),
        "lignes_lues": n,
        "lignes_conformes_criteres_provisoires": conformes,
        "lignes_avec_anomalies": avec_anomalies,
        "motifs_d_anomalie": dict(anomalies),
        "produits_distincts_avec_parent_asin": len(products),
        "champs": dict(keys),
        "notes": {str(k): v for k, v in sorted(ratings.items(), key=lambda kv: str(kv[0]))},
        "timestamp_types": dict(ts_kinds),
        "dates": {u: [fmt(v[0]), fmt(v[1])] for u, v in ts_range.items() if v[0] is not None},
        "avis_par_annee": dict(sorted(years.items())),
        "fichier_tronque_ou_corrompu": truncated,
    }

    print(f"lignes lues={n} conformes={conformes} avec_anomalies={avec_anomalies} "
          f"({avec_anomalies / max(n, 1):.2%})")
    print("motifs d'anomalie (une ligne peut en cumuler plusieurs) :", dict(anomalies))
    print(f"produits distincts avec parent_asin : {len(products)}")
    print("champs :", dict(keys))
    print("notes :", report["notes"])
    print("types de timestamp :", dict(ts_kinds))
    for unit, (lo, hi) in report["dates"].items():
        print(f"dates ({unit}) : {lo} -> {hi}")
    if len(report["dates"]) > 1:
        print("ATTENTION : unites de timestamp melangees (secondes ET millisecondes)")
    print("avis par annee :", report["avis_par_annee"])
    if truncated:
        print("ATTENTION : lecture interrompue, fichier peut-etre tronque :", truncated)
    if a.measure_memory:
        _, peak = tracemalloc.get_traced_memory()
        report["pic_memoire_python_mo"] = round(peak / 1024 / 1024, 1)
        print(f"pic memoire Python mesure : {report['pic_memoire_python_mo']} Mo")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print("rapport ecrit :", a.out)


if __name__ == "__main__":
    main()
