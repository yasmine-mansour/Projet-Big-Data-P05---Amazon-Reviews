#!/usr/bin/env python3
"""intrusion_test.py - test d'intrus HUMAIN pour mesurer la coherence des themes (porte G2).

Principe : on te montre 6 phrases, 5 tirees du MEME theme et 1 "intrus" tiree d'un AUTRE theme ; tu designes
l'intrus. Si les themes sont coherents, l'intrus se voit ; si tu hesites, le theme est flou.
Hasard : 1 chance sur 6 (16,7 %).

Sous-commandes :
  make      genere une seance : data/annotation/<name>/items_sessionN.json (ce que tu vois) et key_sessionN.json
            (la CLE : ne l'ouvre pas avant d'avoir fini) ;
  repeat    re-presente les MEMES items dans un autre ordre et avec d'autres lettres (mesure de ton accord avec toi-meme) ;
  annotate  boucle interactive : affiche un item, enregistre ta reponse (reprise automatique si tu t'arretes) ;
  score     precision globale et par theme, et accord entre deux seances.

Les phrases viennent du jeu VAL (jamais vu par KMeans). Les fichiers contiennent des phrases d'avis : sous data/
(ignore par Git). Ne copie jamais ces phrases dans un message ; le fichier de resultats de `score` ne contient aucun texte.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LETTERS = "ABCDEF"
WORD_RE = re.compile(r"\w+", re.UNICODE)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_letter(x):
    return len(x) == 1 and x in LETTERS


def session_paths(root, name, session):
    d = os.path.join(root, name)
    return (d, os.path.join(d, f"items_session{session}.json"), os.path.join(d, f"key_session{session}.json"),
            os.path.join(d, f"answers_session{session}.tsv"))


def refuse_existing(paths):
    for p in (paths[1], paths[2]):
        if os.path.exists(p):
            raise SystemExit(f"Fichier deja existant (pas d'ecrasement) : {p}")


def read_sentences(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Fichier introuvable : {path}")
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {path} : {len(row)} colonnes")
            out[row[0]] = {"product": row[1], "text": row[7]}
    return out


def read_labels(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Fichier introuvable : {path}")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 3:
                out[parts[0]] = (parts[1], int(parts[2]))
    return out


def near_themes(path, n_themes, top=5):
    """Pour chaque theme, ses `top` themes les plus proches (cosinus des centres) ; vide si le fichier manque."""
    if not path or not os.path.isfile(path):
        return {}
    import numpy as np
    c = np.load(path).astype(np.float64)
    c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    sim = c @ c.T
    np.fill_diagonal(sim, -2.0)
    return {t: [int(j) for j in np.argsort(-sim[t])[:top]] for t in range(min(n_themes, len(c)))}


def write_session(paths, items, keys, meta, session):
    d, items_path, key_path, _ = paths
    os.makedirs(d, exist_ok=True)
    with open(items_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"session": session, "items": items}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(key_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"session": session, "meta": meta, "items": keys}, f, ensure_ascii=False, indent=1)
        f.write("\n")


def cmd_make(a):
    paths = session_paths(a.root, a.name, a.session)
    refuse_existing(paths)
    if a.items_per_theme < 1:
        raise SystemExit("--items-per-theme doit valoir au moins 1")
    sentences, labels = read_sentences(a.sentences), read_labels(a.labels)
    pools = collections.defaultdict(list)
    for sid, (split, theme) in labels.items():
        s = sentences.get(sid)
        if s is None or split != a.split:
            continue
        if a.min_words <= len(WORD_RE.findall(s["text"])) <= a.max_words:
            pools[theme].append(sid)
    themes = sorted(pools)
    if len(themes) < 2:
        raise SystemExit("Moins de deux themes exploitables (verifie --split, --min-words et les fichiers)")
    rng = random.Random(a.seed)
    for t in themes:
        pools[t].sort()
        rng.shuffle(pools[t])
    near = near_themes(a.centroids or os.path.join(os.path.dirname(a.labels), "centroids.npy"), max(themes) + 1)
    used, entries, skipped = set(), [], []

    def pick(theme, n, banned_products):
        chosen, products = [], set(banned_products)
        for sid in pools[theme]:
            p = sentences[sid]["product"]
            if sid in used or p in products:
                continue
            chosen.append(sid)
            products.add(p)
            if len(chosen) == n:
                return chosen
        return None

    for t in themes:
        for i in range(a.items_per_theme):
            group = pick(t, 5, ())
            if group is None:
                skipped.append({"theme": t, "item": i, "raison": "moins de 5 phrases de produits distincts disponibles"})
                break
            near_here = [o for o in near.get(t, []) if o in pools and o != t]
            if i % 2 == 1 and near_here:
                candidates, difficulty = list(near_here), "proche"
            else:
                candidates, difficulty = [o for o in themes if o != t], "aleatoire"
            rng.shuffle(candidates)
            banned = {sentences[s]["product"] for s in group}
            found = None
            for o in candidates:
                got = pick(o, 1, banned)
                if got:
                    found = (o, got[0])
                    break
            if found is None:
                skipped.append({"theme": t, "item": i, "raison": "aucune intruse disponible"})
                continue
            used.update(group)
            used.add(found[1])
            entries.append({"uid": f"t{t:02d}-{i}", "theme": t, "intruder_theme": found[0], "difficulty": difficulty,
                            "sids": group + [found[1]]})
    if not entries:
        raise SystemExit("Aucun item genere")
    rng.shuffle(entries)
    items, keys = [], []
    for n, e in enumerate(entries, 1):
        order = list(range(6))
        rng.shuffle(order)
        option_sids = [e["sids"][j] for j in order]
        keys.append({"item_id": n, "uid": e["uid"], "theme": e["theme"], "intruder_theme": e["intruder_theme"],
                     "difficulty": e["difficulty"], "option_sids": option_sids, "intruder_sid": e["sids"][5],
                     "intruder_letter": LETTERS[order.index(5)]})
        items.append({"item_id": n, "options": [sentences[s]["text"] for s in option_sids]})
    meta = {"name": a.name, "created_utc": utc_now(), "params": {"split": a.split, "items_per_theme": a.items_per_theme,
            "min_words": a.min_words, "max_words": a.max_words, "seed": a.seed},
            "sentences_sha256": sha256_file(a.sentences), "labels_sha256": sha256_file(a.labels),
            "themes_evaluated": themes, "items": len(entries), "skipped": skipped}
    write_session(paths, items, keys, meta, a.session)
    print(f"{len(entries)} items pour {len(themes)} themes ; ignores : {len(skipped)}")
    print(f"Pour annoter : py scripts\\intrusion_test.py annotate --name {a.name} --session {a.session}")
    print("N'ouvre PAS key_session*.json avant d'avoir termine.")


def cmd_repeat(a):
    paths = session_paths(a.root, a.name, a.session)
    refuse_existing(paths)
    src_key = session_paths(a.root, a.name, a.from_session)[2]
    if not os.path.isfile(src_key):
        raise SystemExit(f"Cle de la seance source introuvable : {src_key}")
    with open(src_key, encoding="utf-8") as f:
        src = json.load(f)
    sentences = read_sentences(a.sentences)
    rng = random.Random(a.seed + 1000 * a.session)
    entries = list(src["items"])
    rng.shuffle(entries)
    items, keys = [], []
    for n, e in enumerate(entries, 1):
        sids = list(e["option_sids"])
        rng.shuffle(sids)
        keys.append({"item_id": n, "uid": e["uid"], "theme": e["theme"], "intruder_theme": e["intruder_theme"],
                     "difficulty": e["difficulty"], "option_sids": sids, "intruder_sid": e["intruder_sid"],
                     "intruder_letter": LETTERS[sids.index(e["intruder_sid"])]})
        items.append({"item_id": n, "options": [sentences[s]["text"] for s in sids]})
    meta = {"name": a.name, "created_utc": utc_now(), "repeat_of_session": a.from_session, "items": len(entries)}
    write_session(paths, items, keys, meta, a.session)
    print(f"Seance {a.session} creee : les {len(entries)} memes items de la seance {a.from_session}, melanges.")


def cmd_annotate(a):
    _, items_path, _, answers_path = session_paths(a.root, a.name, a.session)
    if not os.path.isfile(items_path):
        raise SystemExit(f"Seance introuvable : {items_path} (lance d'abord la sous-commande make)")
    with open(items_path, encoding="utf-8") as f:
        items = json.load(f)["items"]
    done = set()
    if os.path.isfile(answers_path):
        with open(answers_path, encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if parts and parts[0].isdigit():
                    done.add(int(parts[0]))
    else:
        with open(answers_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("item_id\tanswer\tseconds\ttimestamp_utc\n")
    todo = [it for it in items if it["item_id"] not in done]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not todo:
        print("Tout est deja annote.")
        return
    print("Une de ces 6 phrases ne parle PAS du meme sujet que les 5 autres : c'est l'intrus.")
    print("Reponds par une lettre A-F, '?' si tu ne sais pas, 'q' pour t'arreter (reprise possible).")
    with open(answers_path, "a", encoding="utf-8", newline="\n") as out:
        for pos, it in enumerate(todo, 1):
            print(f"\n--- Item {it['item_id']} / {len(items)} (restants : {len(todo) - pos + 1}) ---")
            for letter, text in zip(LETTERS, it["options"]):
                print(f"  {letter}. {text}")
            t0 = time.time()
            while True:
                try:
                    ans = input("Intrus [A-F ? q] : ").strip().upper()
                except EOFError:
                    ans = "Q"
                if ans == "Q":
                    print("Arret : tes reponses sont enregistrees ; relance la meme commande pour reprendre.")
                    return
                if ans == "?" or is_letter(ans):
                    break
                print("Reponse invalide.")
            out.write(f"{it['item_id']}\t{ans}\t{time.time() - t0:.1f}\t{utc_now()}\n")
            out.flush()
    print("\nSeance terminee.")


def load_answers(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Fichier de reponses introuvable : {path}")
    answers = {}
    with open(path, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3 and parts[0].isdigit():
                answers[int(parts[0])] = (parts[1], float(parts[2]))
    return answers


def load_session(root, name, session):
    _, _, key_path, answers_path = session_paths(root, name, session)
    if not os.path.isfile(key_path):
        raise SystemExit(f"Cle introuvable : {key_path}")
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)["items"]
    answers = load_answers(answers_path)
    rows = []
    for e in key:
        got = answers.get(e["item_id"])
        if got is None:
            continue
        letter, seconds = got
        rows.append({"uid": e["uid"], "theme": e["theme"], "difficulty": e["difficulty"], "answer": letter,
                     "correct": letter == e["intruder_letter"], "unknown": letter == "?",
                     "chosen_sid": e["option_sids"][LETTERS.index(letter)] if is_letter(letter) else None,
                     "seconds": seconds})
    return rows, len(key)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def read_terms(path):
    out = {}
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^theme\s+(\d+)\s*\|", line)
                if m:
                    out[int(m.group(1))] = line.rstrip("\n").split("|")[-1].strip()
    return out


def summarize(rows, items_total):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    by_theme = collections.defaultdict(lambda: [0, 0])
    by_diff = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_theme[r["theme"]][0] += 1
        by_theme[r["theme"]][1] += r["correct"]
        by_diff[r["difficulty"]][0] += 1
        by_diff[r["difficulty"]][1] += r["correct"]
    return {
        "answered": n, "items_total": items_total, "correct": k,
        "accuracy": round(k / n, 4) if n else None, "ci95_wilson": wilson(k, n),
        "unknown": sum(r["unknown"] for r in rows),
        "median_seconds": round(statistics.median([r["seconds"] for r in rows]), 1) if rows else None,
        "by_difficulty": {d: {"n": v[0], "correct": v[1], "accuracy": round(v[1] / v[0], 4)} for d, v in sorted(by_diff.items())},
        "by_theme": {str(t): {"n": v[0], "correct": v[1], "accuracy": round(v[1] / v[0], 4)} for t, v in sorted(by_theme.items())},
    }


def agreement(rows1, rows2):
    d1, d2 = {r["uid"]: r for r in rows1}, {r["uid"]: r for r in rows2}
    common = sorted(set(d1) & set(d2))
    if not common:
        return None
    same = [d1[u]["chosen_sid"] == d2[u]["chosen_sid"] for u in common
            if d1[u]["chosen_sid"] is not None and d2[u]["chosen_sid"] is not None]
    c1, c2 = [d1[u]["correct"] for u in common], [d2[u]["correct"] for u in common]
    n = len(common)
    p_o = sum(a == b for a, b in zip(c1, c2)) / n
    pa, pb = sum(c1) / n, sum(c2) / n
    p_e = pa * pb + (1 - pa) * (1 - pb)
    return {"common_items": n, "items_compared_for_choice": len(same),
            "same_chosen_sentence_share": round(sum(same) / len(same), 4) if same else None,
            "same_correctness_share": round(p_o, 4),
            "cohen_kappa_on_correctness": round((p_o - p_e) / (1 - p_e), 4) if p_e < 1 else None}


def cmd_score(a):
    terms = read_terms(a.terms)
    summaries, all_rows = [], []
    for s in a.sessions:
        rows, total = load_session(a.root, a.name, s)
        summ = summarize(rows, total)
        summ["session"] = s
        summaries.append(summ)
        all_rows.append(rows)
        print(f"\n=== Seance {s} : {summ['answered']}/{total} items ; precision {summ['accuracy']} "
              f"(IC95 {summ['ci95_wilson']}) ; hasard = {1 / 6:.3f} ; 'je ne sais pas' : {summ['unknown']} ; "
              f"mediane {summ['median_seconds']} s par item")
        for d, v in summ["by_difficulty"].items():
            print(f"  intrus {d:<10} : {v['correct']}/{v['n']} = {v['accuracy']}")
        print("  par theme (du plus faible au plus fort ; n est petit : indicatif) :")
        for t, v in sorted(summ["by_theme"].items(), key=lambda kv: (kv[1]["accuracy"], int(kv[0]))):
            print(f"   theme {int(t):>2} : {v['correct']}/{v['n']}  {terms.get(int(t), '')[:70]}")
    agr = agreement(all_rows[0], all_rows[1]) if len(all_rows) >= 2 else None
    if agr:
        print(f"\n=== Accord entre les seances {a.sessions[0]} et {a.sessions[1]} : {agr}")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{stamp}_intrus_{a.name}.json")
    if os.path.exists(path):
        raise SystemExit(f"Journal deja existant : {path}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"name": a.name, "created_utc": stamp, "chance_level": round(1 / 6, 4),
                   "sessions": summaries, "agreement": agr}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("\njournal :", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--name", required=True, help="nom de la configuration de themes, ex. dev2_sent_en_c_k30")
        p.add_argument("--root", default=os.path.join(ROOT, "data", "annotation"))

    p = sub.add_parser("make", help="genere une seance")
    common(p)
    p.add_argument("--sentences", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--centroids")
    p.add_argument("--session", type=int, default=1)
    p.add_argument("--split", default="val")
    p.add_argument("--items-per-theme", type=int, default=3)
    p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--max-words", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_make)

    p = sub.add_parser("repeat", help="re-presente les memes items melanges")
    common(p)
    p.add_argument("--sentences", required=True)
    p.add_argument("--from-session", type=int, default=1)
    p.add_argument("--session", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_repeat)

    p = sub.add_parser("annotate", help="annotation interactive")
    common(p)
    p.add_argument("--session", type=int, default=1)
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("score", help="calcule les scores")
    common(p)
    p.add_argument("--sessions", type=int, nargs="+", default=[1])
    p.add_argument("--terms", help="fichier docs/themes/<config>_terms.txt, pour afficher les termes de chaque theme")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "docs", "experiments"))
    p.set_defaults(func=cmd_score)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
