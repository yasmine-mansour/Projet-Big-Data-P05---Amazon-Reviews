#!/usr/bin/env python3
"""Regroupement en themes (S5.5) : compare des modeles d'embeddings et des nombres de themes par des MESURES.

Pour chaque modele (dossier de data/embeddings) et chaque k :
  - KMeans ajuste sur le jeu TRAIN uniquement ; val et test sont affectes au centre le plus proche ;
  - STABILITE : indice de Rand ajuste (ARI) moyen entre graines differentes (train, et val affecte) ;
  - COHERENCE : NPMI moyen des 10 termes les plus caracteristiques de chaque theme (c-TF-IDF). Les co-occurrences
    sont comptees sur un CORPUS DE REFERENCE (tous les avis du jeu), comme dans la definition usuelle de la
    coherence de themes : sur les avis train (qui ont servi a choisir les termes) ET sur les avis val (jamais vus) ;
  - EQUILIBRE : part du plus grand theme, nombre de themes tres petits (< 0,5 % des avis), entropie normalisee ;
  - SILHOUETTE sur un echantillon (indicatif : une mesure faible sur des embeddings de phrases) ;
  - LANGUE : themes dominés par des avis probablement non anglais (heuristique de language_share.py) ;
  - NOTES (descriptif, PAS un critere de choix) : part de la variance des notes (jeu val) expliquee par les themes.
Aucune mesure ne suffit seule : le choix final se fait avec la relecture humaine (etape 5.6).
Sorties : journal JSON (docs/experiments) ; avec --dump MODELE:K, fichiers de termes (docs/themes, mots du corpus
seulement) et affectations (data/themes, cles d'avis + numero de theme, sans texte).

Usage :
  py scripts\\theme_clustering.py --models dev2_minilm_en dev2_minilm_multi --texts data\\silver\\dev2_r00200\\texts.tsv
  py scripts\\theme_clustering.py --models dev2_minilm_en --k-grid 20 --dump dev2_minilm_en:20 --texts ...
"""
import argparse
import csv
import datetime
import importlib.util
import itertools
import json
import math
import os
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP_TERMS = 10


def load_language_module():
    spec = importlib.util.spec_from_file_location("language_share", os.path.join(ROOT, "scripts", "language_share.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_texts(path):
    """review_key -> (texte, note)."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 8:
                raise SystemExit(f"Ligne mal formee dans {path} : {len(row)} colonnes")
            out[row[0]] = ((row[6] + " " + row[7]).strip(), float(row[4]))
    return out


def load_model(emb_root, name):
    d = os.path.join(emb_root, name)
    emb = np.load(os.path.join(d, "embeddings.npy")).astype(np.float32)
    with open(os.path.join(d, "index.tsv"), encoding="utf-8", newline="") as f:
        index = [line.rstrip("\r\n").split("\t") for line in f if line.strip()]
    if emb.shape[0] != len(index):
        raise SystemExit(f"{name} : {emb.shape[0]} embeddings mais {len(index)} lignes d'index")
    return emb, index


def c_tfidf_top_terms(X, labels, k, vocab, top=TOP_TERMS):
    """c-TF-IDF (une 'classe' = un theme) : termes les plus caracteristiques de chaque theme."""
    n_terms = X.shape[1]
    class_counts = np.zeros((k, n_terms), dtype=np.float64)
    for c in range(k):
        rows = np.where(labels == c)[0]
        if len(rows):
            class_counts[c] = np.asarray(X[rows].sum(axis=0)).ravel()
    words_per_class = class_counts.sum(axis=1, keepdims=True)
    words_per_class[words_per_class == 0] = 1.0
    tf = class_counts / words_per_class
    term_total = class_counts.sum(axis=0)
    avg_words = words_per_class.mean()
    idf = np.log(1.0 + avg_words / np.maximum(term_total, 1.0))
    w = tf * idf
    tops = []
    for c in range(k):
        order = sorted(range(n_terms), key=lambda t: (-w[c, t], vocab[t]))[:top]  # departage stable
        tops.append(order)
    return tops


def npmi_coherence(B, term_ids):
    """NPMI moyen sur les paires de termes (co-occurrence au niveau de l'avis) ; B : matrice binaire avis x termes."""
    n_docs = B.shape[0]
    sub = B[:, term_ids].toarray().astype(np.float64)
    co = sub.T @ sub
    df = np.diag(co)
    vals = []
    for i, j in itertools.combinations(range(len(term_ids)), 2):
        if co[i, j] == 0:
            vals.append(-1.0)
            continue
        p_ij = co[i, j] / n_docs
        pmi = math.log(p_ij / ((df[i] / n_docs) * (df[j] / n_docs)))
        denom = -math.log(p_ij)
        vals.append(pmi / denom if denom > 0 else 1.0)
    return float(np.mean(vals)) if vals else 0.0


def normalized_entropy(sizes):
    p = np.asarray(sizes, dtype=np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum() / math.log(len(sizes))) if len(sizes) > 1 else 0.0


def eta_squared(values, labels):
    """Part de la variance de `values` expliquee par les groupes `labels`."""
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    between = 0.0
    for c in np.unique(labels):
        g = values[labels == c]
        between += len(g) * (g.mean() - values.mean()) ** 2
    return float(between / total)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--k-grid", nargs="+", type=int, default=[10, 15, 20, 30, 40])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--silhouette-sample", type=int, default=3000)
    ap.add_argument("--lang-threshold", type=float, default=0.08)
    ap.add_argument("--lang-min-words", type=int, default=8)
    ap.add_argument("--also-within-cluster", action="store_true",help="diagnostic : NPMI calcule seulement sur les avis du theme (NE PAS utiliser pour choisir)")
    ap.add_argument("--max-train", type=int, default=0, help="essai rapide : sous-echantillon aleatoire du train")
    ap.add_argument("--dump", nargs="*", default=[], help="MODELE:K a ecrire (termes + affectations)")
    ap.add_argument("--emb-root", default=os.path.join(ROOT, "data", "embeddings"))
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "docs", "experiments"))
    ap.add_argument("--themes-docs", default=os.path.join(ROOT, "docs", "themes"))
    ap.add_argument("--themes-data", default=os.path.join(ROOT, "data", "themes"))
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")
    if a.seeds < 2:
        ap.error("--seeds doit valoir au moins 2 (la stabilite compare des graines)")
    dump = {tuple(d.rsplit(":", 1)) for d in a.dump}
    for m, _k in dump:
        if m not in a.models:
            ap.error(f"--dump : le modele {m} n'est pas dans --models")

    lang = load_language_module()
    with open(os.path.join(ROOT, "config", "stopwords_en.txt"), encoding="utf-8") as f:
        stop = sorted(set(f.read().split()))
    texts = read_texts(a.texts)

    models = {}
    canon = None
    for name in a.models:
        emb, index = load_model(a.emb_root, name)
        keys = [r[0] for r in index]
        if canon is None:
            canon = (keys, index)
        elif keys != canon[0]:
            raise SystemExit(f"{name} : l'ordre ou la liste des avis differe du premier modele (comparaison impossible)")
        models[name] = emb
    keys, index = canon
    split = np.array([r[2] for r in index])
    rating = np.array([float(r[4]) for r in index])
    product = np.array([r[1] for r in index])
    doc_text = [texts[k][0] for k in keys]
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    if a.max_train and a.max_train < len(train_idx):
        train_idx = np.sort(np.random.default_rng(0).choice(train_idx, a.max_train, replace=False))
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise SystemExit("train et val doivent etre non vides")
    print(f"avis : train {len(train_idx)}, val {len(val_idx)}, modeles : {a.models}")

    vec = CountVectorizer(stop_words=stop, min_df=5, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    X_train = vec.fit_transform([doc_text[i] for i in train_idx])
    vocab = vec.get_feature_names_out()
    B_train = (X_train > 0).astype(np.int8).tocsr()
    B_val = (vec.transform([doc_text[i] for i in val_idx]) > 0).astype(np.int8).tocsr()
    print(f"vocabulaire (mots d'au moins 3 lettres, presents dans 5 avis ou plus) : {len(vocab)} termes")

    flags = np.zeros(len(keys), dtype=bool)
    determinable = np.zeros(len(keys), dtype=bool)
    stopset = set(stop)
    for i, t in enumerate(doc_text):
        n, share = lang.english_stopword_share(t, stopset)
        cls = lang.classify(n, share, a.lang_min_words, a.lang_threshold)
        determinable[i] = cls != "indetermine"
        flags[i] = cls == "non_anglais_probable"

    results = []
    to_dump = []
    for name, emb in models.items():
        E_train, E_val = emb[train_idx], emb[val_idx]
        for k in a.k_grid:
            t0 = time.time()
            fits = []
            for seed in range(a.seeds):
                km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(E_train)
                fits.append((km, km.labels_, km.predict(E_val)))
            ari_train = [adjusted_rand_score(fits[i][1], fits[j][1]) for i, j in itertools.combinations(range(a.seeds), 2)]
            ari_val = [adjusted_rand_score(fits[i][2], fits[j][2]) for i, j in itertools.combinations(range(a.seeds), 2)]
            km, lab_tr, lab_va = fits[0]
            sizes = np.bincount(lab_tr, minlength=k)
            tops = c_tfidf_top_terms(X_train, lab_tr, k, vocab)
            npmi = [npmi_coherence(B_train, t) for t in tops]
            npmi_val = [npmi_coherence(B_val, t) for t in tops]
            npmi_within = None
            if a.also_within_cluster:
                vals = [npmi_coherence(B_train[np.where(lab_tr == c)[0]], tops[c]) for c in range(k) if sizes[c] >= 20]
                npmi_within = round(float(np.mean(vals)), 4) if vals else None
            idx = np.random.default_rng(0).choice(len(E_train), min(a.silhouette_sample, len(E_train)), replace=False)
            sil = float(silhouette_score(E_train[idx], lab_tr[idx])) if len(set(lab_tr[idx])) > 1 else None
            nmi_prod = float(normalized_mutual_info_score(product[train_idx], lab_tr))            
            fl, det = flags[train_idx], determinable[train_idx]
            lang_clusters = []
            for c in range(k):
                m = (lab_tr == c) & det
                if m.sum() >= 20 and fl[m].mean() > 0.5:
                    lang_clusters.append(int(c))
            captured = float(fl[np.isin(lab_tr, lang_clusters)].sum() / max(fl.sum(), 1)) if lang_clusters else 0.0
            rec = {
                "model": name, "k": k, "seeds": a.seeds,
                "stability_ari_train_mean": round(float(np.mean(ari_train)), 4),
                "stability_ari_val_mean": round(float(np.mean(ari_val)), 4),
                "coherence_npmi_mean": round(float(np.mean(npmi)), 4),
                "coherence_npmi_min_cluster": round(float(np.min(npmi)), 4),
                "coherence_npmi_val_mean": round(float(np.mean(npmi_val)), 4),
                "coherence_npmi_within_cluster_mean_diagnostic": npmi_within,
                "largest_cluster_share": round(float(sizes.max() / sizes.sum()), 4),
                "tiny_clusters_under_0.5pct": int((sizes < 0.005 * sizes.sum()).sum()),
                "normalized_entropy": round(normalized_entropy(sizes), 4),
                "silhouette_sample": None if sil is None else round(sil, 4),
                "product_nmi_train": round(nmi_prod, 4),
                "language_dominated_clusters": lang_clusters,
                "share_of_non_english_in_those_clusters": round(captured, 4),
                "rating_variance_explained_val": round(eta_squared(rating[val_idx], lab_va), 4),
                "seconds": round(time.time() - t0, 1),
            }
            results.append(rec)
            print(f"{name:<22} k={k:<3} stabilite ARI {rec['stability_ari_train_mean']:.3f}/{rec['stability_ari_val_mean']:.3f} "
                  f"NPMI train {rec['coherence_npmi_mean']:+.3f} (min {rec['coherence_npmi_min_cluster']:+.3f}) "
                  f"val {rec['coherence_npmi_val_mean']:+.3f} "
                  f"plus grand {rec['largest_cluster_share']:.1%} petits {rec['tiny_clusters_under_0.5pct']} "
                  f"entropie {rec['normalized_entropy']:.2f} silh {rec['silhouette_sample']} "
                  f"NMI-produit {rec['product_nmi_train']:.3f} "
                  f"themes-langue {rec['language_dominated_clusters']} notes(eta2) {rec['rating_variance_explained_val']:.3f} "
                  f"[{rec['seconds']} s]")
            if (name, str(k)) in dump:
                to_dump.append((name, k, km, lab_tr, tops, sizes))

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    os.makedirs(a.exp_dir, exist_ok=True)
    log_path = os.path.join(a.exp_dir, f"{stamp}_themes_grid.json")
    with open(log_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"created_utc": stamp, "texts_file": os.path.basename(a.texts), "train_reviews": int(len(train_idx)),
                   "val_reviews": int(len(val_idx)), "vocabulary_size": int(len(vocab)), "k_grid": a.k_grid,
                   "seeds": a.seeds, "lang_threshold": a.lang_threshold, "results": results}, f, indent=2)
        f.write("\n")
    print("journal :", log_path)

    for name, k, km, lab_tr, tops, sizes in to_dump:
        tag = f"{name}_k{k}"
        d_docs, d_data = os.path.join(a.themes_docs), os.path.join(a.themes_data, tag)
        if os.path.exists(d_data):
            raise SystemExit(f"Dossier deja existant (pas d'ecrasement) : {d_data}")
        os.makedirs(d_docs, exist_ok=True)
        os.makedirs(d_data)
        emb = models[name]
        all_labels = km.predict(emb)  # train (identique a lab_tr), val et test
        with open(os.path.join(d_data, "labels.tsv"), "w", encoding="utf-8", newline="\n") as f:
            for key, sp, lb in zip(keys, split, all_labels):
                f.write(f"{key}\t{sp}\t{int(lb)}\n")
        np.save(os.path.join(d_data, "centroids.npy"), km.cluster_centers_.astype(np.float32))
        with open(os.path.join(d_docs, f"{tag}_terms.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(f"Themes {tag} (KMeans graine 0, ajuste sur train). Termes : c-TF-IDF. Aucun texte d'avis.\n")
            for c in range(k):
                members = all_labels == c
                det = members & determinable
                share = float(flags[det].mean()) if det.sum() else 0.0
                f.write(f"theme {c:>2} | avis {int(members.sum()):>6} | note moyenne {rating[members].mean():.2f} | "
                        f"non anglais probable {share:.0%} | " + ", ".join(vocab[t] for t in tops[c]) + "\n")
        print(f"ecrit : {os.path.join(d_docs, tag + '_terms.txt')} et {d_data}")


if __name__ == "__main__":
    main()
