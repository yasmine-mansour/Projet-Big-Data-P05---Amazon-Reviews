#!/usr/bin/env python3
"""summarize_s5.py - resume des resultats de la semaine 5, pret a copier-coller (LECTURE SEULE).

Rassemble, SANS aucun texte d'avis ni user_id : dernier test de vitesse GPU, derniere estimation de langue,
manifestes d'embeddings (+ resultat de check_embeddings), test de reproductibilite, derniers journaux des modeles
de base, comptes rendus d'orchestration. Aucun fichier existant n'est modifie ; --out ecrit un nouveau fichier.

Usage :
  py scripts\\summarize_s5.py --embeddings dev2_minilm_en dev2_minilm_multi --repro rep_a rep_b ^
      --texts data\\silver\\dev2_r00200\\texts.tsv --out logs\\envoi_s5.txt
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def latest(pattern):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def gpu_section(exp_dir, out):
    p = latest(os.path.join(exp_dir, "*_gpu_benchmark.json"))
    out.append("== 1. TEST DE VITESSE GPU ==")
    if not p:
        out.append("aucun journal *_gpu_benchmark.json dans " + exp_dir)
        return
    d = load(p)
    out.append(f"fichier : {os.path.basename(p)} ; GPU : {d.get('gpu')} ; avis du tirage : {d.get('sample_size')} ; "
               f"versions : {d.get('versions')}")
    out.append(f"etat GPU initial : {d.get('initial_gpu_state')} ; final : {d.get('final_gpu_state')}")
    out.append(f"longueur des avis en tokens : {d.get('token_length_percentiles')}")
    for r in d.get("embedding_benchmark", []):
        after = r.get("gpu_after") or {}
        out.append(f"  {r['model'].split('/')[-1]:<40} {r['dtype']} len={r['max_seq_length']:<4} bs={r['batch_size']:<4} "
                   f"{r.get('status')}: {r.get('reviews_per_second', '-')} avis/s, pic {r.get('peak_gpu_mb', '-')} Mo, "
                   f"{after.get('temp_c', '-')} C, {after.get('power_w', '-')} W, {after.get('sm_clock_mhz', '-')} MHz")
    for r in d.get("training_benchmark", []):
        out.append(f"  ENTRAINEMENT {r['model']:<26} bs={r['batch_size']} len={r['max_length']} {r.get('status')}: "
                   f"{r.get('median_step_ms', '-')} ms/pas, pic {r.get('peak_gpu_mb', '-')} Mo, "
                   f"~{r.get('estimated_minutes_per_epoch', '-')} min/epoque (estimation)")
    if "training_benchmark" not in d:
        out.append("  (pas de mesure d'entrainement dans ce journal)")


def language_section(exp_dir, out):
    p = latest(os.path.join(exp_dir, "*_language_share.json"))
    out.append("\n== 2. PART D'AVIS NON ANGLAIS (heuristique) ==")
    if not p:
        out.append("aucun journal *_language_share.json dans " + exp_dir)
        return
    d = load(p)
    out.append(f"fichier : {os.path.basename(p)} ; seuil {d['threshold']} ; min {d['min_words']} mots")
    out.append(f"avis : {d['reviews']} ; indetermines : {d['undetermined']} ; determinables : {d['determinable']} ; "
               f"non anglais probable : {d['non_english_probable']} ({d['share_non_english']:.2%})")
    out.append(f"par jeu : {d['per_split']}")
    out.append(f"repartition : {d['histogram']}")


def embeddings_section(names, emb_root, texts, out):
    out.append("\n== 3. EMBEDDINGS ==")
    if not names:
        out.append("aucun dossier donne (--embeddings NOM ...)")
    for n in names:
        d = os.path.join(emb_root, n)
        mp = os.path.join(d, "manifest.json")
        if not os.path.isfile(mp):
            out.append(f"{n} : manifest.json introuvable dans {d}")
            continue
        m = load(mp)
        out.append(f"{n} : modele {m['model']} ; {m['n_reviews']} avis x {m['dim']} ; max_seq_length {m['max_seq_length']} ; "
                   f"batch {m['batch_size']} ; fp16 {m['fp16_inference']} ; appareil {m['device']}")
        out.append(f"   debit {m['reviews_per_second']} avis/s ; duree {m['elapsed_seconds']} s ; "
                   f"pic memoire GPU {m['peak_gpu_memory_mb']} Mo ; texts_sha256 {m['texts_sha256'][:16]}... ; "
                   f"versions {m['versions']}")
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "check_embeddings.py"), d]
        if texts:
            cmd += ["--texts", texts]
        r = subprocess.run(cmd, capture_output=True, text=True)
        out.append("   check_embeddings : " + (r.stdout + r.stderr).strip().replace("\n", "\n      "))


def repro_section(pair, emb_root, out):
    out.append("\n== 4. REPRODUCTIBILITE DES EMBEDDINGS ==")
    if not pair:
        out.append("aucune paire donnee (--repro rep_a rep_b)")
        return
    pa, pb = (os.path.join(emb_root, n) for n in pair)
    a = np.load(os.path.join(pa, "embeddings.npy")).astype("float32")
    b = np.load(os.path.join(pb, "embeddings.npy")).astype("float32")
    with open(os.path.join(pa, "index.tsv"), encoding="utf-8") as fa, \
            open(os.path.join(pb, "index.tsv"), encoding="utf-8") as fb:
        same_index = fa.read() == fb.read()
    if a.shape != b.shape:
        out.append(f"formes differentes : {a.shape} et {b.shape}")
        return
    c = (a * b).sum(1)
    out.append(f"{pair[0]} contre {pair[1]} : {a.shape[0]} avis ; meme index : {same_index} ; "
               f"cosinus min {c.min():.6f}, moyen {c.mean():.6f} ; ecart absolu max {np.abs(a - b).max():.6f}")


def baselines_section(exp_dir, out, last=3):
    files = [f for f in sorted(glob.glob(os.path.join(exp_dir, "*base*.json")))
         if "gpu_benchmark" not in f and "language_share" not in f][-last:]
    out.append("\n== 5. MODELES DE BASE (derniers journaux) ==")
    if not files:
        out.append("aucun journal de modele de base dans " + exp_dir)
    for p in files:
        d = load(p)
        res = d.get("results", {})
        lr = res.get("tfidf_logreg", {})
        out.append(f"{os.path.basename(p)} : tailles {d.get('split_sizes')} ; classes {d.get('class_distribution')} ; "
                   f"graine {d.get('seed')} ; test evalue : {d.get('final_test_evaluated')} ; versions {d.get('versions')}")
        out.append(f"   majoritaire macro-F1 val : {res.get('majority', {}).get('val', {}).get('macro_f1')}")
        for g in lr.get("grid", []):
            out.append(f"   LR C={g['C']:<6} class_weight={str(g['class_weight']):<9} macro-F1 val = {g['val_macro_f1']}")
        val = lr.get("val", {})
        out.append(f"   meilleur : {lr.get('best')} ; macro-F1 val {val.get('macro_f1')} ; au bord de la grille : "
                   f"{lr.get('best_c_at_grid_edge', 'non calcule (ancienne version)')}")
        out.append(f"   F1 par classe (val) : { {k: v.get('f1-score') for k, v in val.get('per_class', {}).items()} }")
        out.append(f"   matrice (lignes = vrai, colonnes = predit) : {val.get('confusion_matrix_rows_true_cols_pred')}")
        if "test" in lr:
            out.append(f"   TEST macro-F1 : {lr['test']['macro_f1']}")


def pipeline_section(pipe_dir, out):
    out.append("\n== 6. ORCHESTRATION (comptes rendus) ==")
    files = sorted(glob.glob(os.path.join(pipe_dir, "*.json")))
    if not files:
        out.append("aucun compte rendu dans " + pipe_dir)
    for p in files:
        d = load(p)
        steps = ", ".join(f"{s.get('step')}={s.get('status')} ({s.get('seconds', '-')} s)" for s in d.get("steps", [])
                          if s.get("step") in ("MR1", "MR2", "MR3"))
        out.append(f"{d.get('tag')} ({d.get('mode')}) : {d.get('final_status')} en {d.get('total_seconds')} s ; {steps}")
        if "observed_concurrency" in d:
            out.append(f"   concurrence observee : {d['observed_concurrency']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", nargs="*", default=[])
    ap.add_argument("--repro", nargs=2)
    ap.add_argument("--texts", help="texts.tsv du silver, pour check_embeddings")
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "docs", "experiments"))
    ap.add_argument("--pipeline-dir", default=os.path.join(ROOT, "docs", "pipeline_runs"))
    ap.add_argument("--emb-root", default=os.path.join(ROOT, "data", "embeddings"))
    ap.add_argument("--out")
    a = ap.parse_args()
    out = ["RESUME SEMAINE 5 (aucun texte d'avis, aucun user_id)"]
    gpu_section(a.exp_dir, out)
    language_section(a.exp_dir, out)
    embeddings_section(a.embeddings, a.emb_root, a.texts, out)
    repro_section(a.repro, a.emb_root, out)
    baselines_section(a.exp_dir, out)
    pipeline_section(a.pipeline_dir, out)
    text = "\n".join(out) + "\n"
    print(text)
    if a.out:
        if os.path.exists(a.out):
            raise SystemExit(f"Fichier deja existant (pas d'ecrasement) : {a.out}")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("ecrit :", a.out)


if __name__ == "__main__":
    main()
