#!/usr/bin/env python3
"""Test de vitesse du GPU (S5) : debit d'embeddings et, en option, vitesse d'un pas d'entrainement.

Mesure sur un TIRAGE ALEATOIRE d'avis d'entrainement (pas les premieres lignes), pour chaque modele
d'embeddings, en fp32 et fp16, avec plusieurs longueurs maximales et tailles de lot :
debit (avis/s), pic de memoire GPU, temperature et puissance avant/apres. Un depassement de memoire (OOM)
est note, pas fatal. Affiche aussi les percentiles de longueur des avis en tokens (pour choisir max_seq_length).
Option --train-bench : temps d'un pas d'entrainement (avant + arriere + optimiseur, fp16 automatique) de
modeles de classification, sur etiquettes FACTICES (on mesure la vitesse, pas la qualite), avec une
ESTIMATION du temps par epoque. Ce sont des mesures d'un seul passage sur cette machine, sans promesse.

Branche ton PC sur secteur, mode Performances, et ferme les gros programmes avant de lancer.

Usage : py scripts\\gpu_benchmark.py --texts data\\silver\\dev2_r00200\\texts.tsv
        py scripts\\gpu_benchmark.py --texts data\\silver\\dev2_r00200\\texts.tsv --train-bench
"""
import argparse
import csv
import datetime
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EMBED_MODELS = ["sentence-transformers/all-MiniLM-L6-v2",
                        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]
DEFAULT_TRAIN_MODELS = ["distilbert-base-uncased", "roberta-base"]


def read_train_texts(path, n, seed):
    """Tirage aleatoire reproductible d'avis du jeu train (titre + texte)."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) == 8 and row[2] == "train":
                rows.append((row[6] + ". " + row[7]).strip())
    random.Random(seed).shuffle(rows)
    return rows[:n], len(rows)


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


def gpu_state():
    """Temperature (C), puissance (W) et frequence (MHz) via nvidia-smi ; None si indisponible."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        t, p, c = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"temp_c": _num(t), "power_w": _num(p), "sm_clock_mhz": _num(c)}
    except Exception:
        return None


def percentiles(values, points=(50, 90, 95, 99)):
    s = sorted(values)
    return {f"p{p}": s[min(len(s) - 1, int(len(s) * p / 100))] for p in points}


def bench_embeddings(models, texts, batch_sizes, max_lens):
    import torch
    from sentence_transformers import SentenceTransformer
    results = []
    for name in models:
        for dtype in ("fp32", "fp16"):
            model = SentenceTransformer(name, device="cuda")
            if dtype == "fp16":
                model.half()
            for max_len in max_lens:
                model.max_seq_length = max_len
                for bs in batch_sizes:
                    rec = {"model": name, "dtype": dtype, "max_seq_length": max_len, "batch_size": bs}
                    try:
                        model.encode(texts[:128], batch_size=bs, show_progress_bar=False)  # echauffement
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        rec["gpu_before"] = gpu_state()
                        t0 = time.perf_counter()
                        model.encode(texts, batch_size=bs, show_progress_bar=False, convert_to_numpy=True)
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        rec.update({"status": "ok", "seconds": round(dt, 2),
                                    "reviews_per_second": round(len(texts) / dt, 1),
                                    "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1),
                                    "gpu_after": gpu_state()})
                    except torch.cuda.OutOfMemoryError:
                        rec["status"] = "OOM"
                        torch.cuda.empty_cache()
                    results.append(rec)
                    print(f"{name.split('/')[-1]:<38} {dtype} len={max_len:<4} bs={bs:<4} -> "
                          f"{rec.get('reviews_per_second', rec['status'])} avis/s, pic {rec.get('peak_gpu_mb', '-')} Mo, "
                          f"{(rec.get('gpu_after') or {}).get('temp_c', '-')} C")
            del model
            torch.cuda.empty_cache()
    return results


def bench_training(models, texts, batch_size, max_len, steps, warmup, n_train):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    results = []
    for name in models:
        rec = {"model": name, "batch_size": batch_size, "max_length": max_len, "precision": "fp16 (autocast)"}
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3).to("cuda")
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
            scaler = torch.amp.GradScaler("cuda")
            model.train()
            labels = torch.zeros(batch_size, dtype=torch.long, device="cuda")  # etiquettes factices
            torch.cuda.reset_peak_memory_stats()
            times = []
            for step in range(steps):
                start = (step * batch_size) % max(len(texts) - batch_size, 1)
                enc = tok(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt").to("cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(**enc, labels=labels)
                scaler.scale(out.loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            med = statistics.median(times[warmup:])
            rec.update({"status": "ok", "median_step_ms": round(med * 1000, 1),
                        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1),
                        "estimated_minutes_per_epoch": round(n_train / batch_size * med / 60, 1),
                        "gpu_after": gpu_state()})
        except torch.cuda.OutOfMemoryError:
            rec["status"] = "OOM"
        except Exception as e:  # modele introuvable, reseau, etc.
            rec["status"] = f"erreur : {type(e).__name__}: {e}"
        results.append(rec)
        print(f"ENTRAINEMENT {name:<28} bs={batch_size} len={max_len} -> "
              f"{rec.get('median_step_ms', rec['status'])} ms/pas, pic {rec.get('peak_gpu_mb', '-')} Mo, "
              f"~{rec.get('estimated_minutes_per_epoch', '-')} min/epoque (estimation)")
        try:
            del model, opt
        except NameError:
            pass
        torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--n", type=int, default=2000, help="nombre d'avis du tirage")
    ap.add_argument("--models", nargs="+", default=DEFAULT_EMBED_MODELS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--max-lens", nargs="+", type=int, default=[128, 256])
    ap.add_argument("--train-bench", action="store_true")
    ap.add_argument("--train-models", nargs="+", default=DEFAULT_TRAIN_MODELS)
    ap.add_argument("--train-batch", type=int, default=16)
    ap.add_argument("--train-max-len", type=int, default=128)
    ap.add_argument("--train-steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "experiments"))
    a = ap.parse_args()
    if not os.path.isfile(a.texts):
        ap.error(f"Fichier introuvable : {a.texts}")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponible : active l'environnement .venv-dl et verifie le test PyTorch.")
    texts, n_train = read_train_texts(a.texts, a.n, a.seed)
    print(f"GPU : {torch.cuda.get_device_name(0)} ; tirage de {len(texts)} avis sur {n_train} avis train")
    print("etat initial :", gpu_state())

    log = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "gpu": torch.cuda.get_device_name(0), "texts_file": os.path.basename(a.texts), "sample_size": len(texts),
           "seed": a.seed, "initial_gpu_state": gpu_state(),
           "versions": {"python": platform.python_version(), "torch": torch.__version__}}

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        lengths = [len(tok(t, truncation=False)["input_ids"]) for t in texts]
        log["token_length_percentiles"] = percentiles(lengths)
        print("longueur des avis en tokens :", log["token_length_percentiles"],
              "; part > 128 :", f"{sum(1 for x in lengths if x > 128) / len(lengths):.1%}",
              "; part > 256 :", f"{sum(1 for x in lengths if x > 256) / len(lengths):.1%}")
    except Exception as e:
        log["token_length_percentiles"] = f"erreur : {type(e).__name__}: {e}"

    log["embedding_benchmark"] = bench_embeddings(a.models, texts, a.batch_sizes, a.max_lens)
    if a.train_bench:
        log["training_benchmark"] = bench_training(a.train_models, texts, a.train_batch, a.train_max_len,
                                                   a.train_steps, 5, n_train)
    log["final_gpu_state"] = gpu_state()

    os.makedirs(a.out, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(a.out, f"{stamp}_gpu_benchmark.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("journal :", path)


if __name__ == "__main__":
    main()
