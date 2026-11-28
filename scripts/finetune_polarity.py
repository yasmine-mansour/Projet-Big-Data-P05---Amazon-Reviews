#!/usr/bin/env python3
"""Fine-tuning d'un Transformer compact pour la polarite (low / neutral / high) (S6.3).

Entree : texts.tsv (textes MASQUES). Entraine sur train, evalue sur val a chaque epoque, garde l'epoque au meilleur
macro-F1 de validation et ecrit ses predictions (meme format que les modeles de base). Le test n'est jamais lu.
--model : nom Hugging Face (distilbert-base-uncased, roberta-base) ou dossier local.
La perte est ponderee par l'inverse de la frequence des classes (equivalent de class_weight=balanced des modeles de base).
Usage : py scripts\\finetune_polarity.py --texts data\\derived\\mid_masked\\texts.tsv --model distilbert-base-uncased --name ft_distilbert
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_preds import CLASSES, read_texts, write_predictions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def encode(tok, rows, max_len):
    return tok([(r[6] + ". " + r[7]).strip() for r in rows], truncation=True, max_length=max_len)["input_ids"]


def batches(ids, labels, order, bs, pad_id):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        L = max(len(ids[j]) for j in idx)
        x = torch.full((len(idx), L), pad_id, dtype=torch.long)
        for k, j in enumerate(idx):
            x[k, :len(ids[j])] = torch.tensor(ids[j])
        yield idx, x, (x != pad_id).long(), torch.tensor([labels[j] for j in idx])


def predict(model, ids, labels, bs, pad_id, device):
    model.eval()
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))      # tri par longueur : evaluation plus rapide
    proba = np.zeros((len(ids), 3), dtype=np.float64)
    with torch.no_grad():
        for idx, x, m, _ in batches(ids, labels, order, bs, pad_id):
            logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits.float()
            proba[idx] = torch.softmax(logits, -1).cpu().numpy()
    return proba


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=0, help="sous-echantillon d'entrainement (0 = tout)")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "predictions"))
    a = ap.parse_args()
    out = os.path.join(a.out_root, a.name)
    if os.path.exists(out):
        ap.error(f"Le dossier existe deja : {out}")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    rows = read_texts(a.texts)
    tr = [r for r in rows if r[2] == "train"]
    va = [r for r in rows if r[2] == "val"]
    if a.max_train and a.max_train < len(tr):
        tr = random.Random(a.seed).sample(tr, a.max_train)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3).to(device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    xtr, xva = encode(tok, tr, a.max_len), encode(tok, va, a.max_len)
    ytr = [CLASSES.index(r[5]) for r in tr]
    yva = [CLASSES.index(r[5]) for r in va]
    freq = np.bincount(ytr, minlength=3)
    w = torch.tensor(len(ytr) / (3 * np.maximum(freq, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(xtr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, int(0.06 * steps)),
                                                                 max(0.0, (steps - s) / max(1, steps - int(0.06 * steps)))))
    scaler = torch.amp.GradScaler(enabled=amp)
    best, log, t0 = None, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        order = list(range(len(xtr)))
        random.Random(a.seed + ep).shuffle(order)
        run, nb = 0.0, 0
        for _, x, m, y in batches(xtr, ytr, order, a.batch, pad):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits
            loss = loss_fn(logits.float(), y.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); nb += 1
            if nb % 200 == 0:
                print(f"  epoque {ep} lot {nb} perte {run / nb:.4f} ({time.time() - t0:.0f} s)", flush=True)
        proba = predict(model, xva, yva, 128, pad, device)
        f1 = f1_score(yva, proba.argmax(1), average="macro")
        per = f1_score(yva, proba.argmax(1), average=None)
        log.append({"epoch": ep, "train_loss": round(run / max(nb, 1), 4), "macro_f1_val": round(float(f1), 4),
                    "f1_per_class": dict(zip(CLASSES, [round(float(x), 4) for x in per])), "seconds": round(time.time() - t0)})
        print(f"epoque {ep} : perte {run / max(nb, 1):.4f} ; macro-F1 val {f1:.4f} ; " +
              ", ".join(f"{k} {v:.4f}" for k, v in zip(CLASSES, per)), flush=True)
        if best is None or f1 > best[0]:
            best = (f1, ep, proba)
    f1, ep, proba = best
    write_predictions(os.path.join(out, "val_predictions.tsv"), [r[0] for r in va], [r[1] for r in va],
                      yva, proba.argmax(1), proba)
    with open(os.path.join(out, "log.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"model": a.model, "device": device, "texts": a.texts, "seed": a.seed, "lr": a.lr, "batch": a.batch,
                   "max_len": a.max_len, "train": len(tr), "val": len(va), "best_epoch": ep,
                   "macro_f1_val": round(float(f1), 4), "epochs": log, "torch": torch.__version__}, f, indent=2)
        f.write("\n")
    print(f"meilleure epoque : {ep} ; macro-F1 val = {f1:.4f}\nsortie : {out}")


if __name__ == "__main__":
    main()
