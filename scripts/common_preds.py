"""Format commun des predictions de validation (S6) : lecture de texts.tsv et ecriture de val_predictions.tsv."""
import csv
import os

CLASSES = ["low", "neutral", "high"]
HEADER = ["review_key", "product", "y_true", "y_pred", "p_low", "p_neutral", "p_high"]


def read_texts(path):
    """Lignes de texts.tsv : cle, produit, jeu, mois, note, classe, titre, texte."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) != 8:
                raise SystemExit(f"Ligne mal formee dans {path} : {len(r)} colonnes")
            if r[5] not in CLASSES:
                raise SystemExit(f"Classe inconnue : {r[5]}")
            rows.append(r)
    return rows


def write_predictions(path, keys, products, y_true, y_pred, proba):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(HEADER) + "\n")
        for k, p, t, y, pr in zip(keys, products, y_true, y_pred, proba):
            f.write("\t".join([k, p, CLASSES[t], CLASSES[y]] + [f"{x:.6f}" for x in pr]) + "\n")


def read_predictions(path):
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(rd) != HEADER:
            raise SystemExit(f"En-tete inattendu dans {path}")
        return [r for r in rd]
