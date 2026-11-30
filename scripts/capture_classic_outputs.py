#!/usr/bin/env python3
"""capture_classic_outputs.py - capture en LECTURE SEULE des cinq sorties classiques (etape C0 de 7C).

Pour chacun des cinq fichiers HDFS de reference (ratings et tokens du silver mid, sorties MR1, MR2 et MR3 de run_mid_001),
relit le contenu et en deduit : taille en octets, nombre de lignes (nombre de sauts de ligne, comme wc -l), SHA256 calcule
sur les octets reellement lus (jamais recopie) et indicateur de saut de ligne final. Compare les lignes aux valeurs de reference.

Modes :
  --label C0_avant|apres_toy|apres_dev2   capture et publie logs/classic_outputs_<etiquette>_<horodatage>.json
  --compare CAPTURE_A CAPTURE_B           compare deux captures (n'ecrit rien) : "identiques" ou "DIFFERENTES"

Garanties :
  - la seule commande HDFS emise est la lecture d'un fichier (cat), par une liste d'arguments, sans passer par un interpreteur
    de commandes ; aucune ecriture dans HDFS ;
  - la capture est publiee en creation exclusive (module exclusive_io) : un fichier existant n'est jamais remplace ;
    en cas de collision de nom, un suffixe _2, _3... est ajoute ;
  - aucune panne n'est interpretee comme un fichier vide ou absent : echec de lecture ou sortie vide = arret (code 2), AUCUN
    fichier cree ;
  - --compare refuse toute capture incomplete et toute empreinte qui n'a pas exactement 64 caracteres hexadecimaux.
Codes de sortie : 0 succes (ou captures identiques) ; 1 ecart (lignes differentes des valeurs de reference, ou captures
differentes) ; 2 erreur (rien n'a ete ecrit).

Usage (depuis la racine du projet) :
  py scripts\\capture_classic_outputs.py --label C0_avant
  py scripts\\capture_classic_outputs.py --compare logs\\classic_outputs_C0_avant_<h1>.json logs\\classic_outputs_apres_toy_<h2>.json
"""
import argparse
import datetime
import hashlib
import os
import re
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exclusive_io as xio  # noqa: E402

SCRIPT_VERSION = "1.0"
LABELS = ("C0_avant", "apres_toy", "apres_dev2")
EXIT_OK, EXIT_MISMATCH, EXIT_ERROR = 0, 1, 2
CHUNK_SIZE = 1 << 20
STDERR_KEEP = 65536
HDFS_READ_ONLY_COMMAND = "-cat"
SHA256_RE = re.compile(r"[0-9a-f]{64}")

REFERENCE_FILES = (
    {"path": "/p05/silver/mid_r01000/ratings/ratings.tsv", "what": "un avis par ligne", "expected_lines": 215877},
    {"path": "/p05/silver/mid_r01000/tokens/tokens.tsv", "what": "un avis par ligne", "expected_lines": 215877},
    {"path": "/p05/gold/mr1_product_tf/run_mid_001/part-r-00000", "what": "un couple (produit, terme)", "expected_lines": 1258958},
    {"path": "/p05/gold/mr2_product_tfidf/run_mid_001/part-r-00000", "what": "un couple (produit, terme)", "expected_lines": 1258958},
    {"path": "/p05/gold/mr3_product_month/run_mid_001/part-r-00000", "what": "un couple (produit, mois)", "expected_lines": 72950},
)


class HdfsReadError(Exception):
    def __init__(self, path, returncode, stderr):
        self.path, self.returncode, self.stderr = path, returncode, stderr
        super().__init__(f"lecture de {path} en echec (code {returncode}) : {stderr or 'aucun message'}")


class EmptyOutputError(Exception):
    """Un fichier de reference ne peut pas etre vide : une sortie vide est un echec, jamais un fichier de 0 ligne."""


class CaptureFormatError(Exception):
    """Capture incomplete, illisible ou invalide (mode --compare)."""


def build_command(hdfs_path):
    """Commande de lecture seule d'un fichier HDFS, sous forme de liste d'arguments."""
    if not isinstance(hdfs_path, str) or not hdfs_path.startswith("/") or any(c.isspace() for c in hdfs_path):
        raise ValueError(f"chemin HDFS invalide : {hdfs_path!r}")
    return ["docker", "compose", "exec", "-T", "namenode", "hdfs", "dfs", HDFS_READ_ONLY_COMMAND, hdfs_path]


class DockerHdfsReader:
    """Lit un fichier HDFS par `docker compose exec -T namenode hdfs dfs -cat <chemin>` (liste d'arguments, sans interpreteur)."""

    def __init__(self, cwd=ROOT, popen=subprocess.Popen):
        self.cwd = cwd
        self.popen = popen

    def cat(self, hdfs_path):
        command = build_command(hdfs_path)
        proc = self.popen(command, cwd=self.cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        kept = []

        def drain_stderr():
            size = 0
            while True:
                block = proc.stderr.read(8192)
                if not block:
                    break
                if size < STDERR_KEEP:
                    part = block[:STDERR_KEEP - size]
                    kept.append(part)
                    size += len(part)

        reader_thread = threading.Thread(target=drain_stderr, daemon=True)
        reader_thread.start()
        finished = False
        try:
            while True:
                block = proc.stdout.read(CHUNK_SIZE)
                if not block:
                    break
                yield block
            finished = True
        finally:
            if not finished:
                proc.kill()
        code = proc.wait()
        reader_thread.join(timeout=10)
        if code != 0:
            message = b"".join(kept).decode("utf-8", errors="replace").strip()
            raise HdfsReadError(hdfs_path, code, message)


def digest_stream(chunks):
    """Octets, lignes (nombre de sauts de ligne), SHA256 et saut de ligne final d'un flux de blocs d'octets."""
    digest = hashlib.sha256()
    n_bytes = n_lines = 0
    last = b""
    for block in chunks:
        if not block:
            continue
        digest.update(block)
        n_bytes += len(block)
        n_lines += block.count(b"\n")
        last = block[-1:]
    return {"bytes": n_bytes, "lines": n_lines, "sha256": digest.hexdigest(), "ends_with_newline": last == b"\n"}


def is_valid_sha256(value):
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def measure_file(reader, hdfs_path):
    info = digest_stream(reader.cat(hdfs_path))
    if info["bytes"] == 0:
        raise EmptyOutputError(f"{hdfs_path} : sortie vide (un fichier de reference ne peut pas etre vide)")
    if not is_valid_sha256(info["sha256"]):
        raise ValueError(f"{hdfs_path} : empreinte invalide calculee")
    return info


def capture(label, logs_dir, reader, now, reference):
    if not os.path.isdir(logs_dir):
        print(f"ECHEC : le dossier des journaux n'existe pas : {logs_dir} (rien n'a ete ecrit)", file=sys.stderr)
        return EXIT_ERROR
    measured = []
    for spec in reference:
        try:
            info = measure_file(reader, spec["path"])
        except (HdfsReadError, EmptyOutputError, OSError, ValueError) as exc:
            print(f"ECHEC : {exc} (rien n'a ete ecrit)", file=sys.stderr)
            return EXIT_ERROR
        measured.append({
            "path": spec["path"], "what": spec["what"], "bytes": info["bytes"], "lines": info["lines"],
            "ends_with_newline": info["ends_with_newline"], "sha256": info["sha256"],
            "expected_lines": spec["expected_lines"], "lines_match_expected": info["lines"] == spec["expected_lines"],
        })
    captured = now()
    payload = {
        "kind": "classic_outputs_capture", "script_version": SCRIPT_VERSION,
        "script_sha256": xio.sha256_file(os.path.abspath(__file__)), "label": label,
        "captured_utc": captured.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reader": "docker compose exec namenode hdfs dfs -cat",
        "files": measured, "all_lines_match_expected": all(m["lines_match_expected"] for m in measured),
    }
    base = os.path.join(logs_dir, f"classic_outputs_{label}_{captured.strftime('%Y%m%dT%H%M%SZ')}.json")
    try:
        used = xio.publish_json_with_suffix(base, payload)
    except xio.IncompleteWriteError as exc:
        print(f"ECHEC : {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, xio.ExclusiveIOError) as exc:
        print(f"ECHEC : publication impossible : {exc} (aucun fichier existant n'a ete modifie)", file=sys.stderr)
        return EXIT_ERROR
    print(f"capture {label} ecrite : {used}")
    for m in measured:
        flag = "OK" if m["lines_match_expected"] else "ECART"
        print(f"  {flag:<5} lignes={m['lines']:>8} (reference {m['expected_lines']:>8})  octets={m['bytes']:>11}  "
              f"sha256={m['sha256'][:16]}...  {m['path']}")
    if not payload["all_lines_match_expected"]:
        print("ECART : au moins un nombre de lignes differe de la reference (la capture est quand meme enregistree).",
              file=sys.stderr)
        return EXIT_MISMATCH
    return EXIT_OK


def load_capture(path):
    if not os.path.isfile(path):
        raise CaptureFormatError(f"fichier introuvable : {path}")
    try:
        data = xio.read_complete_json(path)
    except (OSError, ValueError) as exc:
        raise CaptureFormatError(f"{path} : capture incomplete ou illisible ({exc})") from exc
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise CaptureFormatError(f"{path} : liste 'files' absente ou vide")
    by_path = {}
    for entry in files:
        if not isinstance(entry, dict):
            raise CaptureFormatError(f"{path} : entree de fichier invalide")
        for key in ("path", "bytes", "lines", "sha256"):
            if key not in entry:
                raise CaptureFormatError(f"{path} : champ '{key}' absent")
        if not is_valid_sha256(entry["sha256"]):
            size = len(entry["sha256"]) if isinstance(entry["sha256"], str) else "?"
            raise CaptureFormatError(f"{path} : empreinte invalide pour {entry['path']} ({size} caracteres ; "
                                     f"64 caracteres hexadecimaux minuscules attendus)")
        for key in ("bytes", "lines"):
            value = entry[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CaptureFormatError(f"{path} : champ '{key}' invalide pour {entry['path']}")
        if entry["path"] in by_path:
            raise CaptureFormatError(f"{path} : fichier en double : {entry['path']}")
        by_path[entry["path"]] = entry
    return data, by_path


def compare_captures(path_a, path_b):
    try:
        _, a = load_capture(path_a)
        _, b = load_capture(path_b)
    except CaptureFormatError as exc:
        print(f"ECHEC : {exc}", file=sys.stderr)
        return EXIT_ERROR
    if set(a) != set(b):
        print("ECHEC : les deux captures ne portent pas sur les memes fichiers "
              f"(seulement dans A : {sorted(set(a) - set(b))} ; seulement dans B : {sorted(set(b) - set(a))})", file=sys.stderr)
        return EXIT_ERROR
    differences = []
    for path in sorted(a):
        for key in ("lines", "bytes", "sha256"):
            if a[path][key] != b[path][key]:
                differences.append((path, key, a[path][key], b[path][key]))
    if not differences:
        print(f"identiques : {len(a)} fichiers, lignes, octets et SHA256 egaux")
        return EXIT_OK
    differing = sorted({d[0] for d in differences})
    print(f"DIFFERENTES : {len(differing)} fichier(s) en ecart sur {len(a)}")
    for path, key, va, vb in differences:
        print(f"  {path} : {key} : {va} -> {vb}")
    return EXIT_MISMATCH


def main(argv=None, reader=None, now=None, reference=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", choices=LABELS, help="etiquette de la capture")
    parser.add_argument("--logs-dir", default=os.path.join(ROOT, "logs"))
    parser.add_argument("--compare", nargs=2, metavar=("CAPTURE_A", "CAPTURE_B"))
    args = parser.parse_args(argv)
    if args.compare and args.label:
        parser.error("--compare et --label sont exclusifs")
    if args.compare:
        return compare_captures(args.compare[0], args.compare[1])
    if not args.label:
        parser.error("donne --label (capture) ou --compare (comparaison)")
    return capture(args.label, args.logs_dir, reader or DockerHdfsReader(),
                   now or (lambda: datetime.datetime.now(datetime.timezone.utc)),
                   REFERENCE_FILES if reference is None else reference)


if __name__ == "__main__":
    sys.exit(main())
