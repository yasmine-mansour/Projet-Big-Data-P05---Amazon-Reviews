#!/usr/bin/env python3
"""exclusive_io.py - ecriture en CREATION EXCLUSIVE : aucun fichier existant n'est jamais remplace.

Garanties :
  - un fichier existant n'est jamais remplace, tronque, renomme ni modifie : la creation utilise O_CREAT | O_EXCL, qui est
    atomique (deux executions simultanees ne peuvent pas toutes les deux reussir) ;
  - aucune publication par "fichier temporaire puis renommage" : un renommage peut remplacer une cible existante ;
  - un dossier est cree par os.mkdir (echoue s'il existe) ; les dossiers parents ne sont jamais crees implicitement ;
  - un fichier cree mais incomplet (coupure, disque plein) est CONSERVE, signale par IncompleteWriteError, jamais supprime ;
  - les erreurs autres qu'une collision de nom (parent absent, droits, disque plein) ne sont jamais prises pour une collision.
Limite : une coupure en pleine ecriture peut laisser un fichier incomplet ; il est detecte (relecture, marqueur "complete" ecrit
en dernier) mais pas empeche.
find_forbidden_calls() sert aux tests d'analyse statique de nos scripts : aucun appel de suppression, de renommage ou
d'ecriture non exclusive.
"""
import ast
import errno
import hashlib
import json
import os

ALWAYS_FORBIDDEN_ATTRS = frozenset({
    "rename", "renames", "unlink", "rmdir", "removedirs", "rmtree", "write_text", "write_bytes",
    "truncate", "symlink", "copyfile", "copyfileobj", "copytree", "copy2",
})
MODULE_FORBIDDEN_ATTRS = {
    "os": frozenset({"replace", "remove", "rename", "unlink", "rmdir", "truncate", "symlink", "link", "removedirs"}),
    "shutil": frozenset({"move", "copy", "copy2", "copyfile", "copyfileobj", "copytree", "rmtree"}),
}
FORBIDDEN_NAME_CALLS = frozenset({"replace", "rename", "remove", "unlink", "rmtree", "move", "copyfile"})


class ExclusiveIOError(Exception):
    """Erreur du module (nombre d'essais epuise, contenu invalide...)."""


class IncompleteWriteError(ExclusiveIOError):
    """Le fichier a ete cree mais son contenu est incomplet : il est CONSERVE (jamais supprime) et NE DOIT PAS etre utilise."""

    def __init__(self, path, detail):
        super().__init__(f"INCOMPLET, ne pas utiliser : {path} ({detail})")
        self.path = path


def _open_exclusive_fd(path):
    """Descripteur d'un fichier cree en exclusivite. FileExistsError si le chemin existe (fichier, dossier ou lien)."""
    try:
        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    except PermissionError as exc:
        if os.path.lexists(path):          # sous Windows, un dossier existant peut remonter comme un refus de droits
            raise FileExistsError(errno.EEXIST, "le chemin existe deja", path) from exc
        raise


def _read_back(path):
    with open(path, "rb") as f:
        return f.read()


def write_exclusive(path, data):
    """Cree `path` en exclusivite, ecrit `data` (bytes), force l'ecriture sur disque, relit et compare."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data doit etre de type bytes")
    fd = _open_exclusive_fd(path)
    try:
        f = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except Exception as exc:
        raise IncompleteWriteError(path, f"ecriture interrompue : {exc!r}") from exc
    if _read_back(path) != bytes(data):
        raise IncompleteWriteError(path, "le contenu relu differe du contenu prevu")


class _ExclusiveStream:
    def __init__(self, path):
        self.path = path
        fd = _open_exclusive_fd(path)
        try:
            self._f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise

    def write(self, data):
        return self._f.write(data)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self._f.flush()
                os.fsync(self._f.fileno())
        finally:
            self._f.close()
        return False


def open_exclusive(path):
    """Ecriture en flux (gros fichiers) dans un fichier cree en exclusivite : `with open_exclusive(p) as f: f.write(b"...")`.
    En cas d'exception dans le bloc, le fichier partiel est CONSERVE et ne doit pas etre utilise."""
    return _ExclusiveStream(path)


def mkdir_exclusive(path):
    """Cree un dossier ; FileExistsError s'il existe deja (atomique). Les parents ne sont jamais crees."""
    os.mkdir(path)


def _candidate(base_path, i):
    if i == 1:
        return base_path
    root, ext = os.path.splitext(base_path)
    return f"{root}_{i}{ext}"


def write_exclusive_with_suffix(base_path, data, max_tries=50):
    """Tente base, base_2, base_3... en creation exclusive ; renvoie le chemin utilise. Seule une collision de nom fait
    passer au suivant ; toute autre erreur est propagee."""
    for i in range(1, max_tries + 1):
        candidate = _candidate(base_path, i)
        try:
            write_exclusive(candidate, data)
        except FileExistsError:
            continue
        return candidate
    raise ExclusiveIOError(f"aucun nom libre apres {max_tries} essais pour {base_path}")


def _json_bytes(obj):
    if not isinstance(obj, dict):
        raise TypeError("obj doit etre un dictionnaire")
    if "complete" in obj:
        raise ValueError("la cle 'complete' est reservee")
    payload = dict(obj)
    payload["complete"] = True            # toujours en DERNIER
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def read_complete_json(path):
    """Lit un JSON ; ValueError s'il est invalide, n'est pas un dictionnaire ou si "complete": true n'est pas la derniere cle."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} : le JSON n'est pas un dictionnaire")
    keys = list(data)
    if not keys or keys[-1] != "complete" or data["complete"] is not True:
        raise ValueError(f"{path} : marqueur 'complete: true' absent ou pas en derniere position")
    return data


def publish_json(path, obj):
    """Publie un JSON en creation exclusive, avec le marqueur "complete" en dernier ; releve et verifie."""
    write_exclusive(path, _json_bytes(obj))
    try:
        read_complete_json(path)
    except ValueError as exc:
        raise IncompleteWriteError(path, str(exc)) from exc
    return path


def publish_json_with_suffix(base_path, obj, max_tries=50):
    """Comme publish_json, avec suffixes _2, _3... en cas de collision de nom ; renvoie le chemin utilise."""
    used = write_exclusive_with_suffix(base_path, _json_bytes(obj), max_tries)
    try:
        read_complete_json(used)
    except ValueError as exc:
        raise IncompleteWriteError(used, str(exc)) from exc
    return used


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_forbidden_calls(source):
    """Liste des appels interdits dans un code source Python (liste vide = aucun)."""
    problems = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        line = getattr(node, "lineno", 0)
        func = node.func
        if isinstance(func, ast.Attribute):
            base = func.value.id if isinstance(func.value, ast.Name) else None
            if func.attr in ALWAYS_FORBIDDEN_ATTRS:
                problems.append(f"ligne {line} : appel interdit .{func.attr}()")
            elif base in MODULE_FORBIDDEN_ATTRS and func.attr in MODULE_FORBIDDEN_ATTRS[base]:
                problems.append(f"ligne {line} : appel interdit {base}.{func.attr}()")
            elif func.attr == "replace" and len(node.args) == 1:
                problems.append(f"ligne {line} : .replace() a un argument (pathlib) interdit")
            elif func.attr == "open":
                if base == "os":
                    if "O_EXCL" not in ast.unparse(node):
                        problems.append(f"ligne {line} : os.open sans O_EXCL")
                else:
                    problems.append(f"ligne {line} : .open() d'un objet non analysable")
        elif isinstance(func, ast.Name):
            if func.id in FORBIDDEN_NAME_CALLS:
                problems.append(f"ligne {line} : appel interdit {func.id}()")
            elif func.id == "open":
                mode = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode = kw.value
                if mode is None:
                    continue                      # mode par defaut : lecture
                if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
                    if any(c in mode.value for c in "wax+"):
                        problems.append(f"ligne {line} : open() en ecriture ({mode.value!r}) interdit")
                else:
                    problems.append(f"ligne {line} : open() avec un mode non constant")
    return problems
