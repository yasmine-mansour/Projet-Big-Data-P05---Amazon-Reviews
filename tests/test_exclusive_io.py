"""Tests du module d'ecriture exclusive : aucune ecriture ne remplace jamais un fichier existant.
A executer SOUS WINDOWS : la semantique de O_EXCL (dossier existant, courses) y est verifiee pour de bon."""
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "exclusive_io.py")


def load_module():
    spec = importlib.util.spec_from_file_location("exclusive_io", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


xio = load_module()


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def write_fixture(path, content):
    with open(path, "wb") as f:
        f.write(content)


class WriteExclusiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())

    def p(self, name):
        return os.path.join(self.tmp, name)

    def test_creates_file_with_exact_content(self):
        xio.write_exclusive(self.p("a.bin"), b"abc\n\xc3\xa9")
        self.assertEqual(read_bytes(self.p("a.bin")), b"abc\n\xc3\xa9")

    def test_existing_file_is_left_untouched(self):
        path = self.p("a.bin")
        write_fixture(path, b"ORIGINAL")
        os.utime(path, ns=(10 ** 18, 10 ** 18))
        before = os.stat(path).st_mtime_ns
        with self.assertRaises(FileExistsError):
            xio.write_exclusive(path, b"REMPLACEMENT")
        self.assertEqual(read_bytes(path), b"ORIGINAL")
        self.assertEqual(os.stat(path).st_mtime_ns, before)

    def test_existing_directory_is_refused(self):
        d = self.p("d")
        os.mkdir(d)
        with self.assertRaises(FileExistsError):
            xio.write_exclusive(d, b"x")
        self.assertTrue(os.path.isdir(d))

    def test_non_bytes_rejected_without_creating_file(self):
        with self.assertRaises(TypeError):
            xio.write_exclusive(self.p("a.bin"), "texte")
        self.assertFalse(os.path.exists(self.p("a.bin")))

    def test_missing_parent_is_not_treated_as_collision(self):
        target = os.path.join(self.tmp, "absent", "a.bin")
        with self.assertRaises(FileNotFoundError):
            xio.write_exclusive(target, b"x")
        with self.assertRaises(FileNotFoundError):
            xio.write_exclusive_with_suffix(target, b"x")

    def test_truncated_readback_is_reported_and_file_is_kept(self):
        path = self.p("a.bin")
        with mock.patch.object(xio, "_read_back", return_value=b"tronque"):
            with self.assertRaises(xio.IncompleteWriteError) as cm:
                xio.write_exclusive(path, b"contenu complet")
        self.assertIn("INCOMPLET", str(cm.exception))
        self.assertTrue(os.path.exists(path))          # jamais supprime

    def test_suffix_skips_existing_names_without_touching_them(self):
        write_fixture(self.p("cap.json"), b"A")
        write_fixture(self.p("cap_2.json"), b"B")
        used = xio.write_exclusive_with_suffix(self.p("cap.json"), b"NEW")
        self.assertEqual(os.path.basename(used), "cap_3.json")
        self.assertEqual(read_bytes(self.p("cap.json")), b"A")
        self.assertEqual(read_bytes(self.p("cap_2.json")), b"B")
        self.assertEqual(read_bytes(used), b"NEW")

    def test_suffix_gives_up_after_max_tries(self):
        for name in ("cap.json", "cap_2.json", "cap_3.json"):
            write_fixture(self.p(name), b"A")
        with self.assertRaises(xio.ExclusiveIOError):
            xio.write_exclusive_with_suffix(self.p("cap.json"), b"NEW", max_tries=3)
        self.assertEqual(sorted(os.listdir(self.tmp)), ["cap.json", "cap_2.json", "cap_3.json"])

    def test_streaming_writer_is_exclusive(self):
        path = self.p("s.bin")
        with xio.open_exclusive(path) as f:
            f.write(b"un\n")
            f.write(b"deux\n")
        self.assertEqual(read_bytes(path), b"un\ndeux\n")
        with self.assertRaises(FileExistsError):
            with xio.open_exclusive(path) as f:
                f.write(b"X")
        self.assertEqual(read_bytes(path), b"un\ndeux\n")

    def test_mkdir_exclusive(self):
        d = self.p("dossier")
        xio.mkdir_exclusive(d)
        self.assertTrue(os.path.isdir(d))
        write_fixture(os.path.join(d, "x.txt"), b"X")
        with self.assertRaises(FileExistsError):
            xio.mkdir_exclusive(d)
        self.assertEqual(os.listdir(d), ["x.txt"])
        with self.assertRaises(FileNotFoundError):
            xio.mkdir_exclusive(os.path.join(self.tmp, "a", "b"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "a")))

    def test_mkdir_on_existing_file_is_refused(self):
        write_fixture(self.p("f"), b"F")
        with self.assertRaises(FileExistsError):
            xio.mkdir_exclusive(self.p("f"))
        self.assertEqual(read_bytes(self.p("f")), b"F")


class JsonTest(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())

    def p(self, name):
        return os.path.join(self.tmp, name)

    def test_publish_json_marker_is_last_and_true(self):
        xio.publish_json(self.p("c.json"), {"b": 1, "a": [1, 2], "txt": "\u00e9"})
        raw = read_bytes(self.p("c.json"))
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(list(data)[-1], "complete")
        self.assertIs(data["complete"], True)
        self.assertEqual(xio.read_complete_json(self.p("c.json"))["a"], [1, 2])
        self.assertEqual(raw[-1:], b"\n")

    def test_read_complete_json_rejects_incomplete_files(self):
        cases = {
            "vide.json": "",
            "tronque.json": '{"a": 1, "compl',
            "sans_marqueur.json": '{"a": 1}',
            "marqueur_faux.json": '{"a": 1, "complete": false}',
            "marqueur_pas_dernier.json": '{"complete": true, "a": 1}',
            "liste.json": "[1, 2]",
        }
        for name, text in cases.items():
            write_fixture(self.p(name), text.encode("utf-8"))
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    xio.read_complete_json(self.p(name))

    def test_reserved_key_is_rejected_and_no_file_created(self):
        with self.assertRaises(ValueError):
            xio.publish_json(self.p("c.json"), {"complete": True})
        self.assertFalse(os.path.exists(self.p("c.json")))

    def test_publish_json_with_suffix_does_not_touch_existing(self):
        write_fixture(self.p("rapport.json"), b"{}")
        used = xio.publish_json_with_suffix(self.p("rapport.json"), {"x": 1})
        self.assertEqual(os.path.basename(used), "rapport_2.json")
        self.assertEqual(read_bytes(self.p("rapport.json")), b"{}")
        self.assertTrue(xio.read_complete_json(used)["complete"])


class RaceTest(unittest.TestCase):
    def test_exactly_one_writer_wins_each_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            for round_no in range(50):
                path = os.path.join(tmp, f"r{round_no}.bin")
                barrier = threading.Barrier(8)
                outcomes = [None] * 8

                def worker(i, path=path, barrier=barrier, outcomes=outcomes):
                    data = f"contenu-{i}".encode() * 1000
                    barrier.wait()
                    try:
                        xio.write_exclusive(path, data)
                        outcomes[i] = "ok"
                    except FileExistsError:
                        outcomes[i] = "existe"
                    except Exception as exc:
                        outcomes[i] = repr(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(outcomes.count("ok"), 1, outcomes)
                self.assertEqual(outcomes.count("existe"), 7, outcomes)
                winner = outcomes.index("ok")
                self.assertEqual(read_bytes(path), f"contenu-{winner}".encode() * 1000)

    def test_suffix_race_gives_each_writer_its_own_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "cap.json")
            barrier = threading.Barrier(8)
            results = [None] * 8

            def worker(i):
                barrier.wait()
                try:
                    results[i] = xio.write_exclusive_with_suffix(base, f"contenu-{i}".encode())
                except Exception as exc:
                    results[i] = repr(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(len(set(results)), 8, results)
            for i, path in enumerate(results):
                self.assertEqual(read_bytes(path), f"contenu-{i}".encode())


class NoReplaceTest(unittest.TestCase):
    def test_no_replace_rename_or_move_is_ever_called(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_fixture(os.path.join(tmp, "pris.json"), b"{}")
            boom = AssertionError("fonction de remplacement ou de renommage appelee")
            with mock.patch("os.replace", side_effect=boom), mock.patch("os.rename", side_effect=boom), \
                    mock.patch("shutil.move", side_effect=boom), mock.patch("shutil.copy", side_effect=boom), \
                    mock.patch("shutil.copyfile", side_effect=boom):
                xio.write_exclusive(os.path.join(tmp, "a.bin"), b"x")
                xio.write_exclusive_with_suffix(os.path.join(tmp, "pris.json"), b"y")
                xio.publish_json(os.path.join(tmp, "c.json"), {"k": 1})
                xio.publish_json_with_suffix(os.path.join(tmp, "c.json"), {"k": 2})
                xio.mkdir_exclusive(os.path.join(tmp, "dossier"))
                with xio.open_exclusive(os.path.join(tmp, "s.bin")) as f:
                    f.write(b"z")
            self.assertEqual(read_bytes(os.path.join(tmp, "pris.json")), b"{}")


class StaticAnalysisTest(unittest.TestCase):
    def test_module_itself_has_no_forbidden_call(self):
        with open(SCRIPT, encoding="utf-8") as f:
            self.assertEqual(xio.find_forbidden_calls(f.read()), [])

    def test_detector_flags_bad_code_and_accepts_good_code(self):
        bad = [
            'import os\nos.replace("a", "b")',
            'import os\nos.rename("a", "b")',
            'import os\nos.remove("a")',
            'import shutil\nshutil.move("a", "b")',
            'import shutil\nshutil.rmtree("d")',
            'p.write_text("x")',
            'open("x", "w")',
            'open("x", mode="ab")',
            'open("x", "r+")',
            'open("x", mode)',
            'import os\nos.open("x", os.O_CREAT)',
            'from pathlib import Path\nPath("a").replace(Path("b"))',
            "f.truncate(0)",
        ]
        good = [
            '"abc".replace("a", "b")',
            'open("x")',
            'open("x", "rb")',
            'open("x", "r", encoding="utf-8")',
            'import os\nos.open("x", os.O_WRONLY | os.O_CREAT | os.O_EXCL)',
            'import os\nos.mkdir("d")',
            "x = [1].copy()",
        ]
        for src in bad:
            with self.subTest(src=src):
                self.assertTrue(xio.find_forbidden_calls(src), src)
        for src in good:
            with self.subTest(src=src):
                self.assertEqual(xio.find_forbidden_calls(src), [], src)


if __name__ == "__main__":
    unittest.main()
