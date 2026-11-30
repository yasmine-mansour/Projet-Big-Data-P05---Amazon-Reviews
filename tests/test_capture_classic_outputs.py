"""Tests de la capture des sorties classiques : aucun cluster Hadoop, lecteur et processus simules."""
import contextlib
import datetime
import hashlib
import importlib.util
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
SCRIPT = os.path.join(SCRIPTS, "capture_classic_outputs.py")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)


def load_module():
    spec = importlib.util.spec_from_file_location("capture_classic_outputs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cap = load_module()
import exclusive_io as xio  # noqa: E402

FIXED = datetime.datetime(2026, 12, 1, 10, 11, 12, tzinfo=datetime.timezone.utc)
STAMP_NAME = "classic_outputs_C0_avant_20261201T101112Z.json"


def fixed_now():
    return FIXED


def small_reference():
    return (
        {"path": "/p05/t/ratings.tsv", "what": "avis", "expected_lines": 3},
        {"path": "/p05/t/tokens.tsv", "what": "avis", "expected_lines": 3},
        {"path": "/p05/t/mr1/part-r-00000", "what": "couples", "expected_lines": 5},
        {"path": "/p05/t/mr2/part-r-00000", "what": "couples", "expected_lines": 5},
        {"path": "/p05/t/mr3/part-r-00000", "what": "couples", "expected_lines": 2},
    )


def contents_for(reference):
    return {s["path"]: b"".join(f"{s['path']} ligne {i} \u00e9\n".encode("utf-8") for i in range(s["expected_lines"]))
            for s in reference}


class FakeReader:
    def __init__(self, contents, fail_on=(), chunk=5):
        self.contents, self.fail_on, self.chunk, self.calls = dict(contents), set(fail_on), chunk, []

    def cat(self, path):
        self.calls.append(path)
        if path in self.fail_on:
            yield b"sortie partielle\n"
            raise cap.HdfsReadError(path, 1, "echec simule")
        data = self.contents[path]
        for i in range(0, len(data), self.chunk):
            yield data[i:i + self.chunk]


def run(argv, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cap.main(argv, **kwargs)
    return code, out.getvalue(), err.getvalue()


def make_fake_popen(stdout=b"", stderr=b"", code=0, record=None):
    class FakePopen:
        def __init__(self, command, **kwargs):
            self.command, self.kwargs = command, kwargs
            self.stdout, self.stderr = io.BytesIO(stdout), io.BytesIO(stderr)
            self.killed = False
            if record is not None:
                record.append(self)

        def wait(self):
            return code

        def kill(self):
            self.killed = True

    return FakePopen


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.ref = small_reference()
        self.contents = contents_for(self.ref)

    def capture_args(self):
        return ["--label", "C0_avant", "--logs-dir", self.tmp]

    def test_capture_writes_complete_json_with_hashes_computed_from_data(self):
        code, out, err = run(self.capture_args(), reader=FakeReader(self.contents), now=fixed_now, reference=self.ref)
        self.assertEqual(code, 0, out + err)
        self.assertEqual(os.listdir(self.tmp), [STAMP_NAME])
        data = xio.read_complete_json(os.path.join(self.tmp, STAMP_NAME))
        self.assertEqual(data["label"], "C0_avant")
        self.assertTrue(data["all_lines_match_expected"])
        self.assertEqual(data["script_sha256"], xio.sha256_file(SCRIPT))
        self.assertEqual(len(data["files"]), 5)
        for entry in data["files"]:
            content = self.contents[entry["path"]]
            self.assertEqual(entry["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(entry["bytes"], len(content))
            self.assertEqual(entry["lines"], content.count(b"\n"))
            self.assertTrue(entry["ends_with_newline"])
            self.assertTrue(entry["lines_match_expected"])
            self.assertRegex(entry["sha256"], r"\A[0-9a-f]{64}\Z")

    def test_existing_capture_is_never_replaced(self):
        existing = os.path.join(self.tmp, STAMP_NAME)
        with open(existing, "wb") as f:
            f.write(b"{}")
        code, out, err = run(self.capture_args(), reader=FakeReader(self.contents), now=fixed_now, reference=self.ref)
        self.assertEqual(code, 0, out + err)
        with open(existing, "rb") as f:
            self.assertEqual(f.read(), b"{}")
        self.assertEqual(sorted(os.listdir(self.tmp)), [STAMP_NAME, STAMP_NAME.replace(".json", "_2.json")])

    def test_read_failure_creates_no_file(self):
        reader = FakeReader(self.contents, fail_on=[self.ref[1]["path"]])
        code, out, err = run(self.capture_args(), reader=reader, now=fixed_now, reference=self.ref)
        self.assertEqual(code, 2)
        self.assertEqual(os.listdir(self.tmp), [])
        self.assertIn("echec simule", err)

    def test_empty_output_creates_no_file(self):
        contents = dict(self.contents)
        contents[self.ref[2]["path"]] = b""
        code, out, err = run(self.capture_args(), reader=FakeReader(contents), now=fixed_now, reference=self.ref)
        self.assertEqual(code, 2)
        self.assertEqual(os.listdir(self.tmp), [])
        self.assertIn("sortie vide", err)

    def test_missing_logs_dir_is_an_error(self):
        reader = FakeReader(self.contents)
        missing = os.path.join(self.tmp, "absent")
        code, out, err = run(["--label", "C0_avant", "--logs-dir", missing], reader=reader, now=fixed_now, reference=self.ref)
        self.assertEqual(code, 2)
        self.assertIn("n'existe pas", err)
        self.assertEqual(reader.calls, [])
        self.assertFalse(os.path.exists(missing))

    def test_line_count_mismatch_is_recorded_and_returns_1(self):
        contents = dict(self.contents)
        contents[self.ref[3]["path"]] += b"ligne en trop\n"
        code, out, err = run(self.capture_args(), reader=FakeReader(contents), now=fixed_now, reference=self.ref)
        self.assertEqual(code, 1)
        data = xio.read_complete_json(os.path.join(self.tmp, STAMP_NAME))
        self.assertFalse(data["all_lines_match_expected"])
        flags = {e["path"]: e["lines_match_expected"] for e in data["files"]}
        self.assertFalse(flags[self.ref[3]["path"]])
        self.assertEqual(sum(flags.values()), 4)
        self.assertIn("ECART", err)

    def test_no_replace_or_rename_is_called(self):
        boom = AssertionError("fonction de remplacement ou de renommage appelee")
        with mock.patch("os.replace", side_effect=boom), mock.patch("os.rename", side_effect=boom), \
                mock.patch("shutil.move", side_effect=boom):
            code, out, err = run(self.capture_args(), reader=FakeReader(self.contents), now=fixed_now, reference=self.ref)
        self.assertEqual(code, 0, out + err)

    def test_each_reference_file_is_read_exactly_once_in_order(self):
        reader = FakeReader(self.contents)
        run(self.capture_args(), reader=reader, now=fixed_now, reference=self.ref)
        self.assertEqual(reader.calls, [s["path"] for s in self.ref])


class DigestTest(unittest.TestCase):
    def test_digest_counts_lines_like_wc_and_detects_missing_final_newline(self):
        info = cap.digest_stream([b"a\nb"])
        self.assertEqual((info["bytes"], info["lines"], info["ends_with_newline"]), (3, 1, False))
        info = cap.digest_stream([b"a\n", b"", b"b\n"])
        self.assertEqual((info["lines"], info["ends_with_newline"]), (2, True))

    def test_digest_hash_is_independent_of_chunking(self):
        data = b"x\n" * 1000
        expected = hashlib.sha256(data).hexdigest()
        for size in (1, 7, 100, 5000):
            chunks = [data[i:i + size] for i in range(0, len(data), size)]
            self.assertEqual(cap.digest_stream(chunks)["sha256"], expected)


class DockerReaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())

    def test_command_is_exact_and_read_only(self):
        record = []
        reader = cap.DockerHdfsReader(cwd=self.tmp, popen=make_fake_popen(b"abc\n", b"", 0, record))
        data = b"".join(reader.cat("/p05/x/part-r-00000"))
        self.assertEqual(data, b"abc\n")
        proc = record[0]
        self.assertEqual(proc.command, ["docker", "compose", "exec", "-T", "namenode", "hdfs", "dfs", "-cat",
                                        "/p05/x/part-r-00000"])
        self.assertFalse(proc.kwargs.get("shell", False))
        self.assertEqual(proc.kwargs["cwd"], self.tmp)

    def test_nonzero_exit_code_is_an_error_even_with_output(self):
        reader = cap.DockerHdfsReader(cwd=self.tmp, popen=make_fake_popen(b"partiel", b"No such file or directory", 1))
        with self.assertRaises(cap.HdfsReadError) as cm:
            b"".join(reader.cat("/p05/x"))
        self.assertIn("No such file", str(cm.exception))
        self.assertEqual(cm.exception.returncode, 1)

    def test_missing_docker_executable_creates_no_file(self):
        def boom(command, **kwargs):
            raise FileNotFoundError("docker introuvable")

        logs = os.path.join(self.tmp, "logs")
        os.mkdir(logs)
        code, out, err = run(["--label", "C0_avant", "--logs-dir", logs], reader=cap.DockerHdfsReader(cwd=self.tmp, popen=boom),
                             now=fixed_now, reference=small_reference())
        self.assertEqual(code, 2)
        self.assertEqual(os.listdir(logs), [])

    def test_build_command_rejects_unsafe_paths(self):
        self.assertEqual(cap.build_command("/p05/x")[-2:], ["-cat", "/p05/x"])
        for bad in ("p05/x", "/p05/a b", "/p05/a\nb", "", None, "-cat"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cap.build_command(bad)


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.ref = small_reference()
        self.contents = contents_for(self.ref)

    def make_capture(self, name, contents):
        folder = os.path.join(self.tmp, name)
        os.mkdir(folder)
        code, out, err = run(["--label", "C0_avant", "--logs-dir", folder], reader=FakeReader(contents), now=fixed_now,
                             reference=self.ref)
        self.assertEqual(code, 0, out + err)
        return os.path.join(folder, STAMP_NAME)

    def test_identical_captures(self):
        a, b = self.make_capture("a", self.contents), self.make_capture("b", self.contents)
        before = (sorted(os.listdir(os.path.dirname(a))), sorted(os.listdir(os.path.dirname(b))))
        code, out, err = run(["--compare", a, b])
        self.assertEqual(code, 0, out + err)
        self.assertIn("identiques", out)
        self.assertEqual(before, (sorted(os.listdir(os.path.dirname(a))), sorted(os.listdir(os.path.dirname(b)))))

    def test_one_byte_difference_is_detected(self):
        changed = dict(self.contents)
        first = self.ref[0]["path"]
        changed[first] = bytes([changed[first][0] ^ 1]) + changed[first][1:]
        a, b = self.make_capture("a", self.contents), self.make_capture("b", changed)
        code, out, err = run(["--compare", a, b])
        self.assertEqual(code, 1)
        self.assertIn("DIFFERENTES", out)
        self.assertIn(first, out)
        self.assertIn("sha256", out)
        self.assertNotIn(self.ref[1]["path"], out)

    def test_hash_of_62_characters_is_rejected(self):
        good = self.make_capture("a", self.contents)
        bad_dir = os.path.join(self.tmp, "bad")
        os.mkdir(bad_dir)
        entries = [{"path": s["path"], "bytes": 1, "lines": 1, "sha256": "a" * 62} for s in self.ref]
        bad = xio.publish_json(os.path.join(bad_dir, "bad.json"), {"files": entries})
        code, out, err = run(["--compare", good, bad])
        self.assertEqual(code, 2)
        self.assertIn("empreinte", err)

    def test_incomplete_capture_is_rejected(self):
        good = self.make_capture("a", self.contents)
        incomplete = os.path.join(self.tmp, "incomplete.json")
        with open(incomplete, "wb") as f:
            f.write(b'{"files": []}')
        code, out, err = run(["--compare", good, incomplete])
        self.assertEqual(code, 2)
        self.assertIn("incomplete", err)

    def test_different_file_sets_are_rejected(self):
        good = self.make_capture("a", self.contents)
        other_dir = os.path.join(self.tmp, "other")
        os.mkdir(other_dir)
        entries = [{"path": s["path"], "bytes": 1, "lines": 1, "sha256": "a" * 64} for s in self.ref[:4]]
        other = xio.publish_json(os.path.join(other_dir, "other.json"), {"files": entries})
        code, out, err = run(["--compare", good, other])
        self.assertEqual(code, 2)
        self.assertIn("memes fichiers", err)


class StaticTest(unittest.TestCase):
    def read_source(self):
        with open(SCRIPT, encoding="utf-8") as f:
            return f.read()

    def test_no_forbidden_calls_in_source(self):
        self.assertEqual(xio.find_forbidden_calls(self.read_source()), [])

    def test_no_hdfs_write_command_or_shell_in_source(self):
        source = self.read_source()
        for token in ("-put", "-mkdir", "-rm", "-mv", "-cp ", "-touchz", "-appendToFile", "-copyFromLocal",
                      "-moveFromLocal", "-chmod", "-chown", "-truncate", "-skipTrash", "shell=True", "os.system"):
            with self.subTest(token=token):
                self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
