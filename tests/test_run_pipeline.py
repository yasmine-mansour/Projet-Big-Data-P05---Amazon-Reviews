"""Test T06 : l'orchestrateur respecte les dependances, refuse l'ecrasement et documente la concurrence.
Un faux executeur remplace Docker : aucun cluster n'est necessaire."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    spec = importlib.util.spec_from_file_location("run_pipeline", os.path.join(ROOT, "scripts", "run_pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RP = load()
YARN_HEADER = "Total number of applications (application-types: [] and states: [SUBMITTED, ACCEPTED, RUNNING]):2\n" \
              "                Application-Id\tApplication-Name\tApplication-Type\tUser\tQueue\tState\tFinal-State\tProgress\tTracking-URL\n"


def yarn_text(tag, mr1, mr3):
    rows = []
    for i, (name, state) in enumerate((("mr1", mr1), ("mr3", mr3))):
        if state:
            rows.append(f"application_1_000{i}\tp05-{name}-{tag}\tMAPREDUCE\thadoop\tdefault\t{state}\tUNDEFINED\t50%\thttp://x")
    return YARN_HEADER + "\n".join(rows) + "\n"


class FakeHandle:
    def __init__(self, runner, job, rc, polls):
        self.runner, self.job, self.rc, self.left, self.reported = runner, job, rc, polls, False

    def poll(self):
        if self.left > 0:
            self.left -= 1
            return None
        if not self.reported:
            self.runner.events.append(f"finished:{self.job}")
            self.reported = True
        return self.rc

    def wait(self):
        self.left = 0
        return self.poll()


class FakeRunner:
    def __init__(self, root, tag, results=None, datanodes=1, yarn=None, polls=3):
        self.root, self.tag, self.datanodes, self.polls = root, tag, datanodes, polls
        self.results = {"mr1": ("VALID", 0), "mr3": ("VALID", 0), "mr2": ("VALID", 0)}
        self.results.update(results or {})
        self.exists, self.run_info, self.events, self.calls = {}, {}, [], []
        self.yarn = iter(yarn or [])

    def local_of(self, container_path):
        return os.path.join(self.root, "data", container_path[len("/datasets/"):].replace("/", os.sep))

    def run(self, args):
        self.calls.append(list(args))
        if args[:3] == ["docker", "compose", "cp"]:
            return 0, "", ""
        cmd = args[5:]
        if cmd[:3] == ["hdfs", "dfsadmin", "-report"]:
            return 0, f"Live datanodes ({self.datanodes}):\n", ""
        if cmd[:2] == ["hdfs", "dfs"]:
            op = cmd[2]
            if op == "-test":
                return (0 if cmd[4] in self.exists else 1), "", ""
            if op == "-mkdir":
                for p in cmd[4:]:
                    self.exists[p] = None
                return 0, "", ""
            if op == "-put":
                src, dst = cmd[3], cmd[4]
                self.exists[dst.rstrip("/") + "/" + os.path.basename(src)] = os.path.getsize(self.local_of(src))
                self.events.append("put:" + os.path.basename(src))
                return 0, "", ""
            if op == "-stat":
                size = self.exists.get(cmd[4])
                return (0, str(size), "") if size is not None else (1, "", "no such file")
            if op == "-cat":
                info = self.run_info.get(cmd[3])
                return (0, json.dumps(info), "") if info else (1, "", "no such file")
        if cmd[0] == "yarn":
            return 0, next(self.yarn, ""), ""
        raise AssertionError(f"commande inattendue : {args}")

    def start(self, args, log_path):
        self.calls.append(list(args))
        cmd = args[5:]
        main_class = cmd[3]
        job = "mr1" if "Mr1Job" in main_class else "mr3" if "Mr3Job" in main_class else "mr2"
        rest = cmd[4:]
        positional = [x for i, x in enumerate(rest) if x != "-D" and not (i > 0 and rest[i - 1] == "-D")]
        out = positional[1]
        status, rc = self.results[job]
        self.events.append(f"start:{job}")
        if status != "NO_INFO":
            self.exists[out] = None
            self.run_info[out + "/_RUN_INFO.json"] = {"status": status, "counters": {"lines_read": 7}}
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("fake log\n")
        return FakeHandle(self, job, rc, self.polls)

    def job_calls(self):
        return [c for c in self.calls if len(c) > 7 and c[6:8] == ["jar", "/tmp/p05-mr-1.0.0.jar"]]


class PipelineTest(unittest.TestCase):
    TAG = "run_t_001"

    def setUp(self):
        self.root = tempfile.mkdtemp()
        sd = os.path.join(self.root, "data", "silver", "dev2_r00200")
        os.makedirs(sd)
        with open(os.path.join(sd, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"N_products": 1866}, f)
        for n, content in (("tokens.tsv", "k\tP\tgreat fridge\n"), ("ratings.tsv", "k\tP\t2023-02\t5.0\n")):
            with open(os.path.join(sd, n), "w", encoding="utf-8", newline="\n") as f:
                f.write(content)
        os.makedirs(os.path.join(self.root, "mr", "target"))
        with open(os.path.join(self.root, "mr", "target", "p05-mr-1.0.0.jar"), "wb") as f:
            f.write(b"fake jar")

    def args(self, *extra, tag=None):
        argv = ["--silver", "dev2_r00200", "--tag", tag or self.TAG, "--poll-seconds", "0",
                "--summary-dir", os.path.join(self.root, "sum"), "--log-dir", os.path.join(self.root, "logs")] + list(extra)
        return RP.build_parser().parse_args(argv)

    def run_pipeline(self, runner, *extra, tag=None):
        p = RP.Pipeline(runner, self.args(*extra, tag=tag), root=self.root, sleep=lambda s: None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                code = p.run()
            except RP.Abort as e:
                code = 2
                out.write(str(e))
        return code, p, out.getvalue()

    def summary(self):
        with open(os.path.join(self.root, "sum", self.TAG + ".json"), encoding="utf-8") as f:
            return json.load(f)

    def test_T06_all_valid_runs_mr2_after_mr1_with_manifest_n(self):
        r = FakeRunner(self.root, self.TAG)
        code, p, _ = self.run_pipeline(r)
        self.assertEqual(code, 0)
        s = self.summary()
        self.assertEqual(s["final_status"], "VALID")
        self.assertEqual([st["step"] for st in s["steps"] if st.get("step") in ("MR1", "MR2", "MR3")].count("MR2"), 1)
        self.assertLess(r.events.index("finished:mr1"), r.events.index("start:mr2"))
        mr2_cmd = [c for c in r.job_calls() if "Mr2Job" in c[8]][0]
        self.assertIn("p05.mr2.n_products=1866", mr2_cmd)
        self.assertIn(f"/p05/gold/mr1_product_tf/{self.TAG}", mr2_cmd)   # entree de MR2 = sortie de MR1
        self.assertEqual(s["N_products"], 1866)
        self.assertEqual(len(s["jar_sha256"]), 64)

    def test_T06_mr1_and_mr3_are_submitted_before_either_finishes(self):
        r = FakeRunner(self.root, self.TAG)
        self.run_pipeline(r)
        self.assertLess(r.events.index("start:mr3"), r.events.index("finished:mr1"))

    def test_T06_invalid_mr1_skips_mr2(self):
        r = FakeRunner(self.root, self.TAG, results={"mr1": ("INVALID", 3)})
        code, _p, _ = self.run_pipeline(r)
        self.assertEqual(code, 1)
        self.assertNotIn("start:mr2", r.events)
        s = self.summary()
        self.assertEqual(s["final_status"], "INVALID")
        self.assertTrue(any(st.get("step") == "MR2" and st.get("status") == "SKIPPED" for st in s["steps"]))

    def test_T06_invalid_mr3_still_runs_mr2_but_pipeline_is_invalid(self):
        r = FakeRunner(self.root, self.TAG, results={"mr3": ("INVALID", 3)})
        code, _p, _ = self.run_pipeline(r)
        self.assertEqual(code, 1)
        self.assertIn("start:mr2", r.events)
        self.assertEqual(self.summary()["final_status"], "INVALID")

    def test_T06_failed_job_without_run_info_is_not_valid(self):
        r = FakeRunner(self.root, self.TAG, results={"mr1": ("NO_INFO", 1)})
        code, _p, _ = self.run_pipeline(r)
        self.assertEqual(code, 1)
        self.assertNotIn("start:mr2", r.events)

    def test_T06_refuses_existing_output_and_launches_nothing(self):
        r = FakeRunner(self.root, self.TAG)
        r.exists[f"/p05/gold/mr3_product_month/{self.TAG}"] = None
        code, _p, out = self.run_pipeline(r)
        self.assertEqual(code, 2)
        self.assertIn("deja existantes", out)
        self.assertEqual(r.job_calls(), [])

    def test_T06_aborts_without_live_datanode(self):
        r = FakeRunner(self.root, self.TAG, datanodes=0)
        code, _p, _ = self.run_pipeline(r)
        self.assertEqual(code, 2)
        self.assertEqual(r.job_calls(), [])

    def test_T06_loads_silver_when_absent_and_skips_when_present(self):
        r = FakeRunner(self.root, self.TAG)
        self.run_pipeline(r)
        self.assertEqual(r.events.count("put:tokens.tsv"), 1)
        r2 = FakeRunner(self.root, "run_t_002")
        for k, f in (("tokens", "tokens.tsv"), ("ratings", "ratings.tsv")):
            d = f"/p05/silver/dev2_r00200/{k}"
            r2.exists[d] = None
            r2.exists[f"{d}/{f}"] = os.path.getsize(os.path.join(self.root, "data", "silver", "dev2_r00200", f))
        self.TAG = "run_t_002"
        self.run_pipeline(r2, tag="run_t_002")
        self.assertNotIn("put:tokens.tsv", r2.events)

    def test_T06_refuses_silver_with_different_size_in_hdfs(self):
        r = FakeRunner(self.root, self.TAG)
        r.exists["/p05/silver/dev2_r00200/tokens"] = None
        r.exists["/p05/silver/dev2_r00200/tokens/tokens.tsv"] = 999999
        code, _p, out = self.run_pipeline(r)
        self.assertEqual(code, 2)
        self.assertIn("different", out)
        self.assertEqual(r.job_calls(), [])

    def test_T06_documents_observed_concurrency(self):
        yarn = [yarn_text(self.TAG, "RUNNING", "RUNNING"), yarn_text(self.TAG, "RUNNING", "RUNNING")]
        r = FakeRunner(self.root, self.TAG, yarn=yarn)
        self.run_pipeline(r)
        c = self.summary()["observed_concurrency"]
        self.assertTrue(c["mr1_and_mr3_running_at_the_same_time"])
        self.assertFalse(c["one_job_waited_in_ACCEPTED_while_other_ran"])

    def test_T06_documents_serialized_execution(self):
        yarn = [yarn_text(self.TAG, "RUNNING", "ACCEPTED"), yarn_text(self.TAG, "RUNNING", "ACCEPTED")]
        r = FakeRunner(self.root, self.TAG, yarn=yarn)
        self.run_pipeline(r)
        c = self.summary()["observed_concurrency"]
        self.assertFalse(c["mr1_and_mr3_running_at_the_same_time"])
        self.assertTrue(c["one_job_waited_in_ACCEPTED_while_other_ran"])

    def test_T06_sequential_mode_runs_mr1_to_end_before_mr3(self):
        r = FakeRunner(self.root, self.TAG)
        self.run_pipeline(r, "--sequential")
        self.assertLess(r.events.index("finished:mr1"), r.events.index("start:mr3"))

    def test_T06_dry_run_executes_nothing(self):
        r = FakeRunner(self.root, self.TAG)
        code, _p, out = self.run_pipeline(r, "--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual(r.calls, [])
        self.assertIn("Mr2Job", out)

    def test_parse_yarn_list_ignores_other_jobs_and_headers(self):
        text = yarn_text(self.TAG, "RUNNING", "ACCEPTED") + "application_9_0009\tautre-job\tMAPREDUCE\thadoop\tdefault\tRUNNING\tUNDEFINED\t5%\thttp://x\n"
        st = RP.parse_yarn_list(text, {f"p05-mr1-{self.TAG}", f"p05-mr3-{self.TAG}"})
        self.assertEqual(st, {f"p05-mr1-{self.TAG}": "RUNNING", f"p05-mr3-{self.TAG}": "ACCEPTED"})


if __name__ == "__main__":
    unittest.main()
