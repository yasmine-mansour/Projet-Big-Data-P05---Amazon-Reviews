#!/usr/bin/env python3
"""run_pipeline.py - orchestration du socle MapReduce (T06) : MR1 || MR3, puis MR2 apres MR1.

Enchaine, pour un lot silver deja produit (data/silver/<silver>) :
  1. controles : fichiers locaux, jar, DataNode vivant, sorties HDFS inexistantes (jamais d'ecrasement) ;
  2. silver dans HDFS (charge s'il est absent ; refuse s'il existe avec une taille differente) ;
  3. envoi du jar dans le conteneur ;
  4. MR1 et MR3 soumis ENSEMBLE (ou l'un apres l'autre avec --sequential) ; l'etat YARN est releve
     toutes les --poll-seconds secondes pour DOCUMENTER ce qui s'est vraiment execute en meme temps ;
  5. MR2 UNIQUEMENT si MR1 s'est termine avec le statut VALID (dependance respectee) ; N vient du manifest.json du silver ;
  6. un compte rendu JSON (docs/pipeline_runs/<tag>.json) : commandes, horodatages, statuts, empreinte du jar, concurrence observee.
Codes de sortie : 0 tout VALID ; 1 un job invalide ou en echec ; 2 controle prealable en echec (rien n'a ete lance).

Exemples (PowerShell, depuis la racine du projet) :
  py scripts\\run_pipeline.py --silver toy_r10000 --tag run_toy_002 --dry-run
  py scripts\\run_pipeline.py --silver dev2_r00200 --tag run_dev2_002
  py scripts\\run_pipeline.py --silver dev2_r00200 --tag run_dev2_003 --sequential
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JAR_IN_CONTAINER = "/tmp/p05-mr-1.0.0.jar"
HADOOP = "/opt/hadoop/bin/hadoop"


class Abort(Exception):
    """Controle prealable en echec : rien n'est lance."""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DockerRunner:
    """Execute de vraies commandes ; remplace par un faux dans les tests."""

    def __init__(self, cwd):
        self.cwd = cwd

    def run(self, args):
        p = subprocess.run(args, cwd=self.cwd, capture_output=True)
        return p.returncode, p.stdout.decode("utf-8", errors="replace"), p.stderr.decode("utf-8", errors="replace")

    def start(self, args, log_path):
        f = open(log_path, "wb")
        proc = subprocess.Popen(args, cwd=self.cwd, stdout=f, stderr=subprocess.STDOUT)
        return _Handle(proc, f)


class _Handle:
    def __init__(self, proc, logfile):
        self.proc, self.logfile = proc, logfile

    def poll(self):
        rc = self.proc.poll()
        if rc is not None and not self.logfile.closed:
            self.logfile.close()
        return rc

    def wait(self):
        rc = self.proc.wait()
        if not self.logfile.closed:
            self.logfile.close()
        return rc


def parse_yarn_list(text, names):
    """Releve {nom_de_job: etat} pour les jobs demandes, depuis la sortie de `yarn application -list`."""
    states = {}
    for line in text.splitlines():
        if not line.strip().startswith("application_"):
            continue
        cols = [c.strip() for c in line.split("\t")]
        if len(cols) > 5 and cols[1] in names:
            states[cols[1]] = cols[5]
    return states


class Pipeline:
    def __init__(self, runner, args, root=ROOT, sleep=time.sleep):
        self.r, self.a, self.root, self.sleep = runner, args, root, sleep
        base = args.hdfs_base.rstrip("/")
        self.silver_dir = os.path.join(root, "data", "silver", args.silver)
        self.c_silver = f"/datasets/silver/{args.silver}"
        self.jar = args.jar if os.path.isabs(args.jar) else os.path.join(root, args.jar)
        self.paths = {
            "tokens": f"{base}/silver/{args.silver}/tokens",
            "ratings": f"{base}/silver/{args.silver}/ratings",
            "mr1": f"{base}/gold/mr1_product_tf/{args.tag}",
            "mr3": f"{base}/gold/mr3_product_month/{args.tag}",
            "mr2": f"{base}/gold/mr2_product_tfidf/{args.tag}",
        }
        self.summary = {"tag": args.tag, "silver": args.silver, "started_utc": utc_now(), "steps": [],
                        "mode": "sequentiel" if args.sequential else "soumission simultanee MR1 + MR3"}

    # --- commandes ---
    @staticmethod
    def dc(*a):
        return ["docker", "compose", *a]

    def ex(self, *a):
        return self.dc("exec", "-T", "namenode", *a)

    def hdfs(self, *a):
        return self.ex("hdfs", "dfs", *a)

    def job_cmd(self, job):
        a, p = self.a, self.paths
        if job == "mr1":
            return self.ex(HADOOP, "jar", JAR_IN_CONTAINER, "tn.isima.p05.mr1.Mr1Job", p["tokens"], p["mr1"], a.tag)
        if job == "mr3":
            return self.ex(HADOOP, "jar", JAR_IN_CONTAINER, "tn.isima.p05.mr3.Mr3Job",
                           "-D", f"p05.mr3.source_silver_run={a.silver}", p["ratings"], p["mr3"], a.tag)
        return self.ex(HADOOP, "jar", JAR_IN_CONTAINER, "tn.isima.p05.mr2.Mr2Job",
                       "-D", f"p05.mr2.n_products={self.n_products}", "-D", f"p05.mr2.source_run={a.tag}",
                       p["mr1"], p["mr2"], a.tag)

    # --- controles ---
    def precheck_local(self):
        for n in ("manifest.json", "tokens.tsv", "ratings.tsv"):
            if not os.path.isfile(os.path.join(self.silver_dir, n)):
                raise Abort(f"Fichier silver manquant : {os.path.join(self.silver_dir, n)}")
        if not os.path.isfile(self.jar):
            raise Abort(f"Jar introuvable : {self.jar} (lance `mvn -q package` dans le dossier mr)")
        with open(os.path.join(self.silver_dir, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        self.n_products = int(man.get("N_products", 0))
        if self.n_products <= 0:
            raise Abort("N_products absent ou nul dans manifest.json")
        self.summary["N_products"] = self.n_products
        self.summary["silver_manifest_sha256"] = sha256_file(os.path.join(self.silver_dir, "manifest.json"))
        self.summary["jar_sha256"] = sha256_file(self.jar)

    def precheck_cluster(self):
        rc, out, err = self.r.run(self.ex("hdfs", "dfsadmin", "-report"))
        m = re.search(r"Live datanodes \((\d+)\)", out)
        if rc != 0 or not m or int(m.group(1)) < 1:
            raise Abort("Aucun DataNode vivant (ou cluster injoignable) : lance `docker compose up -d` puis reessaie")

    def precheck_outputs(self):
        existing = []
        for k in ("mr1", "mr3", "mr2"):
            rc, _o, _e = self.r.run(self.hdfs("-test", "-e", self.paths[k]))
            if rc == 0:
                existing.append(self.paths[k])
        if existing:
            raise Abort("Sorties HDFS deja existantes (pas d'ecrasement ; change --tag) : " + ", ".join(existing))
        summary_path = self.summary_path()
        if os.path.exists(summary_path):
            raise Abort(f"Compte rendu deja existant : {summary_path} (change --tag)")

    def ensure_silver(self):
        for key, fname in (("tokens", "tokens.tsv"), ("ratings", "ratings.tsv")):
            d = self.paths[key]
            local_size = os.path.getsize(os.path.join(self.silver_dir, fname))
            rc, _o, _e = self.r.run(self.hdfs("-test", "-d", d))
            if rc != 0:
                for cmd in (self.hdfs("-mkdir", "-p", d), self.hdfs("-put", f"{self.c_silver}/{fname}", d + "/")):
                    rc, _o, err = self.r.run(cmd)
                    if rc != 0:
                        raise Abort(f"Chargement du silver impossible ({' '.join(cmd[-3:])}) : {err.strip()[:200]}")
                self.summary["steps"].append({"step": f"chargement silver {key}", "status": "charge"})
            rc, out, _e = self.r.run(self.hdfs("-stat", "%b", f"{d}/{fname}"))
            if rc != 0 or out.strip() != str(local_size):
                raise Abort(f"Silver {key} dans HDFS different du fichier local (taille HDFS {out.strip() or '?'} "
                            f"contre {local_size}) : verifie ou choisis un autre lot")

    def copy_jar(self):
        rc, _o, err = self.r.run(self.dc("cp", self.jar, f"namenode:{JAR_IN_CONTAINER}"))
        if rc != 0:
            raise Abort(f"Copie du jar impossible : {err.strip()[:200]}")

    # --- execution ---
    def summary_path(self):
        return os.path.join(self.a.summary_dir, f"{self.a.tag}.json")

    def log_path(self, job):
        os.makedirs(self.a.log_dir, exist_ok=True)
        return os.path.join(self.a.log_dir, f"pipeline_{self.a.tag}_{job}.log")

    def read_run_info(self, job):
        rc, out, _e = self.r.run(self.hdfs("-cat", self.paths[job] + "/_RUN_INFO.json"))
        try:
            return json.loads(out) if rc == 0 else None
        except json.JSONDecodeError:
            return None

    def record(self, job, cmd, t_start, t_end, rc, started_utc, finished_utc):
        info = self.read_run_info(job)
        step = {"step": job.upper(), "command": cmd, "exit_code": rc, "started_utc": started_utc,
                "finished_utc": finished_utc, "seconds": round(t_end - t_start, 1),
                "status": (info or {}).get("status", "ILLISIBLE"), "output": self.paths[job],
                "counters": (info or {}).get("counters")}
        self.summary["steps"].append(step)
        return rc == 0 and step["status"] == "VALID"

    def run_blocking(self, job):
        cmd = self.job_cmd(job)
        s_utc, t0 = utc_now(), time.monotonic()
        h = self.r.start(cmd, self.log_path(job))
        rc = h.wait()
        return self.record(job, cmd, t0, time.monotonic(), rc, s_utc, utc_now())

    def run_simultaneous(self):
        names = {f"p05-mr1-{self.a.tag}": "mr1", f"p05-mr3-{self.a.tag}": "mr3"}
        starts, handles, cmds = {}, {}, {}
        for job in ("mr1", "mr3"):
            cmds[job] = self.job_cmd(job)
            starts[job] = (utc_now(), time.monotonic())
            handles[job] = self.r.start(cmds[job], self.log_path(job))
        ends, rcs, samples = {}, {}, []
        while len(ends) < 2:
            for job, h in handles.items():
                rc = h.poll()
                if rc is not None and job not in ends:
                    ends[job], rcs[job] = (utc_now(), time.monotonic()), rc
            if len(ends) < 2:
                rc, out, _e = self.r.run(self.dc("exec", "-T", "namenode", "yarn", "application", "-list"))
                if rc == 0:
                    st = parse_yarn_list(out, names)
                    samples.append({n: s for n, s in st.items()})
                self.sleep(self.a.poll_seconds)
        both_running = any(sum(1 for s in smp.values() if s == "RUNNING") == 2 for smp in samples)
        waiting = any(("RUNNING" in smp.values() and "ACCEPTED" in smp.values()) for smp in samples)
        self.summary["observed_concurrency"] = {
            "yarn_samples": len(samples), "samples_with_job_states": sum(1 for s in samples if s),
            "mr1_and_mr3_running_at_the_same_time": both_running,
            "one_job_waited_in_ACCEPTED_while_other_ran": waiting,
            "note": "releve toutes les %s s ; si les jobs sont tres courts, peu d'echantillons" % self.a.poll_seconds}
        ok = {}
        for job in ("mr1", "mr3"):
            ok[job] = self.record(job, cmds[job], starts[job][1], ends[job][1], rcs[job], starts[job][0], ends[job][0])
        return ok["mr1"], ok["mr3"]

    def plan(self):
        lines = [self.dc("exec", "-T", "namenode", "hdfs", "dfsadmin", "-report"),
                 self.dc("cp", self.jar, f"namenode:{JAR_IN_CONTAINER}"), self.job_cmd("mr1"), self.job_cmd("mr3")]
        order = "dans cet ordre" if self.a.sequential else "soumis ensemble"
        print(f"Plan ({order} pour MR1 et MR3 ; MR2 seulement si MR1 est VALID) :")
        for c in lines:
            print("  ", " ".join(c))
        print("  ", " ".join(self.job_cmd("mr2")))

    def run(self):
        self.precheck_local()
        if self.a.dry_run:
            self.plan()
            return 0
        self.precheck_cluster()
        self.precheck_outputs()
        self.ensure_silver()
        self.copy_jar()
        t_all = time.monotonic()
        if self.a.sequential:
            ok1 = self.run_blocking("mr1")
            ok3 = self.run_blocking("mr3")
        else:
            ok1, ok3 = self.run_simultaneous()
        if ok1:
            ok2 = self.run_blocking("mr2")
        else:
            ok2 = False
            self.summary["steps"].append({"step": "MR2", "status": "SKIPPED",
                                          "reason": "MR1 non valide : MR2 depend de la sortie de MR1"})
        final = "VALID" if (ok1 and ok2 and ok3) else "INVALID"
        self.summary.update({"final_status": final, "total_seconds": round(time.monotonic() - t_all, 1),
                             "finished_utc": utc_now(), "hdfs_outputs": {k: self.paths[k] for k in ("mr1", "mr3", "mr2")}})
        os.makedirs(self.a.summary_dir, exist_ok=True)
        with open(self.summary_path(), "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.summary, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"MR1={'VALID' if ok1 else 'NON VALIDE'} MR3={'VALID' if ok3 else 'NON VALIDE'} "
              f"MR2={'VALID' if ok2 else ('IGNORE' if not ok1 else 'NON VALIDE')} -> {final}")
        print("compte rendu :", self.summary_path())
        return 0 if final == "VALID" else 1


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--silver", required=True, help="nom du dossier sous data/silver, ex. dev2_r00200")
    ap.add_argument("--tag", required=True, help="identifiant du run, ex. run_dev2_002 (jamais reutilise)")
    ap.add_argument("--jar", default=os.path.join("mr", "target", "p05-mr-1.0.0.jar"))
    ap.add_argument("--hdfs-base", default="/p05")
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poll-seconds", type=float, default=2.0)
    ap.add_argument("--summary-dir", default=os.path.join(ROOT, "docs", "pipeline_runs"))
    ap.add_argument("--log-dir", default=os.path.join(ROOT, "logs"))
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        code = Pipeline(DockerRunner(ROOT), a).run()
    except Abort as e:
        print("ABANDON :", e)
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    main()
