#!/usr/bin/env python3
"""Local tests for the RepH v8 Run8 orchestration and analysis scripts."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run8_common as C  # noqa: E402
import pipeline as P  # noqa: E402

REPO = HERE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_scale(dataset, scale=0.5, eps=1e-8):
    return {
        "dataset": dataset, "split": "train", "layer": 2, "feature_index": 2,
        "norm": "avg_pool2d(8) grouped quadrants", "calibration": "merged_q95",
        "eps": eps, "scales": {"2": scale}, "scale": scale,
        "stats": {"global_p95": 1.0 / scale - eps, "pairs": 1024},
        "method": "merged Q95", "protocol": "rep_h_v8_midtar_v1",
    }


def make_dataset_tree(root, names=("LEVIR-CD-256", "SYSU-CD-256")):
    for ds in names:
        base = Path(root) / ds
        for folder in ("A", "B", "label", "list"):
            (base / folder).mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            (base / "list" / f"{split}.txt").write_text("f000.png\n", encoding="utf-8")
        for folder in ("A", "B", "label"):
            (base / folder / "f000.png").write_bytes(b"x")


def make_probe(job, protocol=C.PROTOCOL, f1=None, run_dir=None):
    arm = job["arm"]
    ds = job["dataset"]
    if f1 is None:
        base = {"cg": 0.8000, "cg_mid_e_plain": 0.8020, "cg_mid_h_plain": 0.8040,
                "cg_mid_e_rep": 0.8060, "cg_mid_h_rep": 0.8080, "cg_mid_o_rep": 0.8010}[arm]
        f1 = base + 0.001 * (job["seed"] - 2333)
    tar_variant = "cg" if arm == "cg" else arm
    manifest = {
        "protocol": protocol, "arm": arm, "tar_variant": tar_variant,
        "decoder_variant": "reparam", "reparam_mode": "reparam", "module": "none",
        "seed": job["seed"], "val_only": True, "selection_split": "val",
        "dataset": f"/share_datasets/CD/{ds}", "max_steps_requested": job["steps"],
        "batch_size": 32, "mid_arm": None if arm == "cg" else arm,
        "mid_layer": None if arm == "cg" else 2,
        "mid_scale": None if arm == "cg" else 0.5,
        "precision": {"cudnn_tf32": False, "matmul_tf32": False, "cudnn_benchmark": True},
    }
    probe = {
        "protocol": protocol, "arm": arm, "tar_variant": tar_variant,
        "mid_arm": None if arm == "cg" else arm,
        "mid_layer": None if arm == "cg" else 2,
        "mid_scale": None if arm == "cg" else 0.5,
        "val_only": True, "selection_split": "val", "test_evaluated": False,
        "val_probe": {"F1": f1, "IoU": f1 - 0.1, "OA": 0.98, "Kappa": 0.75,
                      "recall": f1 - 0.01, "precision": f1 + 0.01},
        "deploy_check": {"max_diff": 1e-5, "logit_max_diff": 2e-5,
                         "binary_disagreement": 0, "per_scale_max_diff": [1e-5, 0.0, 0.0, 0.0],
                         "scope": "first_image_native_vs_folded"},
        "best_epoch": 1, "best_selection_f1": f1 + 0.001, "total_params_m": 2.0933,
        "arm_config": {"family": "h", "rep": True, "layer": 2, "scale": 0.5} if arm != "cg" else None,
    }
    out = Path(run_dir) if run_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out / "val_probe_result.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    return manifest, probe


def write_result(root, stage, job, attempt=1, f1=None):
    out, _ = C.attempt_paths(root, stage, job, attempt)
    make_probe(job, f1=f1, run_dir=out)


class Run8ScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        make_dataset_tree(cls.data_root)
        cls.pretrained = cls.tmp / "pretrained.pth"
        cls.pretrained.write_bytes(b"weights")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _runtime_copy(self, name):
        """Copy the staged runtime from upload.py into a temp runtime dir."""
        staging = self.tmp / f"staging_{name}"
        res = subprocess.run(
            [sys.executable, str(HERE / "upload.py"), "--stage-only",
             "--staging-root", str(staging)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        info = json.loads(res.stdout)
        runtime_dir = Path(info["stage_dir"])
        return runtime_dir, info

    def test_jobs_validation(self):
        p1 = json.loads((HERE / "jobs_P1.json").read_text())
        p2 = json.loads((HERE / "jobs_P2.json").read_text())
        self.assertEqual(len(p1), 24)
        self.assertEqual(len(p2), 36)
        self.assertEqual(P.validate_jobs(p1, "P1"), [])
        self.assertEqual(P.validate_jobs(p2, "P2"), [])
        broken = p1[:-1]
        self.assertTrue(P.validate_jobs(broken, "P1"))
        broken = p1 + [dict(p1[0])]
        self.assertTrue(P.validate_jobs(broken, "P1"))
        p1s = json.loads((HERE / "jobs_P1S.json").read_text())
        self.assertEqual(len(p1s), 10)
        self.assertEqual({job["arm"] for job in p1s},
                         {"cg", "cg_mid_e_rep", "cg_mid_h_plain",
                          "cg_mid_h_rep", "cg_mid_o_rep"})
        self.assertEqual({job["seed"] for job in p1s}, {2333})
        self.assertEqual(P.validate_jobs(p1s, "P1S"), [])
        self.assertTrue(P.validate_jobs(p1s[:-1], "P1S"))
        self.assertTrue(P.validate_jobs(p1s + [dict(p1s[0])], "P1S"))

    def test_upload_staging_manifest(self):
        runtime_dir, info = self._runtime_copy("upload")
        self.assertTrue(runtime_dir.name.startswith("v8-midtar-"))
        manifest = json.loads((runtime_dir / "runtime_manifest.json").read_text())
        self.assertEqual(manifest["protocol"], C.PROTOCOL)
        self.assertEqual(manifest["count"], len(manifest["files"]))
        self.assertEqual(manifest["count"], info["file_count"])
        for rel, digest in manifest["files"].items():
            self.assertEqual(sha(runtime_dir / rel), digest, rel)
        script = (runtime_dir / "scripts" / "run_one.sh").read_bytes()
        self.assertTrue(script.startswith(b"#!/bin/bash\n"))
        self.assertNotIn(b"\r", script)
        self.assertIn(b"--protocol", script)
        self.assertIn(b"RESUME", script)
        source = json.loads((runtime_dir / "source_manifest.json").read_text())
        self.assertEqual(source["runtime_manifest_sha256"],
                         sha(runtime_dir / "runtime_manifest.json"))
        self.assertTrue(any(row["runtime_path"] == "scripts/run_one.sh"
                            for row in source["files"]))
        sums = (runtime_dir / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sums), manifest["count"])
        for line in sums:
            digest, rel = line.split("  ", 1)
            self.assertEqual(sha(runtime_dir / rel), digest)
        # determinism: running twice yields the same runtime name
        runtime_dir2, info2 = self._runtime_copy("upload2")
        self.assertEqual(runtime_dir.name, runtime_dir2.name)
        self.assertEqual(info["bundle_sha256"], info2["bundle_sha256"])

    def test_completion_rules_and_missing_reporting(self):
        root = self.tmp / "root_rules"
        job = {"dataset": "LEVIR-CD-256", "arm": "cg_mid_h_rep", "seed": 2333, "steps": 8000}
        write_result(root, "P1", job)
        resolved = C.resolve_completed_attempt(root, "P1", job)
        self.assertIsNotNone(resolved)
        # wrong protocol must not count
        job2 = dict(job, seed=2334)
        out2, _ = C.attempt_paths(root, "P1", job2, 1)
        manifest, probe = make_probe(job2)
        manifest["protocol"] = "other_protocol"
        out2.mkdir(parents=True, exist_ok=True)
        (out2 / "run_manifest.json").write_text(json.dumps(manifest))
        (out2 / "val_probe_result.json").write_text(json.dumps(probe))
        self.assertIsNone(C.resolve_completed_attempt(root, "P1", job2))
        ok, reason, _, _ = C.validate_completion(job, out2)
        self.assertFalse(ok)
        self.assertIn("protocol", reason)
        # deploy diff above policy rejected
        job3 = dict(job, seed=2335)
        out3, _ = C.attempt_paths(root, "P1", job3, 1)
        manifest, probe = make_probe(job3)
        probe["deploy_check"]["max_diff"] = 5e-4
        out3.mkdir(parents=True, exist_ok=True)
        (out3 / "run_manifest.json").write_text(json.dumps(manifest))
        (out3 / "val_probe_result.json").write_text(json.dumps(probe))
        self.assertIsNone(C.resolve_completed_attempt(root, "P1", job3))

    def test_collect_table_plot_partial_and_full(self):
        root = self.tmp / "root_collect"
        jobs1 = json.loads((HERE / "jobs_P1.json").read_text())
        for job in jobs1:
            write_result(root, "P1", job)
        out = self.tmp / "out1"
        res = subprocess.run([sys.executable, str(HERE / "collect_p1.py"), "--root", str(root),
                              "--jobs", str(HERE / "jobs_P1.json"),
                              "--out", str(out / "p1_summary.csv"),
                              "--out-means", str(out / "p1_means.csv")],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        rows = read_csv(out / "p1_summary.csv")
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        means = read_csv(out / "p1_means.csv")
        hrep = next(r for r in means if r["arm"] == "cg_mid_h_rep"
                    and r["dataset"] == "LEVIR-CD-256")
        self.assertEqual(hrep["seeds_valid"], "2333;2334")
        self.assertEqual(hrep["delta_pp_vs_cg_n"], "2")
        self.assertIn("2333:", hrep["per_seed_delta_cg"])
        self.assertEqual(hrep["delta_pp_vs_o_rep_n"], "2")
        # make_table keeps seed dimension and paired columns
        res = subprocess.run([sys.executable, str(HERE / "make_table.py"),
                              "--csv", str(out / "p1_summary.csv"),
                              "--means", str(out / "p1_means.csv")],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("2333:", res.stdout)
        self.assertIn("Δ vs H-O-Rep", res.stdout)
        # plots write the two files
        res = subprocess.run([sys.executable, str(HERE / "plot_p1.py"),
                              "--csv", str(out / "p1_summary.csv"),
                              "--out", str(out / "figures")],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((out / "figures" / "p1_val_f1.png").is_file())
        self.assertTrue((out / "figures" / "p1_deploy.png").is_file())
        # now make one job missing -> collectors/table/plot fail loudly
        victim = jobs1[0]
        out_dir, _ = C.attempt_paths(root, "P1", victim, 1)
        shutil.rmtree(out_dir)
        res = subprocess.run([sys.executable, str(HERE / "collect_p1.py"), "--root", str(root),
                              "--jobs", str(HERE / "jobs_P1.json"),
                              "--out", str(out / "p1_summary_missing.csv"),
                              "--out-means", str(out / "p1_means_missing.csv")],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("MISSING", res.stdout)
        res2 = subprocess.run([sys.executable, str(HERE / "collect_p1.py"), "--root", str(root),
                               "--jobs", str(HERE / "jobs_P1.json"), "--allow-missing",
                               "--out", str(out / "p1_summary_missing.csv"),
                               "--out-means", str(out / "p1_means_missing.csv")],
                              capture_output=True, text=True)
        self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
        rows = read_csv(out / "p1_summary_missing.csv")
        self.assertEqual(sum(1 for r in rows if r["status"] == "missing"), 1)
        res3 = subprocess.run([sys.executable, str(HERE / "make_table.py"),
                               "--csv", str(out / "p1_summary_missing.csv"),
                               "--means", str(out / "p1_means_missing.csv")],
                              capture_output=True, text=True)
        self.assertEqual(res3.returncode, 2)
        self.assertIn("MISSING", res3.stderr)

    def test_collect_p2_and_plot(self):
        root = self.tmp / "root_p2"
        jobs = json.loads((HERE / "jobs_P2.json").read_text())
        for job in jobs:
            write_result(root, "P2", job)
        out = self.tmp / "out2"
        res = subprocess.run([sys.executable, str(HERE / "collect_p2.py"), "--root", str(root),
                              "--jobs", str(HERE / "jobs_P2.json"),
                              "--out", str(out / "p2_summary.csv"),
                              "--out-means", str(out / "p2_means.csv")],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        means = read_csv(out / "p2_means.csv")
        self.assertEqual(len(means), 12)
        hrep = next(r for r in means if r["arm"] == "cg_mid_h_rep"
                    and r["dataset"] == "SYSU-CD-256")
        self.assertEqual(hrep["delta_pp_vs_cg_n"], "3")
        self.assertEqual(hrep["delta_pp_vs_h_plain_n"], "3")
        self.assertEqual(len(hrep["per_seed_delta_cg"].split(";")), 3)
        res = subprocess.run([sys.executable, str(HERE / "plot_p2.py"),
                              "--csv", str(out / "p2_summary.csv"),
                              "--out", str(out / "figures")],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((out / "figures" / "p2_val_f1.png").is_file())
        self.assertTrue((out / "figures" / "p2_paired_deltas.png").is_file())

    def test_pipeline_preflight_and_finalize(self):
        root = self.tmp / "root_pipe"
        runtime_dir, _ = self._runtime_copy("pipe")
        for ds in ("LEVIR-CD-256", "SYSU-CD-256"):
            (root / "scales").mkdir(parents=True, exist_ok=True)
            (root / "scales" / f"{ds}.json").write_text(json.dumps(make_scale(ds)))
        common = ["--root", str(root), "--stage", "P1",
                  "--jobs", str(HERE / "jobs_P1.json"),
                  "--runtime-dir", str(runtime_dir),
                  "--python", sys.executable, "--pretrained", str(self.pretrained),
                  "--data-root", str(self.data_root), "--slots", "1",
                  "--require-cuda", "0", "--poll", "0.01"]
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py"), "--check-only"] + common,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        # bad scale file rejected
        bad_root = self.tmp / "root_pipe_bad"
        shutil.copytree(root, bad_root)
        bad_scale = make_scale("LEVIR-CD-256")
        bad_scale["calibration"] = "per_group"
        (bad_root / "scales" / "LEVIR-CD-256.json").write_text(json.dumps(bad_scale))
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py"), "--check-only",
                              "--root", str(bad_root), "--stage", "P1",
                              "--jobs", str(HERE / "jobs_P1.json"),
                              "--runtime-dir", str(runtime_dir),
                              "--python", sys.executable, "--pretrained", str(self.pretrained),
                              "--data-root", str(self.data_root), "--slots", "1",
                              "--require-cuda", "0"], capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("calibration", res.stdout + res.stderr)
        # slots=2 without gpu_measurement.json rejected
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py"), "--check-only"]
                             + common[:-4] + ["--slots", "2"],
                             capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("gpu_measurement.json", res.stdout + res.stderr)
        # all jobs completed -> pipeline finalizes with exit 0 and marker
        jobs = json.loads((HERE / "jobs_P1.json").read_text())
        for job in jobs:
            write_result(root, "P1", job)
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py")] + common,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertTrue((root / "P1_DONE").is_file())
        self.assertFalse((root / "P1_FAILED").is_file())
        status = json.loads((root / "pipeline_P1_status.json").read_text())
        self.assertEqual(status["status"], "passed")
        self.assertEqual(len(status["completed"]), 24)
        # missing job -> non-zero and P1_FAILED
        victim = jobs[1]
        shutil.rmtree(C.attempt_paths(root, "P1", victim, 1)[0])
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py")] + common
                             + ["--max-launches", "0"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertTrue((root / "P1_FAILED").is_file())
        self.assertFalse((root / "P1_DONE").is_file())
        status = json.loads((root / "pipeline_P1_status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertIsInstance(status["failed"], dict)
        self.assertIn(C.job_key(victim), status["failed"])

    def test_pipeline_fake_runner_resume_and_retry(self):
        """End-to-end scheduling with a fake run_one.sh inside a temp runtime."""
        if shutil.which("bash") is None:
            self.skipTest("bash not available")
        root = self.tmp / "root_fake"
        runtime_dir = self.tmp / "fake_runtime"
        (runtime_dir / "Code").mkdir(parents=True, exist_ok=True)
        (runtime_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (runtime_dir / "Code" / "train_CASA.py").write_text("# fake\n", encoding="utf-8")
        (runtime_dir / "scripts" / "pipeline.py").write_text("# fake\n", encoding="utf-8")
        (runtime_dir / "scripts" / "run8_common.py").write_text("# fake\n", encoding="utf-8")
        fake = r'''#!/bin/bash
set -euo pipefail
ROOT=$ROOT; STAGE=$STAGE; ATTEMPT=$ATTEMPT; RESUME=$RESUME
ARM=$1; DS=$2; GPU=$3; STEPS=$4; SEED=$5
OUT=$ROOT/outputs/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/$ATTEMPT
CKPT=$ROOT/checkpoints/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/$ATTEMPT
mkdir -p "$OUT" "$CKPT"
if [[ "$DS" == "SYSU-CD-256" && "$ARM" == "cg_mid_o_rep" && "$SEED" == "2334" ]]; then
  if [[ "$ATTEMPT" == "attempt01" ]]; then
    echo "crash" >&2
    exit 7
  fi
fi
if [[ "$RESUME" == "1" && -f "$ROOT/fail_resume_once" ]]; then
  rm -f "$ROOT/fail_resume_once"
  echo "resume boom" >&2
  exit 9
fi
python - "$OUT" "$ARM" "$DS" "$SEED" "$STEPS" "$STAGE" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); arm, ds, seed, steps, stage = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
protocol = "rep_h_v8_midtar_v1"
tar = "cg" if arm == "cg" else arm
manifest = {"protocol": protocol, "arm": arm, "tar_variant": tar, "decoder_variant": "reparam",
            "reparam_mode": "reparam", "module": "none", "seed": seed, "val_only": True,
            "selection_split": "val", "dataset": "/share_datasets/CD/" + ds,
            "max_steps_requested": steps, "batch_size": 32,
            "mid_arm": None if arm == "cg" else arm, "mid_layer": None if arm == "cg" else 2,
            "mid_scale": None if arm == "cg" else 0.5}
probe = {"protocol": protocol, "arm": arm, "tar_variant": tar,
         "mid_arm": None if arm == "cg" else arm, "mid_layer": None if arm == "cg" else 2,
         "mid_scale": None if arm == "cg" else 0.5, "val_only": True,
         "selection_split": "val", "test_evaluated": False,
         "val_probe": {"F1": 0.8, "IoU": 0.7, "OA": 0.98, "Kappa": 0.75, "recall": 0.78, "precision": 0.82},
         "deploy_check": {"max_diff": 1e-5}, "best_epoch": 1, "total_params_m": 2.0}
(out / "run_manifest.json").write_text(json.dumps(manifest))
(out / "val_probe_result.json").write_text(json.dumps(probe))
PY
'''
        script = runtime_dir / "scripts" / "run_one.sh"
        script.write_text(fake, encoding="utf-8", newline="\n")
        script.chmod(0o755)
        files = {"Code/train_CASA.py": sha(runtime_dir / "Code" / "train_CASA.py"),
                 "scripts/pipeline.py": sha(runtime_dir / "scripts" / "pipeline.py"),
                 "scripts/run8_common.py": sha(runtime_dir / "scripts" / "run8_common.py"),
                 "scripts/run_one.sh": sha(script)}
        manifest = {"protocol": C.PROTOCOL, "runtime_name": "fake", "files": files,
                    "count": len(files)}
        (runtime_dir / "runtime_manifest.json").write_text(json.dumps(manifest))
        for ds in ("LEVIR-CD-256", "SYSU-CD-256"):
            (root / "scales").mkdir(parents=True, exist_ok=True)
            (root / "scales" / f"{ds}.json").write_text(json.dumps(make_scale(ds)))
        # tiny 2-job list
        jobs = [{"dataset": "LEVIR-CD-256", "arm": "cg", "seed": 2333, "steps": 8000},
                {"dataset": "SYSU-CD-256", "arm": "cg_mid_o_rep", "seed": 2334, "steps": 8000}]
        # pipeline validates exact P1 inventory, so use a custom stage name? It rejects.
        # Instead craft full P1 jobs but point all fake data: use real jobs with fake runner.
        jobs = json.loads((HERE / "jobs_P1.json").read_text())
        args = ["--root", str(root), "--stage", "P1",
                "--jobs", str(HERE / "jobs_P1.json"),
                "--runtime-dir", str(runtime_dir),
                "--python", sys.executable, "--pretrained", str(self.pretrained),
                "--data-root", str(self.data_root), "--slots", "2",
                "--require-cuda", "0", "--poll", "0.01"]
        (root / "gpu_measurement.json").write_text(json.dumps({
            "protocol": C.PROTOCOL, "arm": "cg_mid_h_rep", "batch_size": 32,
            "sec_per_step": 0.5, "peak_allocated_mib": 4096}))
        # check preflight with fake runtime passes (slots=2 + measurement)
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py"), "--check-only"] + args,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        # simulate partial prior attempt with last.pth + manifest to resume, plus resume failure once
        resume_job = jobs[0]
        out, ckpt = C.attempt_paths(root, "P1", resume_job, 1)
        make_probe(resume_job, run_dir=out)
        (out / "val_probe_result.json").unlink()
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "last.pth").write_bytes(b"weights")
        (root / "fail_resume_once").write_text("1")
        res = subprocess.run([sys.executable, str(HERE / "pipeline.py")] + args,
                             capture_output=True, text=True, timeout=180)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        status = json.loads((root / "pipeline_P1_status.json").read_text())
        self.assertEqual(status["status"], "passed")
        self.assertEqual(len(status["completed"]), 24)
        self.assertEqual(status["failed"], {})
        # job that crashed on attempt01 retried as attempt02
        victim = {"dataset": "SYSU-CD-256", "arm": "cg_mid_o_rep", "seed": 2334, "steps": 8000}
        self.assertTrue(C.attempt_paths(root, "P1", victim, 2)[0].joinpath(
            "val_probe_result.json").is_file())
        self.assertGreaterEqual(int(status["launches"][C.job_key(victim)]), 2)


if __name__ == "__main__":
    unittest.main()
