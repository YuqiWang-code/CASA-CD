#!/usr/bin/env python3
"""RepH Run8 pipeline: preflight checks, resumable launch/poll, correct exits.

Failures are tracked in a dict keyed by `dataset|arm|sseed|steps`; a completed
job clears its failure entry and an unfinished stage exits non-zero.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run8_common as C  # noqa: E402


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_bash():
    """Locate a usable bash. On Windows prefer Git Bash (avoid the WSL stub)."""
    override = os.environ.get("REPH_BASH", "").strip()
    if override:
        return override if Path(override).is_file() else None
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Git" / "bin" / "bash.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "usr" / "bin" / "bash.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        found = shutil.which("bash")
        if found and "system32" not in found.lower():
            return found
        return None
    return shutil.which("bash")


def is_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class ExternalProc:
    """A training process adopted from a previous pipeline invocation."""

    def __init__(self, pid):
        self.pid = int(pid)

    def poll(self):
        return None if is_alive(self.pid) else 0

    def wait(self):
        while self.poll() is None:
            time.sleep(1.0)
        return 0


class Config:
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    env = os.environ
    parser.add_argument("--root", default=env.get("REPH_ROOT", C.DEFAULT_ROOT))
    parser.add_argument("--stage", default=env.get("STAGE", "P1"))
    parser.add_argument("--gpu", default=env.get("GPU", "0"))
    parser.add_argument("--slots", type=int, default=int(env.get("SLOTS", "2")))
    parser.add_argument("--poll", type=float, default=float(env.get("POLL", "20")))
    parser.add_argument("--protocol", default=env.get("PROTOCOL", C.PROTOCOL))
    parser.add_argument("--jobs", default=env.get("JOBS", ""))
    parser.add_argument("--python", dest="python_bin",
                        default=env.get("PY", C.DEFAULT_PYTHON))
    parser.add_argument("--pretrained", default=env.get("PRETRAINED", C.DEFAULT_PRETRAINED))
    parser.add_argument("--data-root", default=env.get("DATA_ROOT", C.DEFAULT_DATA_ROOT))
    parser.add_argument("--max-launches", type=int,
                        default=int(env.get("MAX_LAUNCHES", "2")))
    parser.add_argument("--runtime-dir", default=env.get("RUNTIME_DIR", ""),
                        help="override runtime dir containing Code/ and runtime_manifest.json")
    parser.add_argument("--require-cuda", default=env.get("REPH_REQUIRE_CUDA", "1"),
                        help="'1' requires torch.cuda.is_available() in preflight")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args(argv)


def build_config(args):
    cfg = Config()
    cfg.root = Path(args.root)
    cfg.stage = args.stage
    cfg.gpu = str(args.gpu)
    cfg.slots = args.slots
    cfg.poll = args.poll
    cfg.protocol = args.protocol
    cfg.jobs_path = Path(args.jobs) if args.jobs else HERE / f"jobs_{args.stage}.json"
    cfg.python_bin = args.python_bin
    cfg.pretrained = Path(args.pretrained)
    cfg.data_root = Path(args.data_root)
    cfg.max_launches = args.max_launches
    cfg.require_cuda = str(args.require_cuda).lower() not in ("0", "false", "no", "")
    cfg.check_only = args.check_only
    if args.runtime_dir:
        runtime_dir = Path(args.runtime_dir)
    else:
        current = C.read_json(cfg.root / "runtime_current.json")
        if isinstance(current, dict) and current.get("runtime_dir"):
            runtime_dir = cfg.root / current["runtime_dir"]
        else:
            runtime_dir = cfg.root / "runtime" / "v8-midtar"
    cfg.runtime_dir = runtime_dir
    cfg.code_dir = runtime_dir / "Code"
    cfg.manifest_path = runtime_dir / "runtime_manifest.json"
    cfg.status_path = cfg.root / f"pipeline_{cfg.stage}_status.json"
    cfg.placement_path = cfg.root / f"placement_{cfg.stage}.json"
    cfg.lock_path = cfg.root / "pipeline.pid"
    return cfg


def load_jobs(cfg):
    data = C.read_json(cfg.jobs_path)
    if not isinstance(data, list):
        raise ValueError(f"jobs file is missing or not a JSON list: {cfg.jobs_path}")
    for index, job in enumerate(data):
        if not isinstance(job, dict):
            raise ValueError(f"job #{index} is not an object")
        for field in ("dataset", "arm", "seed", "steps"):
            if field not in job:
                raise ValueError(f"job #{index} lacks field {field!r}: {job}")
    return data


def validate_jobs(jobs, stage):
    spec = C.STAGE_SPECS.get(stage)
    if spec is None:
        return [f"unknown stage {stage!r}; expected one of {sorted(C.STAGE_SPECS)}"]
    keys = [C.job_key(job) for job in jobs]
    errors = []
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        errors.append(f"duplicate jobs: {duplicates}")
    arms = spec.get("arms", C.ARMS)
    expected = {f"{ds}|{arm}|s{seed}|{spec['steps']}"
                for ds in C.DATASETS for arm in arms for seed in spec["seeds"]}
    actual = set(keys)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"jobs missing {len(missing)} expected entries: {missing[:8]}")
    if extra:
        errors.append(f"jobs contain {len(extra)} unexpected entries: {extra[:8]}")
    if len(jobs) != spec["count"]:
        errors.append(f"jobs count {len(jobs)} != expected {spec['count']} for {stage}")
    return errors


def check_runtime(cfg, errors, checks):
    if not cfg.code_dir.is_dir():
        errors.append(f"runtime code dir missing: {cfg.code_dir}")
        return
    manifest = C.read_json(cfg.manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        errors.append(f"runtime manifest missing/unreadable: {cfg.manifest_path}")
        return
    if manifest.get("protocol") != cfg.protocol:
        errors.append(f"runtime protocol {manifest.get('protocol')!r} != {cfg.protocol!r}")
    files = manifest["files"]
    for required in ("Code/train_CASA.py", "scripts/run_one.sh", "scripts/pipeline.py"):
        if required not in files:
            errors.append(f"runtime manifest lacks {required}")
    bad = []
    for rel, digest in sorted(files.items()):
        path = cfg.runtime_dir / rel
        if not path.is_file():
            bad.append(f"missing {rel}")
            continue
        if sha256_file(path) != digest:
            bad.append(f"hash mismatch {rel}")
    if bad:
        errors.append("runtime does not match runtime_manifest.json: " + "; ".join(bad[:6]))
    else:
        checks.append(f"runtime {cfg.runtime_dir.name}: {len(files)} files verified")
    script = cfg.runtime_dir / "scripts" / "run_one.sh"
    if not script.is_file():
        script = HERE / "run_one.sh"
    if script.is_file():
        raw = script.read_bytes()
        checks.append(f"run_one.sh path={script}")
        if b"\r" in raw:
            errors.append(f"run_one.sh contains CR bytes: {script}")
        if not raw.startswith(b"#!/bin/bash\n"):
            errors.append(f"run_one.sh first line must be #!/bin/bash with LF: {script}")
        bash = find_bash()
        if bash is None:
            if os.name != "nt":
                errors.append("bash not found for bash -n check")
            else:
                checks.append("bash -n skipped (no usable bash on Windows)")
        else:
            target = script.as_posix() if os.name == "nt" else str(script)
            proc = subprocess.run([bash, "-n", target], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                errors.append(f"run_one.sh failed bash -n: {proc.stderr.strip()[:300]}")
            else:
                checks.append("run_one.sh bash -n ok")
            if os.name != "nt" and not os.access(script, os.X_OK):
                errors.append(f"run_one.sh is not executable: {script}")
    else:
        errors.append(f"run_one.sh missing under {cfg.runtime_dir / 'scripts'}")
    source_manifest = C.read_json(cfg.runtime_dir / "source_manifest.json")
    if isinstance(source_manifest, dict) and source_manifest.get("runtime_manifest_sha256"):
        if sha256_file(cfg.manifest_path) != source_manifest["runtime_manifest_sha256"]:
            errors.append("runtime_manifest.json hash differs from source_manifest record")
        if source_manifest.get("runtime_name") not in (None, cfg.runtime_dir.name):
            errors.append(f"source_manifest runtime_name {source_manifest.get('runtime_name')!r} "
                          f"!= runtime dir {cfg.runtime_dir.name!r}")


def check_python(cfg, errors, checks):
    code = ("import json, sys, torch; "
            "print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, "
            "'cuda': bool(torch.cuda.is_available())}))")
    try:
        proc = subprocess.run([cfg.python_bin, "-c", code], capture_output=True, text=True,
                              timeout=180)
    except FileNotFoundError:
        errors.append(f"python interpreter not found: {cfg.python_bin}")
        return
    except subprocess.TimeoutExpired:
        errors.append(f"python interpreter timed out: {cfg.python_bin}")
        return
    if proc.returncode != 0:
        errors.append(f"python interpreter check failed: {proc.stderr.strip()[-400:]}")
        return
    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        errors.append(f"python interpreter returned unparsable output: {proc.stdout[-300:]}")
        return
    checks.append(f"python {info.get('python')} torch {info.get('torch')} cuda={info.get('cuda')}")
    if cfg.require_cuda and not info.get("cuda"):
        errors.append("CUDA is not available in the selected interpreter")


def check_paths(cfg, datasets, errors, checks):
    if not cfg.pretrained.is_file() or cfg.pretrained.stat().st_size == 0:
        errors.append(f"pretrained encoder missing/empty: {cfg.pretrained}")
    else:
        checks.append(f"pretrained {cfg.pretrained}")
    for ds in datasets:
        root = cfg.data_root / ds
        for name in ("A", "B", "label", "list"):
            if not (root / name).is_dir():
                errors.append(f"dataset dir missing: {root / name}")
        for split in ("train", "val", "test"):
            list_path = root / "list" / f"{split}.txt"
            if not list_path.is_file():
                errors.append(f"dataset list missing: {list_path}")
                continue
            names = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.startswith("#")]
            if not names:
                errors.append(f"dataset list empty: {list_path}")
                continue
            missing = []
            for sample in (names[0], names[-1]):
                for folder in ("A", "B", "label"):
                    if not (root / folder / sample).is_file():
                        missing.append(str(root / folder / sample))
            if missing:
                errors.append(f"dataset list entries not found: {missing[:4]}")
        checks.append(f"dataset {ds} present")


def validate_scale_file(path, dataset_name, eps_tol=1e-6):
    payload = C.read_json(path)
    if not isinstance(payload, dict):
        return [f"scale file missing/unreadable: {path}"]
    required = ("dataset", "split", "layer", "feature_index", "norm", "calibration",
                "eps", "scales", "stats")
    errs = [f"scale file lacks {key}" for key in required if key not in payload]
    if errs:
        return errs
    if payload.get("dataset") != dataset_name:
        errs.append(f"scale dataset {payload.get('dataset')!r} != {dataset_name!r}")
    if payload.get("split") != "train":
        errs.append(f"scale split {payload.get('split')!r} != 'train'")
    if payload.get("layer") != 2 or isinstance(payload.get("layer"), bool):
        errs.append(f"scale layer {payload.get('layer')!r} != 2")
    if payload.get("feature_index") != 2 or isinstance(payload.get("feature_index"), bool):
        errs.append(f"scale feature_index {payload.get('feature_index')!r} != 2")
    if "avg_pool2d" not in str(payload.get("norm", "")):
        errs.append(f"scale norm {payload.get('norm')!r} lacks avg_pool2d")
    if payload.get("calibration") != "merged_q95":
        errs.append(f"scale calibration {payload.get('calibration')!r} != 'merged_q95'")
    scales = payload.get("scales")
    if not isinstance(scales, dict) or "2" not in scales:
        errs.append("scale payload lacks scales['2']")
    else:
        try:
            scale = float(scales["2"])
            if not math.isfinite(scale) or scale <= 0:
                errs.append(f"invalid scale value {scales['2']!r}")
        except (TypeError, ValueError):
            errs.append(f"non-numeric scale value {scales['2']!r}")
            scale = None
        eps = payload.get("eps")
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            errs.append(f"invalid eps {eps!r}")
        stats = payload.get("stats")
        q95 = stats.get("global_p95") if isinstance(stats, dict) else None
        if not isinstance(q95, (int, float)) or not math.isfinite(q95) or q95 < 0:
            errs.append(f"invalid stats.global_p95 {q95!r}")
        elif scale is not None and isinstance(eps, (int, float)):
            implied = 1.0 / (float(q95) + float(eps))
            if abs(implied - scale) > eps_tol * max(1.0, abs(scale)):
                errs.append(f"scale {scale} inconsistent with 1/(global_p95+eps)={implied}")
    if "scale" in payload and isinstance(scales, dict) and "2" in scales:
        try:
            if abs(float(payload["scale"]) - float(scales["2"])) > 1e-9 * max(1.0, abs(float(scales["2"]))):
                errs.append("scale top-level value differs from scales['2']")
        except (TypeError, ValueError):
            errs.append("scale top-level value is not numeric")
    return errs


def check_scales(cfg, datasets, errors, checks):
    for ds in datasets:
        path = cfg.root / "scales" / f"{ds}.json"
        if not path.is_file():
            errors.append(f"scale file missing: {path} (run calibrate_midtar.py for {ds})")
            continue
        errs = validate_scale_file(path, ds)
        if errs:
            errors.extend(f"{ds} scale: {e}" for e in errs)
        else:
            checks.append(f"scale {path} valid (merged_q95)")

    # If a scale file exists for an unexpected dataset name it is suspicious.
    scale_dir = cfg.root / "scales"
    if scale_dir.is_dir():
        extra = sorted(p.name for p in scale_dir.glob("*.json")
                       if p.stem not in C.DATASETS)
        if extra:
            checks.append(f"warning: extra scale files present (ignored): {extra}")


def check_gpu_measurement(cfg, errors, checks):
    if cfg.slots <= 1:
        return
    path = cfg.root / "gpu_measurement.json"
    data = C.read_json(path)
    message = (
        f"SLOTS={cfg.slots} needs a measured concurrency plan: run first\n"
        f"  cd {cfg.code_dir} && CUDA_VISIBLE_DEVICES={cfg.gpu} {cfg.python_bin} "
        f"{cfg.code_dir.parent / 'scripts' / 'measure_gpu.py'} "
        f"--code {cfg.code_dir} --pretrained {cfg.pretrained} --out {path}\n"
        "then re-run preflight; start with SLOTS=1 if unmeasured."
    )
    if not isinstance(data, dict):
        errors.append(f"gpu_measurement.json missing/invalid ({path}). {message}")
        return
    problems = []
    if data.get("protocol") != cfg.protocol:
        problems.append(f"protocol {data.get('protocol')!r}")
    if data.get("batch_size") != 32:
        problems.append(f"batch_size {data.get('batch_size')!r}")
    if data.get("arm") not in C.MID_ARMS:
        problems.append(f"arm {data.get('arm')!r}")
    for key in ("sec_per_step", "peak_allocated_mib"):
        value = data.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            problems.append(f"{key}={value!r}")
    if problems:
        errors.append(f"gpu_measurement.json invalid ({'; '.join(problems)}). {message}")
    else:
        checks.append(
            f"gpu measurement arm={data['arm']} sec/step={data['sec_per_step']:.3f} "
            f"peak={data['peak_allocated_mib']:.0f}MiB")


def acquire_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
            return
        except FileExistsError:
            raw = path.read_text(encoding="utf-8").strip() if path.exists() else ""
            try:
                pid = int(raw)
            except ValueError:
                pid = None
            if pid is not None and is_alive(pid) and pid != os.getpid():
                raise SystemExit(f"another pipeline is still running (pid {pid}, lock {path})")
            try:
                path.unlink()
            except OSError:
                pass
    raise SystemExit(f"could not acquire lock {path}")


def release_lock(path):
    try:
        if path.exists() and path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            path.unlink()
    except OSError:
        pass


def preflight(cfg):
    errors = []
    checks = []
    try:
        jobs = load_jobs(cfg)
    except ValueError as exc:
        errors.append(str(exc))
        jobs = []
    if jobs:
        errors.extend(validate_jobs(jobs, cfg.stage))
        checks.append(f"jobs {cfg.jobs_path}: {len(jobs)} entries")
    check_runtime(cfg, errors, checks)
    check_python(cfg, errors, checks)
    datasets = sorted({job["dataset"] for job in jobs}) if jobs else []
    check_paths(cfg, datasets, errors, checks)
    check_scales(cfg, datasets, errors, checks)
    check_gpu_measurement(cfg, errors, checks)
    try:
        cfg.root.mkdir(parents=True, exist_ok=True)
        probe = cfg.root / f".preflight_write_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        checks.append(f"root writable: {cfg.root}")
    except OSError as exc:
        errors.append(f"root is not writable: {cfg.root}: {exc}")
    return errors, checks, jobs


def load_state(cfg):
    data = C.read_json(cfg.status_path)
    if not isinstance(data, dict):
        data = {}
    failed = data.get("failed")
    if isinstance(failed, list):  # migrate old list-of-dict failures
        converted = {}
        for item in failed:
            if isinstance(item, dict) and isinstance(item.get("job"), dict):
                converted[C.job_key(item["job"])] = item
        failed = converted
    if not isinstance(failed, dict):
        failed = {}
    completed = data.get("completed")
    if not isinstance(completed, list):
        completed = []
    active = data.get("active")
    if not isinstance(active, dict):
        active = {}
    resume_failed = data.get("resume_failed")
    if not isinstance(resume_failed, list):
        resume_failed = []
    launches = data.get("launches")
    if not isinstance(launches, dict):
        launches = {}
    return {
        "status": data.get("status", "new"),
        "protocol": cfg.protocol,
        "stage": cfg.stage,
        "updated_at": now_iso(),
        "jobs_file": str(cfg.jobs_path),
        "completed": sorted(set(completed)),
        "failed": failed,
        "active": active,
        "resume_failed": resume_failed,
        "launches": launches,
    }


def save_state(cfg, state):
    state["updated_at"] = now_iso()
    tmp = cfg.status_path.with_suffix(cfg.status_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, cfg.status_path)


def log_path(cfg, job, attempt):
    name = (f"{job['dataset']}__{job['arm']}__s{job['seed']}__"
            f"steps{job['steps']}__{C.attempt_name(attempt)}.log")
    path = cfg.root / "logs" / cfg.stage / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def launch_job(cfg, state, job, jobs_map):
    key = C.job_key(job)
    excluded = set()
    prefix = key + "@"
    for item in state["resume_failed"]:
        if item.startswith(prefix):
            try:
                excluded.add(int(item.rsplit("@", 1)[1]))
            except ValueError:
                pass
    candidate = C.resume_candidate(cfg.root, cfg.stage, job, excluded, cfg.protocol)
    if candidate:
        attempt = candidate["attempt"]
        out_dir = candidate["out_dir"]
        ckpt_dir = candidate["ckpt_dir"]
        resume = True
    else:
        attempt = C.next_attempt_number(cfg.root, cfg.stage, job)
        out_dir, ckpt_dir = C.attempt_paths(cfg.root, cfg.stage, job, attempt)
        resume = False
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = log_path(cfg, job, attempt)
    env = os.environ.copy()
    env.update({
        "ROOT": str(cfg.root),
        "STAGE": cfg.stage,
        "RUNTIME": str(cfg.code_dir),
        "PROTOCOL": cfg.protocol,
        "PY": cfg.python_bin,
        "PRETRAINED": str(cfg.pretrained),
        "DATA_ROOT": str(cfg.data_root),
        "ATTEMPT": C.attempt_name(attempt),
        "RESUME": "1" if resume else "0",
        "CUDA_VISIBLE_DEVICES": cfg.gpu,
    })
    script = cfg.runtime_dir / "scripts" / "run_one.sh"
    if not script.is_file():
        script = HERE / "run_one.sh"
    cmd = [str(script), job["arm"], job["dataset"], str(cfg.gpu),
           str(job["steps"]), str(job["seed"])]
    if os.name == "nt":
        bash = find_bash()
        if bash is None:
            raise RuntimeError("bash not found on Windows host")
        cmd = [bash, script.as_posix()] + cmd[1:]
    handle = open(log, "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env,
                            cwd=str(cfg.root))
    launch_record = {
        "key": key, "attempt": attempt, "resume": resume,
        "out_dir": str(out_dir), "ckpt_dir": str(ckpt_dir),
        "log": str(log), "pid": proc.pid, "started_at": now_iso(),
    }
    state["launches"][key] = int(state["launches"].get(key, 0)) + 1
    print(f"[launch] {key} attempt{attempt:02d} resume={resume} pid={proc.pid}", flush=True)
    return proc, launch_record, handle


def adopt_active(cfg, state, jobs_map):
    running = {}
    for pid_str in list(state["active"].keys()):
        meta = state["active"].get(pid_str)
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if not isinstance(meta, dict):
            meta = {}
        key = meta.get("key")
        job = jobs_map.get(key)
        if job is None:
            print(f"[adopt-drop] pid={pid} unknown job {key}", flush=True)
            continue
        if not is_alive(pid):
            print(f"[stale] pid={pid} {key} is no longer alive; not adopted", flush=True)
            continue
        attempt = meta.get("attempt")
        if not isinstance(attempt, int):
            attempt = 1
        out_dir, ckpt_dir = C.attempt_paths(cfg.root, cfg.stage, job, attempt)
        log = meta.get("log") or str(log_path(cfg, job, attempt))
        proc = ExternalProc(pid)
        running[pid] = {
            "job": job, "key": key, "attempt": attempt,
            "resume": bool(meta.get("resume", False)),
            "out_dir": str(out_dir), "ckpt_dir": str(ckpt_dir),
            "log": log, "pid": pid, "proc": proc, "adopted": True,
        }
        state["launches"][key] = max(int(state["launches"].get(key, 0)), 1)
        print(f"[adopt] pid={pid} {key} attempt{attempt:02d}", flush=True)
    return running


def sync_state_from_disk(cfg, state, jobs):
    completed = []
    for job in jobs:
        key = C.job_key(job)
        if C.resolve_completed_attempt(cfg.root, cfg.stage, job, cfg.protocol):
            completed.append(key)
            state["failed"].pop(key, None)
    state["completed"] = sorted(set(completed))


def update_markers(cfg, ok, missing):
    done = cfg.root / f"{cfg.stage}_DONE"
    failed = cfg.root / f"{cfg.stage}_FAILED"
    if ok:
        if failed.exists():
            failed.unlink()
        done.write_text(json.dumps({"stage": cfg.stage, "at": now_iso(), "status": "passed"}) + "\n",
                        encoding="utf-8")
    else:
        if done.exists():
            done.unlink()
        failed.write_text(json.dumps({"stage": cfg.stage, "at": now_iso(),
                                      "status": "failed", "missing": missing}, indent=2) + "\n",
                          encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    cfg = build_config(args)
    if not cfg.check_only:
        acquire_lock(cfg.lock_path)
    try:
        errors, checks, jobs = preflight(cfg)
        report = {"ok": not errors, "stage": cfg.stage, "protocol": cfg.protocol,
                  "root": str(cfg.root), "jobs": len(jobs),
                  "checks": checks, "errors": errors}
        if errors:
            print("[preflight] FAILED", flush=True)
            for line in checks:
                print(f"[preflight] ok: {line}", flush=True)
            for line in errors:
                print(f"[preflight] ERROR: {line}", flush=True)
            print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
            return 1
        print(f"[preflight] ok ({len(checks)} checks, {len(jobs)} jobs)", flush=True)
        if cfg.check_only:
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0

        jobs_map = {C.job_key(job): job for job in jobs}
        state = load_state(cfg)
        sync_state_from_disk(cfg, state, jobs)
        running = adopt_active(cfg, state, jobs_map)
        state["status"] = "running"
        state["active"] = {str(pid): {
            "key": info["key"], "attempt": info["attempt"],
            "out_dir": info["out_dir"], "ckpt_dir": info["ckpt_dir"],
            "log": info["log"], "resume": info["resume"], "started_at": now_iso(),
        } for pid, info in running.items()}
        save_state(cfg, state)

        handles = []
        try:
            while True:
                # 1) poll running jobs
                for pid in list(running.keys()):
                    info = running[pid]
                    proc = info["proc"]
                    rc = proc.poll()
                    if rc is None:
                        continue
                    job = info["job"]
                    key = info["key"]
                    attempt = info["attempt"]
                    ok, reason, probe, manifest = C.validate_completion(
                        job, info["out_dir"], cfg.protocol)
                    is_external = isinstance(proc, ExternalProc)
                    exit_code = None if is_external else rc
                    del running[pid]
                    if ok and (is_external or rc == 0):
                        state["completed"] = sorted(set(state["completed"]) | {key})
                        state["failed"].pop(key, None)
                        print(f"[done] {key} attempt{attempt:02d}", flush=True)
                    else:
                        if is_external:
                            detail = f"adopted process exited; {reason or 'no valid probe'}"
                        elif rc == 0:
                            detail = f"rc=0 but {reason}"
                        else:
                            detail = f"exit code {rc}" + (f"; {reason}" if not ok else "")
                        record = {
                            "dataset": job["dataset"], "arm": job["arm"],
                            "seed": job["seed"], "steps": job["steps"],
                            "attempt": attempt, "resume": info.get("resume", False),
                            "rc": exit_code, "reason": detail,
                            "log": info["log"], "finished_at": now_iso(),
                        }
                        state["failed"][key] = record
                        print(f"[FAILED] {key} attempt{attempt:02d}: {detail}", flush=True)
                        if info.get("resume"):
                            tag = f"{key}@{attempt}"
                            if tag not in state["resume_failed"]:
                                state["resume_failed"].append(tag)
                            print(f"[resume-rejected] {tag} will not be resumed again", flush=True)
                    save_state(cfg, state)

                # 2) launch new work
                while len(running) < cfg.slots:
                    running_keys = {info["key"] for info in running.values()}
                    launched = False
                    for job in jobs:
                        key = C.job_key(job)
                        if key in state["completed"] or key in running_keys:
                            continue
                        if int(state["launches"].get(key, 0)) >= cfg.max_launches:
                            continue
                        proc, record, handle = launch_job(cfg, state, job, jobs_map)
                        handles.append(handle)
                        running[proc.pid] = {
                            "job": job, "key": key, "attempt": record["attempt"],
                            "resume": record["resume"], "out_dir": record["out_dir"],
                            "ckpt_dir": record["ckpt_dir"], "log": record["log"],
                            "pid": proc.pid, "proc": proc, "adopted": False,
                        }
                        save_state(cfg, state)
                        launched = True
                        break
                    if not launched:
                        break

                # 3) update active placement
                if running:
                    state["active"] = {str(pid): {
                        "key": info["key"], "attempt": info["attempt"],
                        "out_dir": info["out_dir"], "ckpt_dir": info["ckpt_dir"],
                        "log": info["log"], "resume": info["resume"],
                    } for pid, info in running.items()}
                else:
                    state["active"] = {}
                save_state(cfg, state)
                cfg.placement_path.write_text(json.dumps(state["active"], indent=2) + "\n",
                                              encoding="utf-8")

                if not running:
                    # finish if nothing left that can be launched
                    sync_state_from_disk(cfg, state, jobs)
                    pending = [C.job_key(job) for job in jobs
                               if C.job_key(job) not in state["completed"]
                               and int(state["launches"].get(C.job_key(job), 0)) < cfg.max_launches]
                    if not pending:
                        break
                    # if pending exists but launch loop produced nothing, avoid tight spin
                time.sleep(cfg.poll)
        finally:
            for handle in handles:
                try:
                    handle.close()
                except OSError:
                    pass

        sync_state_from_disk(cfg, state, jobs)
        missing = [C.job_key(job) for job in jobs if C.job_key(job) not in state["completed"]]
        for key in missing:
            if key not in state["failed"]:
                state["failed"][key] = {"reason": "no valid completed attempt on disk",
                                        "finished_at": now_iso()}
        state["status"] = "passed" if not missing else "failed"
        state["active"] = {}
        save_state(cfg, state)
        update_markers(cfg, not missing, missing)
        print(f"[summary] {cfg.stage}: completed {len(jobs) - len(missing)}/{len(jobs)}, "
              f"missing {len(missing)}, status={state['status']}", flush=True)
        if missing:
            for key in missing:
                print(f"[summary] missing {key}: {state['failed'].get(key, {}).get('reason', '')}",
                      flush=True)
            return 2
        return 0
    finally:
        if not cfg.check_only:
            release_lock(cfg.lock_path)


if __name__ == "__main__":
    raise SystemExit(main())
