#!/usr/bin/env python3
"""Sole scheduler for RepH Run7 (MCS-Rep P1 exploration).

Single instance (lock file); runs jobs_P1.json on GPU with SLOTS processes.
Completion is the per-job val_probe_result.json; failures are recorded but do
not stop the queue.  Writes pipeline_status.json / placement.json and finally
P1_DONE or P1_FAILED.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("REPH_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-RepH/Run7"))
GPU = os.environ.get("GPU", "0")
SLOTS = int(os.environ.get("SLOTS", "2"))
POLL = float(os.environ.get("POLL", "20"))
STAGE = os.environ.get("STAGE", "P1")
PROTOCOL = "rep_h_v7_mcs_v1"

lock = ROOT / "pipeline.pid"
if lock.exists():
    try:
        pid = int(lock.read_text().strip())
        os.kill(pid, 0)
        print(f"[PIPE] already running pid={pid}", flush=True)
        sys.exit(0)
    except (ValueError, ProcessLookupError):
        pass
lock.write_text(str(os.getpid()))

jobs = json.loads((ROOT / f"jobs_{STAGE}.json").read_text())
status_path = ROOT / f"pipeline_{STAGE}_status.json"
placement_path = ROOT / f"placement_{STAGE}.json"


def load(path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


state = load(status_path, {"status": "running", "protocol": PROTOCOL, "stage": STAGE,
                           "completed": [], "failed": [], "active": {},
                           "started": time.strftime("%Y-%m-%d %H:%M:%S")})
running = {}


class ExternalProc:
    """Wraps a pid adopted from a previous pipeline instance (alive check)."""

    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except (ProcessLookupError, PermissionError):
            return 0
        return None


def out_dir(job):
    return (ROOT / "outputs" / STAGE / job["dataset"] / job["arm"] /
            f'seed{job["seed"]}' / f'steps{job["steps"]}' / "attempt01")


def key(job):
    return f'{job["dataset"]}|{job["arm"]}|s{job["seed"]}|{job["steps"]}'


def save():
    state["active"] = {str(p): v["key"] for p, v in running.items()}
    status_path.write_text(json.dumps(state, indent=1))
    placement_path.write_text(json.dumps(
        {v["key"]: {"pid": p, "log": v["log"]} for p, v in running.items()}, indent=1))


def poll():
    for pid in list(running):
        proc = running[pid]["proc"]
        rc = proc.poll()
        if rc is None:
            continue
        info = running.pop(pid)
        k, log = info["key"], info["log"]
        if rc == 0 and (out_dir(info["job"]) / "val_probe_result.json").exists():
            if k not in state["completed"]:
                state["completed"].append(k)
            print(f"[PIPE] done {k}", flush=True)
        else:
            state.setdefault("failed", []).append({"job": k, "rc": rc, "log": log})
            print(f"[PIPE] FAILED {k} rc={rc} log={log}", flush=True)
        save()


def launch(job):
    k = key(job)
    d = out_dir(job)
    d.mkdir(parents=True, exist_ok=True)
    log = ROOT / "logs" / f'{job["dataset"]}__{job["arm"]}__s{job["seed"]}.outer.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    gpu = job.get("gpu", GPU)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [str(ROOT / "run_one.sh"), job["arm"], job["dataset"], gpu,
           str(job["steps"]), str(job["seed"])]
    with open(log, "a") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    running[proc.pid] = {"key": k, "log": str(log), "proc": proc, "job": job}
    print(f"[PIPE] start {k} pid={proc.pid} gpu={gpu}", flush=True)
    save()


def adopt_active():
    """Adopt still-running jobs recorded in state['active'] (pid -> key)."""
    for pid_s, k in list((state.get("active") or {}).items()):
        try:
            pid = int(pid_s)
        except (TypeError, ValueError):
            continue
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            continue
        parts = str(k).split("|")
        if len(parts) != 4:
            continue
        try:
            job = {"dataset": parts[0], "arm": parts[1],
                   "seed": int(parts[2].lstrip("s")), "steps": int(parts[3])}
        except ValueError:
            continue
        if k in state.get("completed", []) or k in state.get("failed", []):
            continue
        log = ROOT / "logs" / f'{job["dataset"]}__{job["arm"]}__s{job["seed"]}.outer.log'
        running[pid] = {"key": k, "log": str(log), "proc": ExternalProc(pid), "job": job}
        print(f"[PIPE] adopt {k} pid={pid}", flush=True)


def main():
    print(f"[PIPE] root={ROOT} gpu={GPU} slots={SLOTS} jobs={len(jobs)}", flush=True)
    adopt_active()
    for job in jobs:
        if key(job) in state["completed"]:
            continue
        if key(job) in {v["key"] for v in running.values()}:
            continue
        if (out_dir(job) / "val_probe_result.json").exists():
            state["completed"].append(key(job))
            save()
            continue
        while len(running) >= SLOTS:
            poll()
            if len(running) >= SLOTS:
                time.sleep(POLL)
        launch(job)
        poll()
    while running:
        poll()
        time.sleep(POLL)
    if state.get("failed"):
        state["status"] = "failed"
        (ROOT / f"{STAGE}_FAILED").write_text(json.dumps(state["failed"], indent=1))
    else:
        state["status"] = "completed"
        (ROOT / f"{STAGE}_DONE").write_text(json.dumps(state, indent=1))
    save()
    print("[PIPE] finished", state["status"], flush=True)


if __name__ == "__main__":
    main()
