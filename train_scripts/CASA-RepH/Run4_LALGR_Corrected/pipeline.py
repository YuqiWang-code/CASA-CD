#!/usr/bin/env python3
"""Sole scheduler for RepH Run4 (LA-LGR-Corrected P1).

Runs on the server next to run_one.sh.  For each job in jobs_p1.json:
  - skip when val_probe_result.json already exists (idempotent resume);
  - keep at most SLOTS training processes on GPU (default 2);
  - launch run_one.sh, track pids, reap, and write pipeline_status.json /
    placement.json; a failed job is recorded but does not stop the queue.
At the end writes P1_DONE (all completed) or P1_FAILED with the failed list.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("REPH_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-RepH/Run4"))
GPU = os.environ.get("GPU", "0")
SLOTS = int(os.environ.get("SLOTS", "2"))
POLL = float(os.environ.get("POLL", "20"))

jobs = json.loads((ROOT / "jobs_p1.json").read_text())
status_path = ROOT / "pipeline_status.json"
placement_path = ROOT / "placement.json"


def load(path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


state = load(status_path, {
    "status": "running", "protocol": "rep_h_v4_lalgr_corrected_v1",
    "completed": [], "failed": [], "active": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
})
running = {}  # pid -> (key, log path)


def save():
    state["active"] = {str(p): v["key"] for p, v in running.items()}
    status_path.write_text(json.dumps(state, indent=1))
    placement_path.write_text(json.dumps(
        {v["key"]: {"pid": p, "log": v["log"]} for p, v in running.items()}, indent=1))


def key(job):
    return f'{job["dataset"]}/{job["arm"]}'


def poll():
    for pid in list(running):
        proc = running[pid]["proc"]
        rc = proc.poll()
        if rc is None:
            continue
        info = running.pop(pid)
        k, log = info["key"], info["log"]
        if rc == 0 and (ROOT / "outputs" / k / "val_probe_result.json").exists():
            if k not in state["completed"]:
                state["completed"].append(k)
            print(f"[PIPE] done {k}", flush=True)
        else:
            state.setdefault("failed", []).append({"job": k, "rc": rc})
            print(f"[PIPE] FAILED {k} rc={rc} log={log}", flush=True)
        save()


def launch(job):
    k = key(job)
    out = ROOT / "outputs" / k
    out.mkdir(parents=True, exist_ok=True)
    log = ROOT / "logs" / f'{job["dataset"]}__{job["arm"]}.outer.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = GPU
    cmd = [str(ROOT / "run_one.sh"), job["arm"], job["dataset"], GPU,
           str(job.get("steps", 8000)), str(job.get("seed", 2333))]
    with open(log, "a") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    running[proc.pid] = {"key": k, "log": str(log), "proc": proc}
    print(f"[PIPE] start {k} pid={proc.pid}", flush=True)
    save()


def main():
    print(f"[PIPE] root={ROOT} gpu={GPU} slots={SLOTS} jobs={len(jobs)}", flush=True)
    for job in jobs:
        if key(job) in state["completed"]:
            continue
        if (ROOT / "outputs" / key(job) / "val_probe_result.json").exists():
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
        (ROOT / "P1_FAILED").write_text(json.dumps(state["failed"], indent=1))
    else:
        state["status"] = "completed"
        (ROOT / "P1_DONE").write_text(json.dumps(state, indent=1))
    save()
    print("[PIPE] finished", state["status"], flush=True)


if __name__ == "__main__":
    main()
