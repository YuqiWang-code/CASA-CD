"""Run a list of bench.py configs in parallel and write a summary table."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def run_one(cfg, out_dir):
    out = Path(out_dir) / (cfg["name"] + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
            if "final" in data and "error" not in data:
                return cfg["name"], data, "", 0.0
        except Exception:
            pass
    args = [
        sys.executable, str(Path(__file__).with_name("bench.py")),
        "--model", cfg["model"], "--task", cfg["task"],
        "--head", cfg.get("head", "euc"),
        "--protos", str(cfg.get("protos", 2)),
        "--groups", str(cfg.get("groups", 2)), "--dim", str(cfg.get("dim", 4)),
        "--hw", str(cfg.get("hw", 6)), "--s-true", cfg.get("s_true", "1.0,0.6"),
        "--s-init", str(cfg.get("s_init", 0.134)),
        "--n-train", str(cfg.get("n_train", 384)),
        "--n-val", str(cfg.get("n_val", 192)),
        "--steps", str(cfg.get("steps", 400)),
        "--batch", str(cfg.get("batch", 16)),
        "--seed", str(cfg.get("seed", 0)),
        "--threads", str(cfg.get("threads", 2)),
        "--lr", str(cfg.get("lr", 3e-3)),
        "--lr-s", str(cfg.get("lr_s", 1e-2)),
        "--eval-every", str(cfg.get("eval_every", 100)),
        "--out", str(out),
    ]
    if cfg.get("s_fixed_per_group"):
        args += ["--s-fixed-per-group", cfg["s_fixed_per_group"]]
    if cfg.get("lr_head") is not None:
        args += ["--lr-head", str(cfg["lr_head"])]
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        return cfg["name"], None, r.stderr[-800:], time.time() - t0
    data = json.loads(out.read_text(encoding="utf-8"))
    return cfg["name"], data, "", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON file with list of run configs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    specs = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, c, args.out_dir) for c in specs]
        for fut in as_completed(futs):
            name, data, err, dt = fut.result()
            if data is None:
                print(f"[FAIL] {name} ({dt:.1f}s): {err}")
                results.append({"name": name, "error": err})
                continue
            f = data["final"]
            print(f"{name:28s} task={data['task']:5s} auc={f['auc']:.4f} acc={f['acc']:.4f} "
                  f"s={[round(x,3) for x in data['learned_s']] if data['learned_s'] else None} "
                  f"dt={dt:.0f}s")
            results.append({"name": name, **data})
    Path(args.out_dir, "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
