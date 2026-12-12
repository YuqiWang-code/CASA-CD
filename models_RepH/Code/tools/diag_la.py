"""D1-lite diagnostics for the LA-LGR-Corrected P1 arms.

For each arm/dataset:
  * epoch curve summary from train.log (best/last val F1, best epoch);
  * parameter-space diagnostics from best_model.pth:
      ||k_main||, ||k_extra||, ||b||, ||upper||, ||f||, ||g|| (per LA level),
      and the effective low-rank generator norm ||A_aux||.
Writes results/d1_diagnostics.csv.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


EPOCH_RE = re.compile(r"Epoch (\d+)/\d+.*?F1=([0-9.]+)")


def log_curve(path):
    best, best_ep, last = 0.0, 0, 0.0
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = EPOCH_RE.search(line)
        if not m:
            continue
        f1 = float(m.group(2))
        last = f1
        if f1 > best:
            best, best_ep = f1, int(m.group(1))
    return best, best_ep, last


def tensor_norm(sd, name):
    if name not in sd:
        return float("nan")
    return float(sd[name].norm())


def lowrank_norm(sd, prefix):
    """||A_aux||_F from f, g for the corrected module (A = f g^T J - g f^T J)."""
    fk = prefix + ".f"
    gk = prefix + ".g"
    if fk not in sd or gk not in sd:
        return float("nan")
    f, g = sd[fk], sd[gk]
    J = torch.diag(torch.tensor([-1.0] + [1.0] * (f.shape[-1] - 1), dtype=f.dtype))
    A = torch.einsum("gi,gj->gij", f, g) @ J - torch.einsum("gi,gj->gij", g, f) @ J
    return float(A.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    for log in sorted(glob.glob(os.path.join(args.run_root, "outputs", "*", "*", "train.log"))):
        ds = log.split(os.sep)[-3]
        arm = log.split(os.sep)[-2]
        best, ep, last = log_curve(log)
        ckpt = os.path.join(args.run_root, "checkpoints", ds, arm, "best_model.pth")
        row = dict(dataset=ds, arm=arm, best_f1=best, best_epoch=ep, last_f1=last,
                   k_main="nan", k_extra="nan", b_norm="nan", upper_norm="nan",
                   f_norm="nan", g_norm="nan", a_aux="nan")
        if os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            levels = sorted({k.split(".free")[0] for k in sd if ".free.main" in k})
            for idx, pre in enumerate(levels, 1):
                row["k_main"] = tensor_norm(sd, pre + ".free.main")
                extra = sum(tensor_norm(sd, pre + ".free." + q) for q in ("h", "v", "diag"))
                row["k_extra"] = extra
                row["b_norm"] = tensor_norm(sd, pre + ".b")
                row["upper_norm"] = tensor_norm(sd, pre + ".upper")
                row["f_norm"] = tensor_norm(sd, pre + ".f")
                row["g_norm"] = tensor_norm(sd, pre + ".g")
                row["a_aux"] = lowrank_norm(sd, pre)
                break
        rows.append(row)
    path = args.out or os.path.join(args.run_root, "results", "d1_diagnostics.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("wrote", path, len(rows), "rows")


if __name__ == "__main__":
    main()
