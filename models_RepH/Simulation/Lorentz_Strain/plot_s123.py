# -*- coding: utf-8 -*-
"""Figures for S1/S2/S3 of the Lorentz Strain checks."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

rows = list(csv.DictReader(open(OUT / "s1_checks.csv", encoding="utf-8")))
resp = [(r["check"], float(r["value"])) for r in rows if r["check"].startswith("response_rho")]
resp.sort(key=lambda x: float(x[0].split("rho")[1]))
xs = [float(k.split("rho")[1]) for k, _ in resp]
ys = [v for _, v in resp]
plt.figure(figsize=(4.8, 3.4))
plt.plot(xs, ys, "o-")
plt.xlabel("background radius rho"); plt.ylabel("max |Y_s - z| / rho")
plt.title("Strain response vs background radius (H, diag)")
plt.tight_layout(); plt.savefig(FIG / "s1_response.png", dpi=150)

s2 = list(csv.DictReader(open(OUT / "s2_checks.csv", encoding="utf-8")))
names = [f"{r['check'].replace('S2_','')}|{r['family']}" for r in s2]
vals = [max(float(r["value"]), 1e-18) for r in s2]
plt.figure(figsize=(7.2, 3.2))
plt.bar(range(len(vals)), vals, log=True)
plt.xticks(range(len(vals)), names, rotation=60, ha="right", fontsize=6)
plt.ylabel("max abs error (log)")
plt.title("S2 fold / negative controls")
plt.tight_layout(); plt.savefig(FIG / "s2_checks.png", dpi=150)
print("figures ok")
