# -*- coding: utf-8 -*-
"""Shared helpers for the Midpoint-TAR (v8) simulation and verification suite."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "Code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

RESULTS = HERE / "results"
FIGURES = HERE / "figures"


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach() - b.detach()).abs().max())


def check(rows: list[dict], group: str, item: str, value: float,
          tolerance: float, passed: bool | None = None):
    if passed is None:
        passed = bool(value <= tolerance)
    rows.append(dict(group=group, item=item, value=float(value),
                     tolerance=float(tolerance), passed=bool(passed)))
    return rows[-1]
