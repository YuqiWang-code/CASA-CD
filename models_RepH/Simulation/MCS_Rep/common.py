# -*- coding: utf-8 -*-
"""Shared helpers for the MCS (v7) simulation suite."""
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

D = 8


def seed(value: int = 2333):
    torch.manual_seed(value)
    return torch.Generator().manual_seed(value)


def rand_groups(batch: int, groups: int, size: int, scale: float = 0.5,
                dtype=torch.float64, generator=None):
    """Random [B, G*d, H, W] feature blocks with per-coordinate std ``scale``."""
    shape = (batch, groups, D, size, size)
    z = torch.randn(shape, dtype=dtype, generator=generator) * scale
    return z


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def max_abs_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())
