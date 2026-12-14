"""C4 -- gradient flow through the folded geometry (W_c then geometry)."""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2] / "Code"
sys.path.insert(0, str(CODE))

from _common import check, report, write_csv  # noqa: E402
from model.layers.cth_rep import CTHMetricLevel  # noqa: E402


def grads(level, a, b, target):
    level.zero_grad(set_to_none=True)
    delta, d2 = level(a, b)
    loss = ((delta - target) ** 2).mean()
    loss.backward()
    out = {}
    for name, param in level.named_parameters():
        if param.grad is None:
            out[name] = 0.0
        else:
            out[name] = float(param.grad.norm())
    return out


def main():
    torch.manual_seed(0)
    rows, checks = [], []
    level = CTHMetricLevel(32, 4, "h", "rep", scale=0.5)
    level.eval()
    a = torch.randn(2, 32, 32, 32)
    b = torch.randn(2, 32, 32, 32) * 0.9
    target = torch.randn(2, 64, 32, 32) * 0.05

    optimizer = torch.optim.Adam([p for p in level.parameters() if p.requires_grad], lr=1e-3)
    history = []
    for step in range(3):
        stats = grads(level, a, b, target)
        history.append(stats)
        optimizer.zero_grad()
        delta, _ = level(a, b)
        loss = ((delta - target) ** 2).mean()
        loss.backward()
        optimizer.step()
    rows = [dict(step=step, **stats) for step, stats in enumerate(history)]

    step0, step1, step2 = history
    checks.append(dict(label="step0 geometry grads are zero (evidence=0)",
                       value=max(abs(step0[k]) for k in step0 if k != "evidence.weight"),
                       threshold=1e-12,
                       passed=max(abs(step0[k]) for k in step0 if k != "evidence.weight") <= 1e-12))
    checks.append(dict(label="step0 evidence gradient non-zero",
                       value=step0["evidence.weight"], threshold=0.0,
                       passed=step0["evidence.weight"] > 0))
    checks.append(dict(label="step1 main gradient non-zero",
                       value=step1["geo.main"], threshold=0.0,
                       passed=step1["geo.main"] > 0))
    checks.append(dict(label="step1 low-rank g gradient non-zero",
                       value=step1["geo.g"], threshold=0.0, passed=step1["geo.g"] > 0))
    missing = [name for name in ("geo.main", "geo.h", "geo.v", "geo.diag", "geo.bias",
                                 "geo.omega", "geo.g", "evidence.weight")
               if step2.get(name, 0.0) <= 0]
    checks.append(dict(label="all trainable grads non-zero at step2", value=len(missing),
                       threshold=0, passed=not missing))
    checks.append(dict(label="frozen f has no gradient", value=step2.get("geo.f", 0.0),
                       threshold=1e-12, passed=step2.get("geo.f", 0.0) <= 1e-12))

    # numerical gradient check in float64 on a few parameters
    level64 = CTHMetricLevel(32, 4, "h", "rep", scale=0.5).double()
    with torch.no_grad():
        level64.evidence.weight.normal_(std=0.1)
        for name, param in level64.named_parameters():
            if name.startswith("geo.") and name != "geo.f":
                param.add_(0.02 * torch.randn_like(param))
    a64 = torch.randn(2, 32, 8, 8, dtype=torch.float64)
    b64 = torch.randn(2, 32, 8, 8, dtype=torch.float64)
    t64 = torch.randn(2, 64, 8, 8, dtype=torch.float64) * 0.05
    level64.zero_grad(set_to_none=True)
    delta, _ = level64(a64, b64)
    loss = ((delta - t64) ** 2).mean()
    loss.backward()

    worst = 0.0
    eps = 1e-6
    for name in ("geo.main", "geo.bias", "geo.omega", "evidence.weight"):
        param = dict(level64.named_parameters())[name]
        grad = param.grad.view(-1).clone()
        with torch.no_grad():
            flat = param.data.view(-1)
            for index in range(3):
                old = flat[index].item()
                flat[index] = old + eps
                plus = float(((level64(a64, b64)[0] - t64) ** 2).mean())
                flat[index] = old - eps
                minus = float(((level64(a64, b64)[0] - t64) ** 2).mean())
                flat[index] = old
                numeric = (plus - minus) / (2 * eps)
                analytic = float(grad[index])
                rel = abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-8)
                worst = max(worst, rel)
    checks.append(dict(label="finite-difference gradient (worst relative)", value=worst,
                       threshold=1e-4, passed=worst <= 1e-4))
    rows.append(dict(step=99, **{k: worst for k in ("fd_worst",)}))

    ok = report("C4 gradient", checks)
    write_csv("c4_grad.csv", rows)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
