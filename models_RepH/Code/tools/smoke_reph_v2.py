"""Full-CASANet smoke for every RepH v2 arm (forward/backward, fold, params)."""
import copy
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.casa_net import CASANet  # noqa: E402
from model.layers.lgr_geometry import REPH_ARMS


def primary_scores(model, a, b):
    out = model(a, b)
    logits = out[0]
    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.sigmoid(logits)


def run(arm, device="cpu"):
    model = CASANet(pretrained_path=None, module="none", reph_arm=arm,
                    tar_variant="reparam", decoder_variant="reparam").to(device)
    model.train()
    a = torch.randn(2, 3, 64, 64, device=device)
    b = torch.randn(2, 3, 64, 64, device=device)
    out = model(a, b)
    logits = out[0]
    loss = sum(l.float().mean() for l in logits)
    loss.backward()
    n_grad = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    n_par = sum(p.numel() for p in model.parameters())
    n_lgr = 0
    if model.reph_arm != "legacy":
        n_lgr = sum(p.numel() for p in model.tar.kernel_parameters())
    model.eval()
    with torch.no_grad():
        ref = primary_scores(model, a, b)
    dep = copy.deepcopy(model)
    dep.switch_to_deploy()
    with torch.no_grad():
        got = primary_scores(dep, a, b)
    return dict(arm=arm, params=n_par, lgr_train_params=n_lgr,
                grad_params=n_grad,
                deploy_fold_maxdiff=float((ref - got).abs().max()))


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    rows = []
    for arm in REPH_ARMS:
        t0 = time.time()
        try:
            r = run(arm, device)
        except Exception as exc:  # noqa: BLE001
            r = dict(arm=arm, error=f"{type(exc).__name__}: {exc}")
        r["sec"] = round(time.time() - t0, 2)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))
    bad = [r for r in rows if r.get("error")]
    print("SMOKE", "FAIL" if bad else "PASS", len(rows) - len(bad), "/", len(rows))


if __name__ == "__main__":
    main()
