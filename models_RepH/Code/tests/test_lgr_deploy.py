"""Deploy folding at the MultiScaleHyperTAR v2 level (H and E families)."""
import copy

import torch

from model.str_hyper_tar import MultiScaleHyperTAR


def _perturb(module, scale=0.05):
    torch.manual_seed(11)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if any(tag in name for tag in (".free.", "log_gamma", "dc_b")):
                p.add_(torch.randn_like(p) * scale)


def _scales(family, kind):
    torch.manual_seed(5)
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, groups=2,
                             family=family, kind=kind).double()
    _perturb(tar)
    xs = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    ys = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    return tar, xs, ys


def test_fold_equivalence_h():
    for kind in ("plain", "rep"):
        tar, xs, ys = _scales("h", kind)
        tar.eval()
        out = tar(xs, ys)
        d = copy.deepcopy(tar).switch_to_deploy()
        out2 = d(xs, ys)
        for a, b in zip(out, out2):
            assert torch.allclose(a, b, atol=1e-11, rtol=0), kind


def test_fold_equivalence_e():
    for kind in ("plain", "rep"):
        tar, xs, ys = _scales("e", kind)
        tar.eval()
        out = tar(xs, ys)
        d = copy.deepcopy(tar).switch_to_deploy()
        out2 = d(xs, ys)
        for a, b in zip(out, out2):
            assert torch.allclose(a, b, atol=1e-11, rtol=0), kind


def test_id_arms_have_no_lgr_parameters():
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, groups=2, family="h", kind="id")
    for name, p in tar.named_parameters():
        assert ".free." not in name and "log_gamma" not in name and "dc_b" not in name
