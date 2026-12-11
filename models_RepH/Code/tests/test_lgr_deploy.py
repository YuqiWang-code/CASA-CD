"""Deploy-folding tests at the MultiScaleHyperTAR level (H and E families)."""
import copy
import torch

from model.str_hyper_tar import MultiScaleHyperTAR


def _perturb(module, scale=0.05):
    torch.manual_seed(11)
    with torch.no_grad():
        for n, p in module.named_parameters():
            if "noncenter" in n:
                p.add_(torch.randn_like(p) * scale)


def _scales(variant, mode):
    torch.manual_seed(5)
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, variant=variant, mode=mode, groups=2).double()
    _perturb(tar)
    xs = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    ys = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    return tar, xs, ys


def test_h_fold_equivalence():
    for mode in ("plain", "rep"):
        tar, xs, ys = _scales("h", mode)
        tar.train()
        out = tar(xs, ys)
        d = copy.deepcopy(tar.eval())
        d.switch_to_deploy()
        out2 = d(xs, ys)
        for a, b in zip(out, out2):
            assert torch.allclose(a, b, atol=1e-11, rtol=0), mode


def test_e_fold_equivalence():
    for mode in ("plain", "rep"):
        tar, xs, ys = _scales("e", mode)
        tar.train()
        out = tar(xs, ys)
        d = copy.deepcopy(tar.eval())
        d.switch_to_deploy()
        out2 = d(xs, ys)
        for a, b in zip(out, out2):
            assert torch.allclose(a, b, atol=1e-11, rtol=0), mode
