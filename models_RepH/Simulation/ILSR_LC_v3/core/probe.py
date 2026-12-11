"""Shared-spec detector probe for frozen-feature experiments (R0 scope)."""
import torch

from .operators import build_operator


class Detector(torch.nn.Module):
    """stem(1x1) -> operator -> readout -> head(1x1). Lorentz readout = spatial part."""

    def __init__(self, arm, in_ch=64, dim=64, groups=8, head_width=64, seed=2333):
        super().__init__()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.arm = arm
        self.is_lorentz = arm.startswith('h_')
        self.stem = torch.nn.Conv2d(in_ch, dim, 1)
        self.op = build_operator(arm, dim, groups, seed)
        self.head = torch.nn.Sequential(
            torch.nn.Conv2d(dim, head_width, 1),
            torch.nn.GELU(),
            torch.nn.Conv2d(head_width, 1, 1),
        )

    def _one(self, f):
        if self.is_lorentz:
            from .geometry import lift
            return self.op(lift(f))[1:]
        return self.op(f)

    def features(self, X):
        F = self.stem(X)
        if F.dim() == 4:
            # operators act on (C, H, W); loop the batch (probe batches are small)
            ys = [self._one(F[i]) for i in range(F.shape[0])]
            return torch.stack(ys, dim=0)
        return self._one(F)

    def forward(self, X):
        return self.head(self.features(X))
