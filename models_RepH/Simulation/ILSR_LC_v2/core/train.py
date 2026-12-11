"""Detectors, metrics and training loops for LC4-R / LC5-R."""
import math
import numpy as np
import torch
import torch.nn.functional as F

from .geometry import lift, q_form, normalize_checked
from .ops import LCOperator


# ---------------- metrics ----------------
def _ap(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label, dtype=np.int64)
    P = int(label.sum())
    if P == 0:
        return float('nan')
    order = np.argsort(-score, kind='mergesort')
    s = score[order]; y = label[order]
    ap, tp, fp, prev_recall = 0.0, 0, 0, 0.0
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        tp += int(y[i:j + 1].sum()); fp += int((j - i + 1) - y[i:j + 1].sum())
        recall = tp / P
        precision = tp / max(tp + fp, 1)
        ap += precision * (recall - prev_recall)
        prev_recall = recall
        i = j + 1
    return float(ap)


def _auroc(score, label):
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label, dtype=np.int64)
    P = int(label.sum()); N = int(len(label) - P)
    if P == 0 or N == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[label == 1].sum() - P * (P + 1) / 2) / (P * N))


def binary_metrics(logit, mask):
    p = 1.0 / (1.0 + np.exp(-logit))
    pred = p > 0.5
    gt = mask.astype(bool)
    tp = float((pred & gt).sum()); fp = float((pred & ~gt).sum()); fn = float((~pred & gt).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return f1, iou


def eval_scores(logits, masks):
    """logits/masks: list of (H,W) arrays. Returns dict of global metrics."""
    lg = np.concatenate([l.ravel() for l in logits])
    mk = np.concatenate([m.ravel() for m in masks])
    ap = _ap(lg, mk)
    auroc = _auroc(lg, mk)
    f1, iou = binary_metrics(lg, mk)
    return dict(ap=ap, auroc=auroc, f1=f1, iou=iou)


# ---------------- detector ----------------
ARM_KIND = {
    'Pixel-D': 'pixel', 'Local-D': 'local', 'E-Plain': 'e_plain', 'E-Rep': 'e_rep',
    'H-Plain-Common': 'h_common', 'H-Plain-LC': 'h_plain_lc', 'H-Rep-LC': 'h_rep_lc',
    'H-Rep-Common': 'h_rep_common', 'H-Plain-LR': 'h_plain_lr', 'H-Rep-LR': 'h_rep_lr',
    'H-Rep-Duplicate': 'h_rep_dup',
}


class Detector(torch.nn.Module):
    def __init__(self, arm, dim, seed=0):
        super().__init__()
        kind = ARM_KIND[arm]
        self.kind = kind
        self.dim = dim
        g = torch.Generator().manual_seed(seed)
        self.use_stem = kind not in ('pixel',)
        if self.use_stem:
            self.stem = torch.nn.Conv2d(dim, dim, 1, bias=True)
            with torch.no_grad():
                self.stem.weight.copy_(torch.randn(dim, dim, 1, 1, generator=g) / math.sqrt(dim))
                self.stem.bias.copy_(0.05 * torch.randn(dim, generator=g))
        if kind in ('pixel', 'local'):
            self.head = torch.nn.Conv2d(dim, 1, 1)
        else:
            self.op = LCOperator(dim, kind, seed=seed)
            self.head = torch.nn.Conv2d(dim, 1, 1)
        if kind == 'local':
            self.conv = torch.nn.Conv2d(dim, dim, 3, bias=True)
            with torch.no_grad():
                self.conv.weight.copy_(torch.randn(dim, dim, 3, 3, generator=g) / math.sqrt(dim * 9))

    def forward(self, D):
        if self.kind == 'pixel':
            return self.head(D)
        z = self.stem(D)
        if self.kind == 'local':
            Xp = F.pad(z, (1, 1, 1, 1), mode='replicate')
            z = F.conv2d(Xp, self.conv.weight, self.conv.bias, stride=1)
            return self.head(z)
        if z.dim() == 4:
            return torch.stack([self._one(z[i]) for i in range(z.shape[0])])
        return self._one(z)

    def _one(self, z):
        Y = self.op(lift(z))
        return self.head(Y if self.kind.startswith('e_') else Y[1:])

    def operator_state(self):
        if hasattr(self, 'op'):
            return self.op
        return None

    def trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def deploy_params(self):
        n = 0
        if self.use_stem:
            n += self.stem.weight.numel() + self.stem.bias.numel()
        if hasattr(self, 'op'):
            kind = self.kind
            if kind in ('e_plain', 'e_rep'):
                n += self.dim * self.dim * 9 + self.dim * self.dim + self.dim
            else:
                n += 18 + 0  # folded a,b
        elif self.kind == 'local':
            n += self.dim * self.dim * 9 + self.dim
        n += self.head.weight.numel() + self.head.bias.numel()
        return n


def batch_inputs(items, dtype=torch.float32):
    """items: list of (FA, FB, mask, pseudo) -> D (N,C,H,W), masks, pseudo."""
    Ds, Ms, Ps = [], [], []
    for FA, FB, mk, ps in items:
        d = (FB[1:] - FA[1:]).abs()
        Ds.append(d)
        Ms.append(np.asarray(mk.detach().cpu() if torch.is_tensor(mk) else mk, dtype=np.float32))
        Ps.append(np.asarray(ps.detach().cpu() if torch.is_tensor(ps) else ps, dtype=np.float32))
    return torch.stack(Ds).to(dtype), Ms, Ps


def fit(model, train_items, steps=600, batch=8, lr=3e-3, seed=0, log=None):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(seed)
    losses = []
    model.train()
    n = len(train_items)
    for it in range(steps):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        D, Ms, _ = batch_inputs([train_items[i] for i in idx])
        logit = model(D)
        tgt = torch.stack([torch.from_numpy(m.astype(np.float32)) for m in Ms])[:, None]
        loss = F.binary_cross_entropy_with_logits(logit, tgt)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {it}")
        opt.zero_grad(); loss.backward()
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("non-finite gradient")
        opt.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def predict(model, items):
    model.eval()
    D, Ms, Ps = batch_inputs(items)
    return model(D).cpu().numpy()[:, 0], Ms, Ps


def evaluate(model, items):
    logits, masks, pseudos = predict(model, items)
    return eval_scores(list(logits), masks), logits, masks, pseudos


def legality_diag(model):
    """Diagnostics for the Lorentz operator on random inputs."""
    op = model.operator_state()
    if op is None:
        return dict(min_q=float('nan'), max_rho=float('nan'), min_margin=float('nan'))
    with torch.no_grad():
        x = lift(torch.randn(model.dim, 8, 8) * 0.8)
        y = op(x)
        q = q_form(y)
        t = y[0:1]
        rho = torch.atanh((y[1:] ** 2).sum(dim=0).sqrt().clamp(max=1 - 1e-12))
        return dict(min_q=float(q.min()), max_rho=float(rho.max()),
                    min_margin=float((q / (t * t)).min()))
