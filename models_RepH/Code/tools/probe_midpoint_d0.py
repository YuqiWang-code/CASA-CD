#!/usr/bin/env python3
"""D0 frozen-feature geometry probe for RepH v8 midpoint-TAR (design §7.1).

Uses a frozen TAR_ONLY/CG checkpoint (manifest + best_model.pth), extracts the
two-date second-scale encoder features P, Q and the baseline primary logit,
and builds the midpoint geometry at the fixed initial kernel (k=1/16, eta=0,
alpha=0) for the three families:

  * h     : hyperbolic weight with parallel transport of the neighbour tangent,
  * via_o : same hyperbolic weight without transport,
  * e     : Euclidean chordal-weight control.

Per pixel it forms the centre magnitude A = |r| and the directional contrast
B = -r * z (32 channels each, exactly the shape consumed by the midpoint
stage's difference conv), plus two controls that preserve |B|'s channel
magnitudes: a scalar amplitude contrast (``|r| * sum w (|r| - |t|)``, no
relative sign) and a randomly direction-flipped neighbour version.

Pixel-wise logistic-regression probes are fit on train images only and
reported on val images only (never test):

  logit, logit + A_f, logit + A_f + B_f,
  logit + A_f + Bmag_f, logit + A_f + Bflip_f     (f in {h, via_o, e})

Reported metrics: global AP, fixed-threshold (logit > 0) precision / recall /
F1, FP at the CTRL recall (same-recall FP); per-pixel transitions vs the
baseline (FP->TN, TN->FP, FN->TP, TP->FN); buckets for the GT two-pixel
boundary band, interior, exterior, small targets (< Q25 of train connected
component areas) and no-change images; baseline-logit and centre-amplitude
buckets whose edges are generated from train only.  Paired image-level
bootstrap is used for AP/F1 differences (pixels are never treated as
independent samples).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import casa_transforms as transforms  # noqa: E402
from dataset.dataset import Dataset  # noqa: E402
from diagnose_midtar import MEAN, STD, build_model, load_state, resolve_run_dir  # noqa: E402
from model.layers.lgr_geometry import boost_spatial  # noqa: E402
from model.layers.midpoint_tar import fields  # noqa: E402
from train_CASA import load_mid_scale  # noqa: E402

FAMILIES = ("h", "via_o", "e")
FAMILY_TAG = {"h": "h", "via_o": "o", "e": "e"}
PROBE_FEATURE_COUNTS = {"logit": 1}


def _norm(x):
    return x / F.avg_pool2d(x.abs(), 7, 1, 3).clamp_min(1e-3)


def _shift_neighbour(x, i, j):
    """Return neighbour x[:, :, :, y+i, x+j] with replicate padding (3x3)."""
    z = F.pad(x.flatten(1, 2), (1, 1, 1, 1), mode="replicate")
    n, g, d, h, w = x.shape
    return z[:, :, i:i + h, j:j + w].reshape(n, g, d, h, w)


_OFFSETS = ((0, 0), (0, 1), (0, 2), (1, 0), (2, 2), (2, 1), (2, 0), (1, 2))


def geometry_maps(P, Q, scale, family, *, flip_signs=None):
    """Return fixed-initial-kernel A, B, B_mag and B_flip at [N,32,H,W].

    P, Q are the raw stage-2 encoder inputs [N,32,64,64]; the local spatial
    normalisation and the midpoint fields are identical to MidpointTARStage.
    flip_signs: optional [N, G, 8] float tensor of +-1 used for B_flip.
    """
    p, q = _norm(P), _norm(Q)
    m, _mid, r, R = fields(p, q, scale, family)
    x = R if family == "h" else r
    n, g, dx, h, w = x.shape
    center_sp = boost_spatial(m, R) if family == "h" else r
    abs_center = center_sp.abs()
    weight_sum = torch.zeros(n, g, dx, h, w, dtype=P.dtype, device=P.device)
    mag_sum = torch.zeros_like(abs_center)
    flip_sum = torch.zeros_like(weight_sum) if flip_signs is not None else None
    for idx, (i, j) in enumerate(_OFFSETS):
        y = _shift_neighbour(m, i, j)
        v = _shift_neighbour(x, i, j)
        if family == "e":
            weight = 1.0 / (1.0 + (y - m).square().sum(2, True) / 4.0)
            t_sp = v
        else:
            den = 1.0 + (y[:, :, :1] * m[:, :, :1]
                         - (y[:, :, 1:] * m[:, :, 1:]).sum(2, True))
            weight = 2.0 / den
            if family == "h":
                inner = (m[:, :, :1] * v[:, :, :1]
                         - (m[:, :, 1:] * v[:, :, 1:]).sum(2, True))
                v = v - inner / den * (y + m)
                t_sp = boost_spatial(m, v)
            else:
                t_sp = v
        inc = weight * (v - x)
        weight_sum = weight_sum + inc
        mag_sum = mag_sum + weight * (abs_center - t_sp.abs())
        if flip_sum is not None:
            s = flip_signs[:, :, idx][:, :, None, None, None]
            flip_sum = flip_sum + s * weight * (v - x)
    k = 1.0 / 16.0
    z = boost_spatial(m, k * weight_sum) if family == "h" else k * weight_sum
    A = r.abs().flatten(1, 2)
    B = (-r * z).flatten(1, 2)
    Bmag = (abs_center * (k * mag_sum)).flatten(1, 2)
    Bflip = None
    if flip_sum is not None:
        zf = boost_spatial(m, k * flip_sum) if family == "h" else k * flip_sum
        Bflip = (-r * zf).flatten(1, 2)
    return A, B, Bmag, Bflip


def _upsample(x, size=256):
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


class PixelSampler:
    def __init__(self, seed):
        self.g = torch.Generator(device="cpu")
        self.g.manual_seed(int(seed))

    def sample(self, batch, pixels):
        return torch.randint(0, 256 * 256, (batch, pixels), generator=self.g, dtype=torch.int64)


def gather_pixels(t, pix):
    """t: [B,C,H,W]; pix: [B,K] flat spatial indices -> [B*K, C]."""
    b, c, h, w = t.shape
    flat = t.reshape(b, c, h * w)
    k = pix.shape[1]
    idx = pix[:, None, :].expand(b, c, k).to(flat.device)
    out = torch.gather(flat, 2, idx)  # [B,C,K]
    return out.permute(0, 2, 1).reshape(b * k, c)


def build_loaders(root: Path, split: str, num_images: int, batch_size: int,
                  workers: int):
    ops = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
           transforms.ToTensor()]
    list_path = root / "list" / f"{split}.txt"
    names = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    if not names:
        raise SystemExit(f"empty split list: {list_path}")
    n = min(int(num_images), len(names))
    indices = np.unique(np.linspace(0, len(names) - 1, n).round().astype(int)).tolist()
    data = Dataset(file_root=str(root), list_path=str(list_path),
                   transform=transforms.Compose(ops))
    subset = torch.utils.data.Subset(data, indices)
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False,
                                         num_workers=workers, pin_memory=False,
                                         drop_last=False)
    return loader, [names[i] for i in indices]


def standardize(X, mean, std):
    return (X - mean) / std


def fit_logistic(X, y, device, ridge=1e-4, max_iter=200):
    w = torch.zeros(X.shape[1], 1, device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter,
                            tolerance_grad=1e-7, tolerance_change=1e-9,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss = loss + ridge * (w.square().sum())
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y)
    return (w.detach().cpu().flatten().numpy().astype(np.float64),
            float(b.detach().cpu()), float(loss.detach().cpu()))


def make_probe_defs(families):
    defs = [dict(name="logit", blocks=["logit"])]
    for f in families:
        tag = FAMILY_TAG[f]
        A = f"A_{tag}"
        defs.append(dict(name=f"logit_A_{tag}", blocks=["logit", A]))
        defs.append(dict(name=f"logit_A_B_{tag}", blocks=["logit", A, f"B_{tag}"]))
        defs.append(dict(name=f"logit_A_Bmag_{tag}", blocks=["logit", A, f"Bmag_{tag}"]))
        defs.append(dict(name=f"logit_A_Bflip_{tag}", blocks=["logit", A, f"Bflip_{tag}"]))
    return defs


def block_width(block):
    return 1 if block == "logit" else 32


def assemble_probe_matrix(blocks_gathered, blocks):
    return torch.cat([blocks_gathered[b] for b in blocks], dim=1)


class Probe:
    def __init__(self, definition, mean, std, weights, bias):
        self.definition = definition
        self.name = definition["name"]
        self.blocks = definition["blocks"]
        self.mean = mean
        self.std = std
        self.weights = weights
        self.bias = bias
        # standardised coefficients per block for pixel-wise scoring
        offset = 0
        self.coeffs = []
        const = bias
        for b in self.blocks:
            d = block_width(b)
            w = weights[offset:offset + d]
            m = mean[offset:offset + d]
            s = std[offset:offset + d]
            c = w / s
            self.coeffs.append((b, c.astype(np.float32)))
            const -= float((w * m / s).sum())
            offset += d
        self.const = float(const)

    def score_maps(self, maps):
        score = None
        for (b, c), first in zip(self.coeffs, [True] * len(self.coeffs)):
            t = maps[b]
            if t.dim() == 4 and t.shape[1] == 1:
                term = t[:, 0] * float(c[0])
            elif t.dim() == 4 and t.shape[1] == 32:
                w = torch.from_numpy(c).to(t.device).view(1, 32, 1, 1)
                term = (t * w).sum(dim=1)
            elif t.dim() == 4 and t.shape[1] == 33:
                term = (t * torch.from_numpy(c).to(t.device).view(1, 33, 1, 1)).sum(dim=1)
            else:
                raise ValueError(f"unexpected map shape {tuple(t.shape)} for block {b}")
            score = term if score is None else score + term
        return score + self.const


def safe_quantile(values, qs):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [0.0 for _ in qs]
    return [float(x) for x in np.quantile(values, qs)]


def components_of_mask(mask_u8):
    if cv2 is not None:
        _, labels = cv2.connectedComponents(mask_u8, connectivity=4)
        areas = np.bincount(labels.ravel())[1:]
        return labels, areas
    from scipy import ndimage  # pragma: no cover
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    labels, num = ndimage.label(mask_u8, structure=struct)
    areas = np.bincount(labels.ravel())[1:]
    return labels, areas


def small_target_mask(mask_u8, q25):
    labels, areas = components_of_mask(mask_u8)
    if areas.size == 0:
        return np.zeros_like(mask_u8, dtype=bool)
    area_lut = np.concatenate(([0], areas))
    per_pixel_area = area_lut[labels]
    return (labels > 0) & (per_pixel_area < q25)


def ap_score(y, s):
    """Average precision (sklearn semantics) without requiring sklearn."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # distinct thresholds (last index of each tie group)
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], s_sorted.size - 1]
    tp = np.cumsum(y_sorted)[distinct]
    fp = (distinct + 1) - tp
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / max(y_sorted.sum(), 1e-12)
    d_recall = np.diff(np.r_[0.0, recall])
    return float((d_recall * precision).sum())


def threshold_for_recall(y, s, target):
    pos = np.sort(s[y == 1])[::-1]
    if pos.size == 0:
        return None, None
    need = int(math.ceil(target * pos.size))
    need = max(1, min(need, pos.size))
    if target > 0 and need / pos.size < target - 1e-12:
        return None, None
    t = float(pos[need - 1])
    pred = s >= t
    tp = int(((y == 1) & pred).sum())
    recall = tp / pos.size
    return t, recall


def confusion(y, pred):
    tp = int((y & pred).sum())
    fp = int(((~y) & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int(((~y) & (~pred)).sum())
    return tp, fp, fn, tn


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--scale-file", type=Path, required=True)
    parser.add_argument("--dataset", default="",
                        help="dataset name (default: dataset-root basename)")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--train-images", type=int, default=256)
    parser.add_argument("--train-pixels", type=int, default=512)
    parser.add_argument("--val-images", type=int, default=256)
    parser.add_argument("--val-pixels", type=int, default=2048)
    parser.add_argument("--bootstrap", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2333)
    parser.add_argument("--families", default="h,via_o,e")
    parser.add_argument("--buckets", type=int, default=5)
    parser.add_argument("--dump-feature-images", type=int, default=0,
                        help="save feature maps for the first N val images")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dataset_name = args.dataset or args.dataset_root.name
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    for f in families:
        if f not in FAMILIES:
            raise SystemExit(f"unknown family {f!r}; expected subset of {FAMILIES}")
    device = torch.device(args.device)
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    scale, scale_record = load_mid_scale(args.scale_file, dataset_name)

    manifest_path, checkpoint_path = resolve_run_dir(args.run_dir, args.manifest,
                                                     args.checkpoint)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = build_model(manifest, device, args.pretrained)
    load_state(model, checkpoint_path)
    model.eval()
    stage = getattr(getattr(model, "tar", None), "stage2", None)
    if stage is None:
        raise SystemExit("checkpoint model has no tar.stage2 (D0 expects a TAR_ONLY/CG run)")
    captured = {}

    def capture_hook(_module, inputs):
        captured["P"] = inputs[0]
        captured["Q"] = inputs[1]

    hook = stage.register_forward_pre_hook(capture_hook)
    try:
        train_loader, train_names = build_loaders(
            args.dataset_root, "train", args.train_images, args.batch_size,
            args.num_workers)
        val_loader, val_names = build_loaders(
            args.dataset_root, "val", args.val_images, args.batch_size,
            args.num_workers)

        probe_defs = make_probe_defs(families)
        # block storage for train pixel samples
        train_blocks = {}
        train_labels = []
        train_logit_values = []
        train_amp_values = {f: [] for f in families}
        train_areas = []
        train_sampler = PixelSampler(args.seed + 1)
        flip_generator = torch.Generator(device="cpu")
        flip_generator.manual_seed(args.seed + 7)

        t0 = time.time()
        with torch.no_grad():
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                a, b = images[:, :3], images[:, 3:]
                logits = model.forward_logits(a, b)
                L = logits[0]  # [B,1,256,256]
                P, Q = captured["P"], captured["Q"]
                pix = train_sampler.sample(L.shape[0], args.train_pixels)
                gathered = {"logit": gather_pixels(L, pix)}  # [B*K,1]
                amp_vals = {}
                for fam in families:
                    tag = FAMILY_TAG[fam]
                    signs = (torch.randint(0, 2, (P.shape[0], P.shape[1] // 8, 8),
                                           generator=flip_generator,
                                           dtype=torch.int64) * 2 - 1).float()
                    signs = signs.to(device)
                    A, B, Bmag, Bflip = geometry_maps(P, Q, scale, fam,
                                                      flip_signs=signs)
                    gathered[f"A_{tag}"] = gather_pixels(_upsample(A), pix)
                    gathered[f"B_{tag}"] = gather_pixels(_upsample(B), pix)
                    gathered[f"Bmag_{tag}"] = gather_pixels(_upsample(Bmag), pix)
                    gathered[f"Bflip_{tag}"] = gather_pixels(_upsample(Bflip), pix)
                    amp_vals[fam] = gathered[f"A_{tag}"].abs().mean(dim=1)
                for key, value in gathered.items():
                    train_blocks.setdefault(key, []).append(value.cpu())
                y = (labels[:, 0] > 0.5).float().flatten()
                # gather matching labels
                y_flat = labels.flatten(2)  # [B,1,65536]
                pix_gpu = pix.to(device)
                yg = torch.gather(y_flat[:, 0], 1, pix_gpu).reshape(-1)
                train_labels.append((yg > 0.5).cpu())
                train_logit_values.append(gathered["logit"][:, 0].cpu())
                for fam in families:
                    train_amp_values[fam].append(amp_vals[fam].cpu())
                # connected component areas on train GT (numpy, full image)
                lab_np = (labels[:, 0] > 0.5).cpu().numpy().astype(np.uint8)
                for m in lab_np:
                    _, areas = components_of_mask(m)
                    if areas.size:
                        train_areas.extend(areas.tolist())
        train_secs = time.time() - t0
        train_blocks = {k: torch.cat(v, dim=0).numpy().astype(np.float32)
                        for k, v in train_blocks.items()}
        y_train = torch.cat(train_labels).numpy().astype(np.float32)
        rows_train = y_train.shape[0]
        if train_areas:
            small_q25 = float(np.quantile(np.asarray(train_areas, dtype=np.float64), 0.25))
        else:
            small_q25 = float("inf")

        bucket_edges = {}
        logit_all = torch.cat(train_logit_values).numpy().astype(np.float64)
        qs = [i / args.buckets for i in range(1, args.buckets)]
        bucket_edges["logit"] = safe_quantile(logit_all, qs)
        for fam in families:
            amp_all = torch.cat(train_amp_values[fam]).numpy().astype(np.float64)
            bucket_edges[f"amp_{fam}"] = safe_quantile(amp_all, qs)

        # fit probes on train sample
        X_train_device = torch.from_numpy(np.concatenate(
            [train_blocks["logit"]] +
            [train_blocks[k] for k in sorted(train_blocks) if k != "logit"], axis=1))
        block_offsets = {}
        off = 0
        for k in ["logit"] + sorted(k for k in train_blocks if k != "logit"):
            d = block_width(k)
            block_offsets[k] = (off, off + d)
            off += d
        y_train_t = torch.from_numpy(y_train).to(device).view(-1, 1)
        probes = []
        for definition in probe_defs:
            idx = []
            for b in definition["blocks"]:
                lo, hi = block_offsets[b]
                idx.extend(range(lo, hi))
            X = X_train_device[:, idx].to(device)
            mean = X.mean(dim=0).detach().cpu().numpy().astype(np.float32)
            std = X.std(dim=0, unbiased=False).detach().cpu().numpy().astype(np.float32)
            std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
            Xs = (X - torch.from_numpy(mean).to(device)) / torch.from_numpy(std).to(device)
            w, b, loss = fit_logistic(Xs, y_train_t, device)
            if not np.isfinite(w).all() or not math.isfinite(b) or not math.isfinite(loss):
                raise SystemExit(f"probe {definition['name']} fit failed (non-finite)")
            probes.append(Probe(definition, mean, std, w, b))
        print(f"train feature/probe fit done: {rows_train} pixels, "
              f"train_images={len(train_names)}, {time.time() - t0:.1f}s", flush=True)

        # val evaluation
        probe_names = [p.name for p in probes]
        per_image_tp = {n: np.zeros(len(val_names), dtype=np.int64) for n in probe_names}
        per_image_fp = {n: np.zeros(len(val_names), dtype=np.int64) for n in probe_names}
        per_image_fn = {n: np.zeros(len(val_names), dtype=np.int64) for n in probe_names}
        per_image_trans = {n: {c: np.zeros(len(val_names), dtype=np.int64)
                               for c in ("FP_to_TN", "TN_to_FP", "FN_to_TP", "TP_to_FN")}
                           for n in probe_names}
        regions = ("all", "boundary", "interior", "exterior", "small_target",
                   "no_change_images")
        region_counts = {r: {n: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
                             for n in probe_names} for r in regions}
        region_trans = {r: {n: {c: 0 for c in ("FP_to_TN", "TN_to_FP",
                                              "FN_to_TP", "TP_to_FN")}
                            for n in probe_names} for r in regions}
        logit_buckets_counts = {f: [{"probes": {}} for _ in
                                    range(len(bucket_edges["logit"]) + 1)]
                                for f in families}
        amp_buckets_counts = {f: [{"probes": {}} for _ in
                                 range(len(bucket_edges[f"amp_{f}"]) + 1)]
                               for f in families}
        val_scores = {n: [] for n in probe_names}
        val_labels = []
        val_image_ids = []
        val_sampler = PixelSampler(args.seed + 2)
        val_flip_gen = torch.Generator(device="cpu")
        val_flip_gen.manual_seed(args.seed + 9)
        n_image_offset = 0
        dump_dir = None
        if args.dump_feature_images > 0:
            dump_dir = out_dir / "features_sample"
            dump_dir.mkdir(parents=True, exist_ok=True)
            dumped = 0
        t1 = time.time()
        with torch.no_grad():
            for images, labels in val_loader:
                Bsz = images.shape[0]
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                a, b = images[:, :3], images[:, 3:]
                logits = model.forward_logits(a, b)
                L = logits[0]
                P, Q = captured["P"], captured["Q"]
                maps = {"logit": L}
                for fam in families:
                    tag = FAMILY_TAG[fam]
                    signs = (torch.randint(0, 2, (P.shape[0], P.shape[1] // 8, 8),
                                           generator=val_flip_gen,
                                           dtype=torch.int64) * 2 - 1).float().to(device)
                    A, B, Bmag, Bflip = geometry_maps(P, Q, scale, fam,
                                                      flip_signs=signs)
                    maps[f"A_{tag}"] = _upsample(A)
                    maps[f"B_{tag}"] = _upsample(B)
                    maps[f"Bmag_{tag}"] = _upsample(Bmag)
                    maps[f"Bflip_{tag}"] = _upsample(Bflip)
                    if dump_dir is not None and dumped < args.dump_feature_images:
                        for bi in range(min(Bsz, args.dump_feature_images - dumped)):
                            np.savez_compressed(
                                dump_dir / f"{val_names[n_image_offset + bi]}.npz",
                                logit=L[bi].cpu().numpy(),
                                **{f"A_{tag}": A[bi].cpu().numpy(),
                                   f"B_{tag}": B[bi].cpu().numpy(),
                                   f"Bmag_{tag}": Bmag[bi].cpu().numpy(),
                                   f"Bflip_{tag}": Bflip[bi].cpu().numpy()})
                            dumped += 1
                y = (labels[:, 0] > 0.5)  # [B,256,256] bool
                base_pred = L[:, 0] > 0.0
                yf = y.float().unsqueeze(1)
                pix = val_sampler.sample(Bsz, args.val_pixels)
                pix_gpu = pix.to(device)
                gathered = {"logit": gather_pixels(L, pix)}
                for fam in families:
                    tag = FAMILY_TAG[fam]
                    for key in (f"A_{tag}", f"B_{tag}", f"Bmag_{tag}", f"Bflip_{tag}"):
                        gathered[key] = gather_pixels(maps[key], pix)
                sample_labels = torch.gather(yf[:, 0].flatten(1), 1, pix_gpu
                                             ).reshape(-1).cpu().numpy().astype(np.uint8)
                val_labels.append(sample_labels)
                val_image_ids.append(np.repeat(
                    np.arange(n_image_offset, n_image_offset + Bsz), args.val_pixels))
                probe_scores_sample = {}
                # full-pixel probe scores
                score_maps = {}
                for probe in probes:
                    sm = probe.score_maps(maps)
                    score_maps[probe.name] = sm
                    probe_scores_sample[probe.name] = torch.gather(
                        sm.flatten(1), 1, pix_gpu).reshape(-1).cpu().numpy()
                for n in probe_names:
                    val_scores[n].append(probe_scores_sample[n])
                # region masks (full resolution)
                kd = 2 * 2 + 1
                dil = F.max_pool2d(yf, kd, 1, 2) > 0.5
                ero = F.max_pool2d(1.0 - yf, kd, 1, 2) < 0.5
                boundary = dil & ~ero
                interior = ero
                exterior = ~dil
                small_masks = []
                for bi in range(Bsz):
                    mask_u8 = y[bi].cpu().numpy().astype(np.uint8)
                    small_masks.append(small_target_mask(mask_u8, small_q25))
                small = torch.from_numpy(np.stack(small_masks, 0)).to(device)
                no_change = y.flatten(1).sum(dim=1) == 0
                no_change_mask = no_change[:, None, None].expand_as(y)
                region_masks = {"all": torch.ones_like(y), "boundary": boundary,
                                "interior": interior, "exterior": exterior,
                                "small_target": small, "no_change_images": no_change_mask}
                y_cpu = y.cpu().numpy()
                for i in range(Bsz):
                    gi = n_image_offset + i
                    for n in probe_names:
                        pred_i = score_maps[n][i] > 0
                        tp, fp, fn, tn = confusion(y[i], pred_i)
                        per_image_tp[n][gi] = tp
                        per_image_fp[n][gi] = fp
                        per_image_fn[n][gi] = fn
                        b_i = base_pred[i]
                        # transitions from baseline prediction to probe prediction
                        if n != "logit":
                            per_image_trans[n]["FP_to_TN"][gi] = int(
                                ((~y[i]) & b_i & ~pred_i).sum().item())
                            per_image_trans[n]["TN_to_FP"][gi] = int(
                                ((~y[i]) & ~b_i & pred_i).sum().item())
                            per_image_trans[n]["FN_to_TP"][gi] = int(
                                (y[i] & ~b_i & pred_i).sum().item())
                            per_image_trans[n]["TP_to_FN"][gi] = int(
                                (y[i] & b_i & ~pred_i).sum().item())
                for n in probe_names:
                    pred = score_maps[n] > 0
                    for r, mask in region_masks.items():
                        tp = int((mask & y & pred).sum().item())
                        fp = int((mask & ~y & pred).sum().item())
                        fn = int((mask & y & ~pred).sum().item())
                        tn = int((mask & ~y & ~pred).sum().item())
                        d = region_counts[r][n]
                        d["tp"] += tp
                        d["fp"] += fp
                        d["fn"] += fn
                        d["tn"] += tn
                        if n != "logit":
                            tr = region_trans[r][n]
                            tr["FP_to_TN"] += int((mask & ~y & base_pred & ~pred).sum().item())
                            tr["TN_to_FP"] += int((mask & ~y & ~base_pred & pred).sum().item())
                            tr["FN_to_TP"] += int((mask & y & ~base_pred & pred).sum().item())
                            tr["TP_to_FN"] += int((mask & y & base_pred & ~pred).sum().item())
                # logit and amplitude buckets (edges fixed from train)
                logit_edges = torch.tensor(bucket_edges["logit"], device=device,
                                           dtype=torch.float32)
                lb_logit = torch.bucketize(L[:, 0], logit_edges, right=False)
                for fam in families:
                    tag = FAMILY_TAG[fam]
                    amp = maps[f"A_{tag}"].mean(dim=1)
                    edges = torch.tensor(bucket_edges[f"amp_{fam}"], device=device,
                                         dtype=torch.float32)
                    lb_amp = torch.bucketize(amp, edges, right=False)
                    fam_probes = {
                        "logit": "logit",
                        f"A_{tag}": f"logit_A_{tag}",
                        f"B_{tag}": f"logit_A_B_{tag}",
                        f"Bmag_{tag}": f"logit_A_Bmag_{tag}",
                        f"Bflip_{tag}": f"logit_A_Bflip_{tag}",
                    }
                    for bin_idx in range(len(bucket_edges["logit"]) + 1):
                        m = lb_logit == bin_idx
                        if not m.any():
                            continue
                        for label, n in fam_probes.items():
                            pred = score_maps[n] > 0
                            tp = int((m & y & pred).sum().item())
                            fp = int((m & ~y & pred).sum().item())
                            fn = int((m & y & ~pred).sum().item())
                            entry = logit_buckets_counts[fam][bin_idx]["probes"].setdefault(
                                n, {"tp": 0, "fp": 0, "fn": 0})
                            entry["tp"] += tp
                            entry["fp"] += fp
                            entry["fn"] += fn
                    for bin_idx in range(len(bucket_edges[f"amp_{fam}"]) + 1):
                        m = lb_amp == bin_idx
                        if not m.any():
                            continue
                        for label, n in fam_probes.items():
                            pred = score_maps[n] > 0
                            tp = int((m & y & pred).sum().item())
                            fp = int((m & ~y & pred).sum().item())
                            fn = int((m & y & ~pred).sum().item())
                            entry = amp_buckets_counts[fam][bin_idx]["probes"].setdefault(
                                n, {"tp": 0, "fp": 0, "fn": 0})
                            entry["tp"] += tp
                            entry["fp"] += fp
                            entry["fn"] += fn
                n_image_offset += Bsz
        val_secs = time.time() - t1
        print(f"val evaluation done: {n_image_offset} images, {val_secs:.1f}s",
              flush=True)

        y_val_sample = np.concatenate(val_labels)
        img_val_sample = np.concatenate(val_image_ids)
        scores = {n: np.concatenate(val_scores[n]) for n in probe_names}

        # full-pixel confusion metrics
        metrics = {}
        base_tp = region_counts["all"]["logit"]["tp"]
        base_fn = region_counts["all"]["logit"]["fn"]
        target_recall = base_tp / (base_tp + base_fn) if (base_tp + base_fn) else 0.0
        for n in probe_names:
            all_c = region_counts["all"][n]
            p, r, f1 = prf(all_c["tp"], all_c["fp"], all_c["fn"])
            ap = ap_score(y_val_sample, scores[n])
            # same-recall FP on the sampled val pixels
            neg_count = int((y_val_sample == 0).sum())
            t, achieved_recall = threshold_for_recall(y_val_sample, scores[n],
                                                       target_recall)
            if t is None:
                same_recall = dict(threshold=None, achieved_recall=None,
                                    fp_rate=None, fp_per_image=None,
                                    note="target recall not reachable")
            else:
                pred_s = scores[n] >= t
                fp_s = int(((y_val_sample == 0) & pred_s).sum())
                same_recall = dict(
                    threshold=t, achieved_recall=float(achieved_recall),
                    fp_rate=float(fp_s / neg_count) if neg_count else 0.0,
                    fp_per_image=float(fp_s / max(len(val_names), 1)),
                    fp_count_sampled=fp_s,
                    negatives_sampled=neg_count)
            metrics[n] = dict(
                ap=ap, precision=p, recall=r, f1=f1,
                tp=all_c["tp"], fp=all_c["fp"], fn=all_c["fn"], tn=all_c["tn"],
                same_recall_fp=same_recall)

        # per-region metrics
        for r in regions:
            for n in probe_names:
                c = region_counts[r][n]
                p, rc, f1 = prf(c["tp"], c["fp"], c["fn"])
                c["precision"], c["recall"], c["f1"] = p, rc, f1
                if r == "no_change_images":
                    c["fp_rate"] = c["fp"] / max(c["fp"] + c["tn"], 1)

        # paired image-level bootstrap (whole images resampled)
        rng = np.random.default_rng(args.seed + 99)
        n_val = len(val_names)
        image_rows = [np.where(img_val_sample == i)[0] for i in range(n_val)]
        full_tp = {n: per_image_tp[n] for n in probe_names}
        full_fp = {n: per_image_fp[n] for n in probe_names}
        full_fn = {n: per_image_fn[n] for n in probe_names}
        pairs = []
        for fam in families:
            tag = FAMILY_TAG[fam]
            pairs.append(("logit", f"logit_A_{tag}"))
            pairs.append((f"logit_A_{tag}", f"logit_A_B_{tag}"))
            pairs.append((f"logit_A_{tag}", f"logit_A_Bmag_{tag}"))
            pairs.append((f"logit_A_{tag}", f"logit_A_Bflip_{tag}"))
        boot = {f"{a}->{b}": {"ap_diff": [], "f1_diff": []} for a, b in pairs}
        if args.bootstrap > 0:
            for _ in range(args.bootstrap):
                ids = rng.integers(0, n_val, size=n_val)
                rows = np.concatenate([image_rows[i] for i in ids])
                yb = y_val_sample[rows]
                ap_b = {n: ap_score(yb, scores[n][rows]) for n in probe_names}
                w = np.bincount(ids, minlength=n_val)
                f1_b = {}
                for n in probe_names:
                    tp = int((w * full_tp[n]).sum())
                    fp = int((w * full_fp[n]).sum())
                    fn = int((w * full_fn[n]).sum())
                    f1_b[n] = prf(tp, fp, fn)[2]
                for a, b in pairs:
                    boot[f"{a}->{b}"]["ap_diff"].append(ap_b[b] - ap_b[a])
                    boot[f"{a}->{b}"]["f1_diff"].append(f1_b[b] - f1_b[a])
        bootstrap = {}
        for key, values in boot.items():
            entry = {}
            for metric, arr in values.items():
                arr = np.asarray(arr, dtype=np.float64)
                entry[metric] = dict(
                    mean=float(arr.mean()) if arr.size else None,
                    ci95=[float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]
                    if arr.size else None,
                    p_gt_zero=float((arr > 0).mean()) if arr.size else None,
                    n_replicates=int(arr.size))
            bootstrap[key] = entry

        # prepare bucket report
        def bucket_payload(edges, counts):
            out = []
            for i, entry in enumerate(counts):
                probes_out = {}
                for n, c in entry["probes"].items():
                    p, r, f1 = prf(c["tp"], c["fp"], c["fn"])
                    probes_out[n] = dict(tp=c["tp"], fp=c["fp"], fn=c["fn"],
                                         precision=p, recall=r, f1=f1)
                out.append(dict(
                    bin=i,
                    lo=None if i == 0 else edges[i - 1],
                    hi=None if i == len(edges) else edges[i],
                    probes=probes_out))
            return out

        result = dict(
            protocol=manifest.get("protocol"), tar_variant=manifest.get("tar_variant"),
            arm=manifest.get("arm"), manifest=str(manifest_path),
            checkpoint=str(checkpoint_path),
            checkpoint_sha256=None,
            dataset=dataset_name, dataset_root=str(args.dataset_root),
            selection_split="val", test_evaluated=False,
            scale=dict(value=float(scale), record=scale_record),
            fixed_kernel=dict(k="1/16", eta=0.0, alpha=0.0,
                              note="initial TangentRep kernel; deployment fold is identity"),
            families=families,
            feature_layout="A=|r|, B=-r*z (32ch, [group(4), spatial(8)]); "
                           "upsampled bilinear 64->256; baseline logit is the "
                           "primary forward_logits output at 256",
            train=dict(images=len(train_names), pixels_per_image=args.train_pixels,
                       sampled_pixels=int(rows_train),
                       names_head=train_names[:5]),
            val=dict(images=len(val_names), pixels_per_image=args.val_pixels,
                     sampled_pixels=int(y_val_sample.shape[0]),
                     names_head=val_names[:5]),
            small_target=dict(
                definition="4-connected train GT components with area < Q25",
                train_components=int(len(train_areas)), q25=small_q25),
            bucket_edges_from_train=bucket_edges,
            probes={p.name: dict(blocks=p.blocks,
                                 feature_dim=len(p.weights),
                                 logit_standardization=dict(
                                     mean=p.mean.tolist(), std=p.std.tolist()),
                                 weights=p.weights.tolist(), bias=p.bias)
                    for p in probes},
            metrics=metrics,
            regions={r: {n: {k: v for k, v in region_counts[r][n].items()}
                         for n in probe_names} for r in regions},
            transitions={r: {n: region_trans[r][n] for n in probe_names
                             if n != "logit"} for r in regions},
            logit_buckets={f: bucket_payload(bucket_edges["logit"],
                                             logit_buckets_counts[f])
                           for f in families},
            amplitude_buckets={f: bucket_payload(bucket_edges[f"amp_{f}"],
                                                 amp_buckets_counts[f])
                               for f in families},
            bootstrap=dict(n_replicates=args.bootstrap,
                           unit="image (paired, with replacement)",
                           comparisons=bootstrap),
            timing=dict(train_sec=float(train_secs), val_sec=float(val_secs)),
            config=_jsonable(vars(args)) | dict(scale_file=str(args.scale_file)),
            seed=args.seed,
        )
        out_path = args.out
        out_path.write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")

        # per-image CSV with TP/FP/FN and transitions
        csv_path = out_path.with_suffix(".per_image.csv")
        header = ["name", "gt_change_pixels", "no_change_image"]
        for n in probe_names:
            header += [f"{n}:TP", f"{n}:FP", f"{n}:FN"]
        for n in probe_names:
            if n == "logit":
                continue
            for c in ("FP_to_TN", "TN_to_FP", "FN_to_TP", "TP_to_FN"):
                header.append(f"{n}:{c}")
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for i, name in enumerate(val_names):
                n_pos = int(per_image_tp["logit"][i] + per_image_fn["logit"][i])
                row = [name, n_pos, int(n_pos == 0)]
                for n in probe_names:
                    row += [int(per_image_tp[n][i]), int(per_image_fp[n][i]),
                            int(per_image_fn[n][i])]
                for n in probe_names:
                    if n == "logit":
                        continue
                    for c in ("FP_to_TN", "TN_to_FP", "FN_to_TP", "TP_to_FN"):
                        row.append(int(per_image_trans[n][c][i]))
                writer.writerow(row)
        print(f"report written: {out_path}")
        print(json.dumps({n: dict(ap=round(metrics[n]["ap"], 6),
                                  f1=round(metrics[n]["f1"], 6),
                                  precision=round(metrics[n]["precision"], 6),
                                  recall=round(metrics[n]["recall"], 6))
                          for n in probe_names}, indent=2))
    finally:
        hook.remove()


if __name__ == "__main__":
    main()
