# -*- coding: utf-8 -*-
"""D0 frozen-feature geometry probe for the RepH-v9 curved TAR.

Loads a trained ChangeGate (cg) checkpoint, freezes its encoder, extracts the
second-scale (32x32) encoder feature pair, and tests whether per-group geometric
magnitudes of the curved operator are linearly predictive of change:

* T: ``||L||_g`` (geodesic midpoint log difference);
* S: ``||L - Lbar||_g`` (difference to the parallel-transported neighbour mean);
* H: ``||hvec||_g`` (ordered cyclic holonomy applied to L);
* raw: ``||z_A - z_B||_g`` on the locally normalised inputs.

For each feature set a logistic probe is fitted on pixels sampled from the
training split and scored on pixels sampled from the validation split.  The
per-group curvature scales should come from ``calibrate_curved.py`` via
``--curv-calibration``; otherwise a scalar default is used and recorded as
uncalibrated.  The output is a diagnostic JSON, not a model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODELS = Path(__file__).resolve().parent
sys.path.insert(0, str(MODELS))

from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as transforms  # noqa: E402
from model.casa_net import CASANet  # noqa: E402
from model.layers.curved_tar import CurvedTriOp, local_norm  # noqa: E402
from train_CASA import load_curv_calibration  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2
GROUP_DIM = 8
PROTOCOL = "rep_h_v9_curved_d0_probe_v1"
FEATURE_SETS = ("raw", "T", "S", "H", "TSH")


def make_loader(root: Path, split: str, batch_size: int, workers: int):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / f"{split}.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def build_model(checkpoint_path: Path, pretrained: str | None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    manifest = checkpoint.get("manifest", {})
    edge_cfg = manifest.get("edge_supervision")
    edge_cfg = edge_cfg if isinstance(edge_cfg, dict) else {}
    module = manifest.get("module", "none")
    aggregate = manifest.get("aggregate", "lorentz")
    if module != "manifold" or aggregate in (None, "not_used"):
        aggregate = "lorentz"
    model = CASANet(
        pretrained or None,
        module=module,
        context_seed=manifest.get("context_seed", 2333),
        context_heads=manifest.get("context_heads", 1),
        detail_head=manifest.get("detail_head", False),
        detail_target=manifest.get("detail_target", "area"),
        tar_variant=manifest.get("tar_variant", "cg"),
        decoder_variant=manifest.get("decoder_variant", "reparam"),
        support=manifest.get("support", "cell"),
        kv_hierarchy=manifest.get("kv_hierarchy", "flat"),
        freeze_tau=bool(manifest.get("freeze_tau", False)),
        edge_supervision=float(edge_cfg.get("weight", 0.0)) > 0,
        edge_detach=edge_cfg.get("detach", "retrieval"),
        aggregate_mode=aggregate,
        prototype_pooling=manifest.get("prototype_pooling", "euclidean"),
    )
    state = checkpoint.get("best_state_dict")
    if state is None:
        state = checkpoint.get("state_dict")
    if state is None:
        raise KeyError(f"{checkpoint_path}: no best_state_dict/state_dict")
    model.load_state_dict(state)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, manifest


def stage2_operator(calibration, curv_scale, attn, h_mode):
    if calibration is not None:
        scales = load_curv_calibration(calibration)[1]
        source = f"calibration_stage2:{calibration}"
    else:
        scales = [float(curv_scale)] * 4
        source = "default_scalar_uncalibrated"
    op = CurvedTriOp(groups=4, d=GROUP_DIM, s0=scales, curvature="fixed",
                     attn=attn, h_mode=h_mode)
    return op.eval(), scales, source


@torch.no_grad()
def geometry_features(op: CurvedTriOp, P: torch.Tensor, Q: torch.Tensor) -> dict:
    """Per-pixel feature maps for a [N,32,H,W] stage2 input pair."""
    if P.shape != Q.shape or P.shape[1] != 32:
        raise ValueError(f"stage2 features must be [N,32,H,W], got {tuple(P.shape)} and {tuple(Q.shape)}")
    b, _, h, w = P.shape
    pn = local_norm(P).reshape(b, 4, GROUP_DIM, h, w)
    qn = local_norm(Q).reshape(b, 4, GROUP_DIM, h, w)
    parts = op(pn, qn, return_parts=True)
    L = parts["L"]
    T = L.pow(2).sum(dim=2).sqrt()
    S = ((L - parts["Lbar"]).pow(2).sum(dim=2).sqrt()
         if parts.get("Lbar") is not None else torch.zeros_like(T))
    H = (parts["hvec"].pow(2).sum(dim=2).sqrt()
         if parts.get("hvec") is not None else torch.zeros_like(T))
    raw = (pn - qn).pow(2).sum(dim=2).sqrt()
    return {"raw": raw, "T": T, "S": S, "H": H, "TSH": torch.cat((T, S, H), dim=1)}


@torch.no_grad()
def collect_split(model, op, loader, device, max_images: int, pixels: int,
                  seed: int):
    """Return {feature_set: [N,D] CPU tensor}, labels [N], images used."""
    generator = torch.Generator().manual_seed(seed)
    chunks = {name: [] for name in FEATURE_SETS}
    labels_out = []
    seen = 0
    for images, target in loader:
        if seen >= max_images:
            break
        take = min(max_images - seen, images.shape[0])
        images = images[:take].to(device, dtype=torch.float32)
        target = target[:take].to(device, dtype=torch.float32)
        fa = model.encoder(images[:, :3])[2]
        fb = model.encoder(images[:, 3:])[2]
        maps = geometry_features(op, fa, fb)
        hh, ww = maps["T"].shape[-2:]
        labels = F.interpolate(target, size=(hh, ww), mode="nearest")[:, 0]
        index = torch.randint(0, take * hh * ww, (pixels,), generator=generator).to(device)
        labels_out.append(labels.reshape(-1)[index].cpu())
        for name in FEATURE_SETS:
            features = maps[name].permute(0, 2, 3, 1).reshape(take * hh * ww, -1)
            chunks[name].append(features[index].cpu())
        seen += take
    if seen == 0:
        raise RuntimeError("no images were loaded")
    return ({name: torch.cat(chunks[name]) for name in FEATURE_SETS},
            torch.cat(labels_out), seen)


def fit_logistic(X: torch.Tensor, y: torch.Tensor, steps: int = 400, lr: float = 0.1):
    """Fit a standardised pixel-wise logistic probe with deterministic Adam."""
    mu = X.mean(dim=0)
    sd = X.std(dim=0).clamp_min(1e-6)
    xn = (X - mu) / sd
    w = torch.zeros(X.shape[1])
    b = torch.zeros(())
    optimizer = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(xn @ w + b, y)
        loss.backward()
        optimizer.step()
    return {"w": w.detach(), "b": b.detach(), "mu": mu, "sd": sd}


def score_logistic(probe: dict, X: torch.Tensor) -> np.ndarray:
    logits = ((X - probe["mu"]) / probe["sd"]) @ probe["w"] + probe["b"]
    return logits.numpy()


def binary_metrics(y, score) -> dict:
    """AP and AUROC without external dependencies."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n = y.size
    npos = int(y.sum())
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return {"ap": float("nan"), "auroc": float("nan"), "positives": npos, "negatives": nneg}
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / npos
    ap = float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))
    order_asc = np.argsort(score, kind="mergesort")
    sorted_score = score[order_asc]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order_asc[start:end]] = (start + 1 + end) / 2.0
        start = end
    auroc = float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
    return {"ap": ap, "auroc": auroc, "positives": npos, "negatives": nneg}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset", default="")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--curv-calibration", type=Path, default=None)
    parser.add_argument("--curv-scale", type=float, default=0.25)
    parser.add_argument("--curv-attn", choices=("uniform", "hyp", "euc"), default="uniform")
    parser.add_argument("--curv-h-mode", choices=("cyclic", "reverse", "commutator", "both"),
                        default="cyclic")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-images", type=int, default=128)
    parser.add_argument("--val-images", type=int, default=128)
    parser.add_argument("--train-pixels", type=int, default=512)
    parser.add_argument("--val-pixels", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2333)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint is None:
        if args.run_dir is None:
            parser.error("one of --checkpoint or --run-dir is required")
        checkpoint = args.run_dir / "last.pth"
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    device = torch.device(args.device)
    model, manifest = build_model(checkpoint, args.pretrained or None)
    model = model.to(device)
    op, scales, scale_source = stage2_operator(
        args.curv_calibration, args.curv_scale, args.curv_attn, args.curv_h_mode)
    op = op.to(device)
    train_loader = make_loader(args.dataset_root, args.train_split,
                               args.batch_size, args.num_workers)
    val_loader = make_loader(args.dataset_root, args.val_split,
                             args.batch_size, args.num_workers)
    train_X, train_y, train_images = collect_split(
        model, op, train_loader, device, args.train_images, args.train_pixels, args.seed)
    val_X, val_y, val_images = collect_split(
        model, op, val_loader, device, args.val_images, args.val_pixels, args.seed + 1)
    metrics = {}
    for name in FEATURE_SETS:
        probe = fit_logistic(train_X[name], train_y, steps=args.steps)
        metrics[name] = {
            "train": binary_metrics(train_y, score_logistic(probe, train_X[name])),
            "val": binary_metrics(val_y, score_logistic(probe, val_X[name])),
        }
    payload = dict(
        protocol=PROTOCOL,
        checkpoint=str(checkpoint),
        baseline_variant=manifest.get("tar_variant", "cg"),
        dataset=args.dataset or args.dataset_root.name or str(args.dataset_root),
        split_images={"train": train_images, "val": val_images},
        sampled_pixels={"train": int(train_y.numel()), "val": int(val_y.numel())},
        stage=2, feature_size=32, groups=4, group_dim=GROUP_DIM,
        curvature_scales=[float(x) for x in scales],
        curvature_source=scale_source,
        curvature_mode="fixed", curv_attn=args.curv_attn, curv_h_mode=args.curv_h_mode,
        features={"raw": "||zA-zB||_g", "T": "||L||_g",
                  "S": "||L-Lbar||_g", "H": "||hvec||_g",
                  "TSH": "concatenation of T, S, H (3 groups x 4)"},
        metrics=metrics,
        note="Frozen CG encoder stage2 features; logistic probes are fitted on train "
             "pixels and scored on val pixels; AP/AUROC are sample-level diagnostics.",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
