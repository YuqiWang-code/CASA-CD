"""Shared infrastructure for the Run13 pre-Run14 diagnostics.

The module only *reads* frozen runtimes, manifests and checkpoints.  Every
number is produced from the actual model and the real validation split; no
diagnostic path writes into a training directory.

Layout on the server::

    /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/
        inventory/  branch/  discrimination/  geometry/  baseline/  figures/

``DIAG_ROOT`` can be overridden with ``RUN13_DIAG_ROOT`` for local dry runs.
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DATA_ROOT = Path("/share_datasets/CD")
RUN13_ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13")
RUN13_CKPT = Path("/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13")
RUN12R_ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12R")
RUN12R_CKPT = Path("/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12R")
DIAG_ROOT = Path(os.environ.get(
    "RUN13_DIAG_ROOT",
    "/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14"))
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TEXTURE_SEED = 20261201
STRATA = ((1, 16), (17, 64), (65, 256), (257, None))
STRATA_LABELS = ("1-16", "17-64", "65-256", "257+")


# --------------------------------------------------------------------------- #
# runtime / manifest / model
# --------------------------------------------------------------------------- #
def add_runtime(runtime_root):
    """Put one frozen runtree's ``models/`` on ``sys.path`` (one per process)."""
    models = Path(runtime_root) / "models"
    if not models.is_dir():
        raise FileNotFoundError(f"missing frozen models tree: {models}")
    path = str(models)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    return models


def load_manifest(run_dir):
    return json.loads((Path(run_dir) / "run_manifest.json").read_text())


def build_model(manifest, device="cuda"):
    """Rebuild the network exactly as the run manifest describes."""
    from model.casa_net import CASANet
    kwargs = dict(module=manifest["module"], context_seed=manifest["context_seed"],
                  tar_variant=manifest["tar_variant"],
                  decoder_variant=manifest["decoder_variant"])
    if manifest["module"] == "lsd":
        kwargs.update(lsd_geometry=manifest["lsd_geometry"],
                      lsd_detail=manifest["lsd_detail"], lsd_dim=manifest["lsd_dim"])
    model = CASANet(pretrained_path=None, **kwargs)
    model = model.to(device).eval()
    return model


def load_checkpoint(checkpoint_dir, which="best"):
    path = Path(checkpoint_dir)
    if which == "best":
        last = torch.load(path / "last.pth", map_location="cpu", weights_only=False)
        state = last.get("best_state_dict")
        if state is None:
            state = torch.load(path / "best_model.pth", map_location="cpu", weights_only=False)
        record = dict(epoch=last.get("best_epoch"), kind="best",
                      best_f1=last.get("best_f1"), last_epoch=last.get("epoch"),
                      manifest=last.get("manifest"))
        return state, record
    last = torch.load(path / "last.pth", map_location="cpu", weights_only=False)
    record = dict(epoch=last.get("epoch"), kind="last",
                  best_epoch=last.get("best_epoch"), best_f1=last.get("best_f1"))
    return last["state_dict"], record


def load_model(run_dir, checkpoint_dir, which="best", device="cuda"):
    manifest = load_manifest(run_dir)
    model = build_model(manifest, device)
    state, record = load_checkpoint(checkpoint_dir, which)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, manifest, record


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def build_loader(dataset, split="val", batch_size=8, workers=0, train_aug=False):
    import torch.utils.data
    from dataset.dataset import Dataset
    from dataset import casa_transforms as transforms
    root = DATA_ROOT / dataset
    operations = [transforms.Scale(256, 256)]
    if train_aug:
        operations += [transforms.RandomCropResize(8), transforms.RandomFlip(),
                       transforms.RandomRotate90(), transforms.RandomExchange()]
    operations += [transforms.Normalize(MEAN * 2, STD * 2), transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / f"{split}.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(
        data, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, drop_last=False), data.file_list


def _mask_overlay(image, mask):
    rgb = np.clip(image, 0, 1).copy()
    rgb[mask] = 0.5 * rgb[mask] + 0.5 * np.array([1.0, 0.2, 0.2])
    return rgb


def _error_overlay(image, ground_truth, prediction):
    rgb = np.clip(image, 0, 1).copy()
    truth = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    rgb[pred & truth] = np.array([0.0, 0.8, 0.0])
    rgb[pred & ~truth] = np.array([1.0, 0.55, 0.0])
    rgb[~pred & truth] = np.array([0.9, 0.1, 0.9])
    return rgb


def denormalize(image):
    """NCHW normalized 6-channel input -> [0,1] RGB (numpy)."""
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    first = image[:3].cpu().numpy() * std + mean
    second = image[3:].cpu().numpy() * std + mean
    return np.clip(first, 0, 1), np.clip(second, 0, 1)


# --------------------------------------------------------------------------- #
# metrics (numpy accumulators; exact integer counts)
# --------------------------------------------------------------------------- #
def _edge_map(mask):
    """Two-sided morphological boundary of a [B,1,H,W] float mask."""
    padded = F.pad(mask, (1, 1, 1, 1), mode="replicate")
    return (F.max_pool2d(padded, 3, 1) + F.max_pool2d(-padded, 3, 1)) > 0


def _near(edge, kernel, radius):
    if radius == 0:
        return edge
    padded = F.pad(edge.float(), (radius,) * 4, mode="replicate")
    return F.max_pool2d(padded, kernel, 1) > 0


def _mask_boundary(target, radius=1):
    """Torch two-sided morphological boundary (replicate padding)."""
    t = torch.as_tensor(target, dtype=torch.float32)[None, None]
    padded = F.pad(t, (radius,) * 4, mode="replicate")
    kernel = 2 * radius + 1
    return (F.max_pool2d(padded, kernel, 1) + F.max_pool2d(-padded, kernel, 1))[0, 0].numpy()


def region_masks(gt, radius=2):
    """Fixed GT partitions from the plan (256x256, original pixel grid)."""
    gt = np.asarray(gt, dtype=bool)
    boundary1 = _mask_boundary(gt.astype(np.float32), 1) > 0
    boundary2 = _mask_boundary(gt.astype(np.float32), radius) > 0
    return dict(
        gt=gt,
        changed_edge=gt & boundary1,
        changed_interior=gt & ~boundary2,
        near_background=(~gt) & boundary2,
        far_background=(~gt) & ~boundary2,
    )


def texture_gradient(first, second):
    """Grey Sobel magnitude of the two dates ([0,1] CHW or HWC)."""
    if first.ndim == 3 and first.shape[0] == 3:
        first = first.transpose(1, 2, 0)
        second = second.transpose(1, 2, 0)
    grey_a = 0.299 * first[..., 0] + 0.587 * first[..., 1] + 0.114 * first[..., 2]
    grey_b = 0.299 * second[..., 0] + 0.587 * second[..., 1] + 0.114 * second[..., 2]
    out = []
    for grey in (grey_a, grey_b):
        gx = np.zeros_like(grey)
        gy = np.zeros_like(grey)
        gx[:, 1:-1] = grey[:, 2:] - grey[:, :-2]
        gy[1:-1, :] = grey[2:, :] - grey[:-2, :]
        out.append(np.hypot(gx, gy))
    return (out[0] + out[1]) / 2.0


class Counts:
    """TP/FP/FN/TN with NA-safe rates."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def add(self, prediction, target):
        prediction = prediction.astype(bool)
        target = target.astype(bool)
        self.tp += int((prediction & target).sum())
        self.fp += int((prediction & ~target).sum())
        self.fn += int((~prediction & target).sum())
        self.tn += int((~prediction & ~target).sum())

    def add_counts(self, other):
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn

    def rates(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        recall = tp / (tp + fn) if tp + fn else None
        precision = tp / (tp + fp) if tp + fp else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else None)
        oa = (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else None
        iou = tp / (tp + fp + fn) if tp + fp + fn else None
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, recall=recall, precision=precision,
                    f1=f1, oa=oa, iou=iou)


class BoundaryCounts:
    """SpatialMetrics-equivalent boundary / interior counters (batched)."""

    radii = (0, 1, 2, 3)

    def __init__(self):
        self.boundary = np.zeros((len(self.radii), 4), dtype=np.int64)
        self.interior = np.zeros(4, dtype=np.int64)

    def add(self, prediction, target):
        prediction = np.asarray(prediction, dtype=bool)
        target = np.asarray(target, dtype=bool)
        if prediction.ndim == 2:
            prediction, target = prediction[None], target[None]
        p = torch.as_tensor(prediction, dtype=torch.float32)[:, None]
        t = torch.as_tensor(target, dtype=torch.float32)[:, None]
        predicted_edge = _edge_map(p)
        true_edge = _edge_map(t)
        for index, radius in enumerate(self.radii):
            kernel = 2 * radius + 1
            near_truth = _near(true_edge, kernel, radius)
            near_prediction = _near(predicted_edge, kernel, radius)
            self.boundary[index] += np.array([
                int((predicted_edge & near_truth).sum()), int(predicted_edge.sum()),
                int((true_edge & near_prediction).sum()), int(true_edge.sum())])
        interior = ~_edge_map(t)
        self.interior += np.array([
            int((p.bool() & t.bool() & interior).sum()),
            int((p.bool() & ~t.bool() & interior).sum()),
            int((~p.bool() & t.bool() & interior).sum()),
            int((~p.bool() & ~t.bool() & interior).sum())])

    def scores(self):
        def rates(matched_prediction, predicted, matched_truth, positives):
            precision = matched_prediction / predicted if predicted else None
            recall = matched_truth / positives if positives else None
            f1 = (2 * precision * recall / (precision + recall)
                  if precision is not None and recall is not None and precision + recall
                  else 0.0 if positives else None)
            return dict(precision=precision, recall=recall, F1=f1,
                        predicted_pixels=int(predicted), target_pixels=int(positives))

        scores = {f"boundary_{radius}px": rates(*row.tolist())
                  for radius, row in zip(self.radii, self.boundary)}
        tp, fp, fn, tn = self.interior.tolist()
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall
              else 0.0 if tp + fn else None)
        scores["interior"] = dict(precision=precision, recall=recall, F1=f1,
                                  predicted_pixels=int(tp + fp), target_pixels=int(tp + fn))
        return scores


class Histogram:
    """Streaming histogram of non-negative magnitudes (no per-image min-max)."""

    def __init__(self, low=0.0, high=8.0, bins=4096):
        self.low, self.high, self.bins = float(low), float(high), int(bins)
        self.counts = np.zeros(self.bins, dtype=np.int64)
        self.total = 0
        self.total_sum = 0.0
        self.total_square = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.clipped = 0
        self.nonfinite = 0

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        finite = np.isfinite(values)
        self.nonfinite += int((~finite).sum())
        values = values[finite]
        if values.size == 0:
            return
        self.total += int(values.size)
        self.total_sum += float(values.sum())
        self.total_square += float((values * values).sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))
        clipped = np.clip(values, self.low, self.high)
        index = ((clipped - self.low) / (self.high - self.low) * (self.bins - 1)).astype(np.int64)
        self.counts += np.bincount(index, minlength=self.bins)
        self.clipped += int(((values < self.low) | (values > self.high)).sum())

    def _quantile(self, fraction):
        cdf = np.cumsum(self.counts) / max(1, self.total)
        index = int(np.searchsorted(cdf, fraction))
        position = self.low + index / (self.bins - 1) * (self.high - self.low)
        return float(min(position, self.maximum))

    def summary(self):
        if self.total == 0:
            return dict(count=0, mean=None, rms=None, minimum=None, maximum=None,
                        p25=None, p50=None, p75=None, p90=None, p95=None, iqr=None,
                        clipped_fraction=None, nonfinite=self.nonfinite)
        q25, q50, q75 = self._quantile(0.25), self._quantile(0.5), self._quantile(0.75)
        return dict(count=self.total, mean=self.total_sum / self.total,
                    rms=math.sqrt(self.total_square / self.total),
                    minimum=self.minimum, maximum=self.maximum,
                    p25=q25, p50=q50, p75=q75, p90=self._quantile(0.9),
                    p95=self._quantile(0.95), iqr=q75 - q25,
                    clipped_fraction=self.clipped / self.total, nonfinite=self.nonfinite)


try:  # scipy makes the per-image 8-connected labelling ~50x faster
    from scipy import ndimage as _ndimage
    _STRUCTURE = np.ones((3, 3), dtype=bool)
except Exception:  # pragma: no cover - scipy is optional
    _ndimage = None
    _STRUCTURE = None


class FastComponentRecall:
    """Same counters as ``model.metric_tool.ComponentRecall`` via scipy.label."""

    strata = ((1, 16), (17, 64), (65, 256), (257, None))
    labels = ("1-16", "17-64", "65-256", "257+")

    def __init__(self, coverage=0.5):
        self.coverage = coverage
        self.components = np.zeros(4, dtype=np.int64)
        self.detected = np.zeros(4, dtype=np.int64)
        self.gt_pixels = np.zeros(4, dtype=np.int64)
        self.tp_pixels = np.zeros(4, dtype=np.int64)
        self.predicted_pixels = 0
        self.gt_positive_pixels = 0
        self.background_pixels = 0
        self.images = 0

    def update(self, prediction, target):
        predicted = np.asarray(prediction)
        if predicted.dtype.kind == "f":
            predicted = predicted > 0.5
        predicted = predicted.astype(bool)
        truth = np.asarray(target, dtype=bool)
        per_image = []
        bins = np.array([17, 65, 257])
        for index in range(predicted.shape[0]):
            self.images += 1
            labels, count = _ndimage.label(truth[index], structure=_STRUCTURE)
            if count:
                areas = np.bincount(labels.ravel())[1:]
                hits = np.bincount(labels[predicted[index]].ravel(), minlength=count + 1)[1:]
                stratum = np.digitize(areas, bins)
                self.components += np.bincount(stratum, minlength=4)
                self.gt_pixels += np.bincount(stratum, weights=areas, minlength=4).astype(np.int64)
                self.tp_pixels += np.bincount(stratum, weights=hits, minlength=4).astype(np.int64)
                found = hits / areas >= self.coverage
                self.detected += np.bincount(stratum[found], minlength=4)
                total, detected = int(count), int(found.sum())
                covered = int(hits.sum())
            else:
                total = detected = covered = 0
            positive = int(truth[index].sum())
            self.predicted_pixels += int(predicted[index].sum())
            self.gt_positive_pixels += positive
            self.background_pixels += int(truth[index].size - positive)
            per_image.append((total, detected, covered))
        return per_image

    def scores(self):
        def ratio(numerator, denominator):
            return float(numerator) / float(denominator) if denominator else None

        by_area = {label: dict(components=int(components), detected=int(detected),
                               component_recall=ratio(detected, components),
                               gt_pixels=int(pixels), tp_pixels=int(tp),
                               pixel_recall=ratio(tp, pixels))
                   for label, components, detected, pixels, tp in zip(
                       self.labels, self.components, self.detected,
                       self.gt_pixels, self.tp_pixels)}
        total_components, total_detected = int(self.components.sum()), int(self.detected.sum())
        total_pixels, total_tp = int(self.gt_pixels.sum()), int(self.tp_pixels.sum())
        false_positive = self.predicted_pixels - total_tp
        return dict(
            definition=dict(connectivity="8-connected GT components",
                            coverage="predicted pixels / component area",
                            detected_at=self.coverage,
                            strata="GT component area in pixels at 256x256",
                            threshold=0.5),
            images=self.images,
            overall=dict(components=total_components, detected=total_detected,
                         component_recall=ratio(total_detected, total_components),
                         gt_pixels=total_pixels, tp_pixels=total_tp,
                         pixel_recall=ratio(total_tp, total_pixels),
                         predicted_pixels=self.predicted_pixels,
                         gt_positive_pixels=self.gt_positive_pixels),
            by_area=by_area,
            background=dict(fp_pixels=int(false_positive),
                            background_pixels=int(self.background_pixels),
                            fp_rate=ratio(false_positive, self.background_pixels)))


def component_accumulator():
    if _ndimage is not None:
        return FastComponentRecall()
    from model.metric_tool import ComponentRecall
    return ComponentRecall()


@torch.no_grad()
def extract_lsd(res, stem_a, stem_b, d1, geometry=None, detail=None, gate_mode="native",
                low_zero=False, semantic_zero=False):
    """Re-run the frozen local decomposition and expose every intermediate.

    Mirrors ``HRALocalDecomposition.forward`` exactly; the native mode must
    reproduce ``res.forward(...)`` bit for bit (``test_diagnostics.py`` asserts
    it).  ``gate_mode`` and the two zero flags implement the counterfactual
    read-outs from the plan.
    """
    from model.layers.lorentz_ops import spatial_change_split
    z_a, z_b = res.embed(stem_a).float(), res.embed(stem_b).float()
    geom = res.geometry if geometry is None else geometry
    use_detail = res.detail if detail is None else detail
    with torch.autocast(device_type=z_a.device.type, enabled=False):
        low, high = spatial_change_split(z_a, z_b, geom)
    if low_zero:
        low = torch.zeros_like(low)
    if not use_detail:
        high = torch.zeros_like(high)
    evidence = torch.cat((low.abs(), high.abs()), 1).to(res.mix.weight.dtype)
    mix = F.silu(res.mix(evidence))
    local = mix + F.silu(res.local(mix))
    semantic = F.interpolate(res.semantic(d1.float()), size=local.shape[-2:],
                             mode="bilinear", align_corners=False)
    if semantic_zero:
        semantic = torch.zeros_like(semantic)
    gate = 0.25 + 0.75 * torch.sigmoid(res.gate(torch.cat((semantic, local), 1)))
    if gate_mode == "native":
        used_gate = gate
    elif gate_mode == "constant_initial":
        used_gate = torch.full_like(gate, 0.625)
    elif gate_mode == "constant_channel_mean":
        used_gate = gate.mean(dim=(2, 3), keepdim=True).expand_as(gate)
    else:
        raise ValueError(f"unknown gate mode: {gate_mode!r}")
    delta = res.out(used_gate * local)
    update = res.gamma[None, :, None, None] * delta
    return dict(za=z_a, zb=z_b, low=low, high=high, used_high=high,
                evidence=evidence, mix=mix, local=local, semantic=semantic,
                gate=gate, used_gate=used_gate, gated=used_gate * local,
                delta=delta, update=update)


def label_components(mask):
    """Exact 8-connected labelling (row runs + union-find), scipy-compatible."""
    mask = np.asarray(mask, dtype=bool)
    height = mask.shape[0]
    parent = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs = []          # (row, start, stop)
    row_runs = []      # per row: list of run indices
    for y in range(height):
        row = mask[y]
        ids = []
        if row.any():
            padded = np.concatenate(([False], row, [False]))
            edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
            starts, stops = edges[0::2], edges[1::2]
            for start, stop in zip(starts, stops):
                ids.append(len(runs))
                parent.append(len(runs))
                runs.append((y, int(start), int(stop)))
        row_runs.append(ids)
    for y in range(1, height):
        previous, current = row_runs[y - 1], row_runs[y]
        i = j = 0
        while i < len(previous) and j < len(current):
            _, p_start, p_stop = runs[previous[i]]
            _, c_start, c_stop = runs[current[j]]
            if p_start <= c_stop and c_start <= p_stop:
                union(previous[i], current[j])
            if p_stop < c_stop:
                i += 1
            else:
                j += 1
    labels = np.zeros(mask.shape, dtype=np.int32)
    roots = {}
    for index, (y, start, stop) in enumerate(runs):
        root = find(index)
        if root not in roots:
            roots[root] = len(roots) + 1
        labels[y, start:stop] = roots[root]
    areas = np.bincount(labels.ravel())[1:]
    return labels, areas.astype(np.int64)


def component_scores(accumulator):
    """Compact 1-16 component recall and background FP rate for paired tables."""
    scores = accumulator.scores()
    tiny = scores["by_area"]["1-16"]
    return dict(
        tiny_component_recall=tiny["component_recall"],
        tiny_pixel_recall=tiny["pixel_recall"],
        all_component_recall=scores["overall"]["component_recall"],
        background_fp_rate=scores["background"]["fp_rate"],
        by_area=scores["by_area"],
        overall=scores["overall"],
    )


# --------------------------------------------------------------------------- #
# setup
# --------------------------------------------------------------------------- #
def seed_everything(seed=TEXTURE_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup(device=None):
    """Deterministic strict-FP32 diagnostics (TF32 and cudnn benchmark off)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float))


def bootstrap_mean_ci(values, reps=1000, seed=TEXTURE_SEED):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if values.size == 0:
        return dict(mean=None, low=None, high=None, n=0)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(reps, values.size))].mean(axis=1)
    return dict(mean=float(values.mean()), low=float(np.quantile(means, 0.025)),
                high=float(np.quantile(means, 0.975)), n=int(values.size))


def paired_bootstrap(deltas, reps=1000, seed=TEXTURE_SEED):
    """Bootstrap over paired images (same resample for both metrics)."""
    deltas = np.asarray([d for d in deltas if d is not None and np.isfinite(d)], dtype=np.float64)
    if deltas.size == 0:
        return dict(mean=None, low=None, high=None, positive=0, n=0)
    rng = np.random.default_rng(seed)
    means = deltas[rng.integers(0, deltas.size, size=(reps, deltas.size))].mean(axis=1)
    return dict(mean=float(deltas.mean()), low=float(np.quantile(means, 0.025)),
                high=float(np.quantile(means, 0.975)),
                positive=int((deltas > 0).sum()), n=int(deltas.size))


def seed_from(args):
    """Accept --seed, or take it from the arm suffix (E_FULL-2334)."""
    seed = getattr(args, "seed", None)
    if seed is not None:
        return int(seed)
    tail = str(getattr(args, "arm", "")).rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def resolve_run(run_root, arm, dataset):
    run_dir = Path(run_root) / arm / dataset
    if not run_dir.is_dir():
        raise FileNotFoundError(f"missing run directory: {run_dir}")
    return run_dir


def resolve_checkpoint(checkpoint_root, arm, dataset):
    ckpt_dir = Path(checkpoint_root) / arm / dataset
    if not (ckpt_dir / "last.pth").exists() and not (ckpt_dir / "best_model.pth").exists():
        raise FileNotFoundError(f"missing checkpoints: {ckpt_dir}")
    return ckpt_dir


def parse_common(description, extra=None):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-root", default=str(RUN13_ROOT))
    parser.add_argument("--checkpoint-root", default=str(RUN13_CKPT))
    parser.add_argument("--output-dir", default=str(DIAG_ROOT))
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--runtime-root", default=str(RUN13_ROOT / "runtime"),
                        help="frozen runtime whose models/ tree is imported")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0,
                        help="debug only: stop after this many images")
    if extra:
        extra(parser)
    return parser
