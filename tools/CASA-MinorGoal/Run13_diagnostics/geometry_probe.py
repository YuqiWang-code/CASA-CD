"""Test 3: does the hyperbolic geometry carry independent information?

The probe keeps every weight fixed and only swaps
``spatial_change_split(..., geometry=...)``.  It reports the fixed-weight
predictions for native and counterfactual geometry, the radius distribution of
the embeddings, the E/H divergence and the numerical checks of the closed form
(FP64 reference included).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

AVG3 = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float64) / 16.0


def split_maps(res, z_a, z_b, geometry):
    """Run the frozen split with one explicit geometry (weights untouched)."""
    from model.layers.lorentz_ops import spatial_change_split
    with torch.autocast(device_type=z_a.device.type, enabled=False):
        low, high = spatial_change_split(z_a.float(), z_b.float(), geometry)
    if not res.detail:
        high = torch.zeros_like(high)
    return low, high


def build_update(res, low, high, d1):
    evidence = torch.cat((low.abs(), high.abs()), 1).to(res.mix.weight.dtype)
    local = F.silu(res.mix(evidence))
    local = local + F.silu(res.local(local))
    semantic = F.interpolate(res.semantic(d1.float()), size=local.shape[-2:],
                             mode="bilinear", align_corners=False)
    gate = 0.25 + 0.75 * torch.sigmoid(res.gate(torch.cat((semantic, local), 1)))
    return res.gamma[None, :, None, None] * res.out(gate * local)


def _lift(space):
    return torch.cat((torch.sqrt(1 + space.square().sum(1, keepdim=True)), space), 1)


def _norm2(point):
    return point[:, :1].square() - point[:, 1:].square().sum(1, keepdim=True)


def _centroid(points):
    weights = AVG3.to(points.device)[None, None].expand(points.shape[1], 1, 3, 3)
    padded = F.pad(points, (1, 1, 1, 1), mode="replicate")
    pooled = F.conv2d(padded, weights, groups=points.shape[1])
    return pooled / _norm2(pooled).clamp_min(1e-12).sqrt()


def _normalize(point):
    return point / _norm2(point).clamp_min(1).sqrt()


def _log_map(point, anchor):
    inner = anchor[:, :1] * point[:, :1] - (anchor[:, 1:] * point[:, 1:]).sum(1, keepdim=True)
    xi = (inner - 1).clamp_min(0)
    distance = torch.log1p(xi + torch.sqrt(xi * (xi + 2)))
    ratio = distance / (xi * (xi + 2)).clamp_min(1e-12).sqrt()
    ratio = torch.where(xi < 1e-3, 1 - xi / 3 + 2 * xi ** 2 / 15, ratio)
    return ratio * (point - anchor * inner)


def _parallel_transport(anchor, tangent):
    return tangent[:, 1:] - tangent[:, :1] * anchor[:, 1:] / (1 + anchor[:, :1])


def fp64_checks(z_a, z_b):
    """Explicit FP64 lift / centroid / Log / PT compared with the frozen split."""
    from model.layers.lorentz_ops import spatial_change_split
    sample = min(2, z_a.shape[0])
    a = z_a[:sample].double()
    b = z_b[:sample].double()
    lifted_a = _lift(a)
    lifted_b = _lift(b)
    ca = _centroid(lifted_a)
    cb = _centroid(lifted_b)
    anchor = _normalize((ca + cb) / 2)
    u_low = _log_map(cb, anchor) - _log_map(ca, anchor)
    u_centre = _log_map(lifted_b, anchor) - _log_map(lifted_a, anchor)
    reference_total = _parallel_transport(anchor, u_centre)
    xa = _lift(a)
    xb = _lift(b)
    inner = xa[:, :1] * xb[:, :1] - (a * b).sum(1, keepdim=True)
    xi_raw = inner - 1
    xi = xi_raw.clamp_min(0)
    reference_distance = torch.log1p(xi + torch.sqrt(xi * (xi + 2))).square()

    low, high = spatial_change_split(z_a[:sample].float(), z_b[:sample].float(), "lorentz")
    a32 = z_a[:sample].float().double()
    b32 = z_b[:sample].float().double()
    inner32 = _lift(a32)[:, :1] * _lift(b32)[:, :1] - (a32 * b32).sum(1, keepdim=True)
    xi32 = (inner32 - 1).clamp_min(0)
    distance32 = torch.log1p(xi32 + torch.sqrt(xi32 * (xi32 + 2))).square()
    del a32, b32

    reconstruction = _parallel_transport(anchor, u_low) + _parallel_transport(
        anchor, u_centre - u_low)
    split_total = low.double() + high.double()
    scale = reference_total.flatten(1).norm(dim=1).clamp_min(1e-12)
    reconstruction_error = ((split_total.flatten(1) - reference_total.flatten(1)).norm(dim=1) / scale)
    low_reference = _parallel_transport(anchor, u_low)
    high_reference = _parallel_transport(anchor, u_centre - u_low)
    low_error = ((low.double() - low_reference).flatten(1).norm(dim=1) /
                 low_reference.flatten(1).norm(dim=1).clamp_min(1e-12))
    high_error = ((high.double() - high_reference).flatten(1).norm(dim=1) /
                  high_reference.flatten(1).norm(dim=1).clamp_min(1e-12))
    low64, high64 = spatial_change_split(a, b, "lorentz")
    formula_low = ((low64 - low_reference).flatten(1).norm(dim=1) /
                   low_reference.flatten(1).norm(dim=1).clamp_min(1e-12)).max()
    formula_high = ((high64 - high_reference).flatten(1).norm(dim=1) /
                    high_reference.flatten(1).norm(dim=1).clamp_min(1e-12)).max()
    del low64, high64
    return dict(
        fp64_formula_low_relative_error=float(formula_low),
        fp64_formula_high_relative_error=float(formula_high),
        fp64_vs_fp32_distance_max_rel_error=float(
            ((distance32 - reference_distance).abs() /
             reference_distance.clamp_min(1e-12)).max()),
        negative_xi_ratio=float((xi_raw < 0).double().mean()),
        min_xi=float(xi_raw.min()),
        radius_p50=float(torch.asinh(a.norm(dim=1)).median()),
        centroid_manifold_max_error=float((_norm2(anchor) - 1).abs().max()),
        low_reference_relative_error=float(low_error.max()),
        high_reference_relative_error=float(high_error.max()),
        reconstruction_relative_error=float(reconstruction_error.max()),
        samples=int(xi_raw.numel()))


def main():
    parser = C.parse_common(__doc__)
    args = parser.parse_args()
    args.seed = C.seed_from(args)
    C.seed_everything()
    C.add_runtime(args.runtime_root)
    device = C.setup(args.device)
    run_dir = C.resolve_run(args.run_root, args.arm, args.dataset)
    ckpt_dir = C.resolve_checkpoint(args.checkpoint_root, args.arm, args.dataset)
    model, manifest, record = C.load_model(run_dir, ckpt_dir, args.checkpoint, device)
    torch.set_grad_enabled(False)
    if model.module != "lsd":
        raise SystemExit("geometry probe needs E_FULL or H_FULL")
    res = model.context.residual
    native = res.geometry
    other = "lorentz" if native == "euclidean" else "euclidean"
    out = Path(args.output_dir) / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arm}_{args.seed}_{args.dataset}_{args.checkpoint}"
    loader, files = C.build_loader(args.dataset, "val", args.batch_size, 0)

    counts = {native: C.Counts(), other: C.Counts()}
    boundaries = {native: C.BoundaryCounts(), other: C.BoundaryCounts()}
    components = {native: C.component_accumulator(), other: C.component_accumulator()}
    radius = {name: C.Histogram(high=8.0) for name in
              ("a", "b", "centroid", "changed", "background")}
    divergence = dict(low_relative=[], high_relative=[], low_cosine=[], high_cosine=[])
    numerical = []
    index = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        a, b = images[:, :3], images[:, 3:]
        pyramid, _, stem, stem_a, stem_b = model._decode(a, b)
        base = model._resize(model.head(pyramid[0]), stem.shape[-2:])
        fine = model.fine.head_in(base, stem)
        z_a, z_b = res.embed(stem_a).float(), res.embed(stem_b).float()
        maps = {geometry: split_maps(res, z_a, z_b, geometry) for geometry in (native, other)}
        for geometry, (low, high) in maps.items():
            update = build_update(res, low, high, pyramid[0])
            logits = base + model.fine.head_out(fine + update.to(fine.dtype))
            prob = model._resize(logits, targets.shape[-2:]).sigmoid()
            truth = targets[:, 0]
            counts[geometry].add(prob.cpu().numpy()[:, 0] > 0.5, truth.cpu().numpy() > 0.5)
            boundaries[geometry].add(prob.cpu().numpy()[:, 0] > 0.5, truth.cpu().numpy() > 0.5)
            components[geometry].update(prob[:, 0].cpu().numpy() > 0.5, truth.cpu().numpy() > 0)
        # radius of the shared embeddings (Lorentz time component)
        for name, z in (("a", z_a), ("b", z_b)):
            radius[name].add(torch.asinh(z.norm(dim=1)).cpu().numpy())
        gt = F.interpolate(targets[:, :1].float(), size=z_a.shape[-2:], mode="nearest")[:, 0] > 0.5
        normalised = torch.asinh(z_a.norm(dim=1)).cpu().numpy()
        gt_numpy = gt.cpu().numpy()
        radius["changed"].add(normalised[gt_numpy])
        radius["background"].add(normalised[~gt_numpy])
        low_e, high_e = maps["euclidean"]
        low_h, high_h = maps["lorentz"]
        for left, right, keys in ((low_e, low_h, ("low_relative", "low_cosine")),
                                  (high_e, high_h, ("high_relative", "high_cosine"))):
            difference = (left - right).flatten(1).norm(dim=1)
            reference = left.flatten(1).norm(dim=1)
            divergence[keys[0]].extend((difference / reference.clamp_min(1e-8)).cpu().tolist())
            divergence[keys[1]].extend(
                F.cosine_similarity(left.flatten(1), right.flatten(1), dim=1).cpu().tolist())
        if not numerical:
            numerical.append(fp64_checks(z_a, z_b))
        index += images.shape[0]
        if (index // max(1, images.shape[0])) % 10 == 0:
            print(f"[geometry] {tag} {index}/{len(files)} images", flush=True)
        if args.limit and index >= args.limit:
            break

    rows = []
    for geometry in (native, other):
        score = counts[geometry].rates()
        spatial = boundaries[geometry].scores()
        comp = components[geometry].scores()
        rows.append(dict(arm=args.arm, seed=args.seed, dataset=args.dataset,
                         checkpoint=args.checkpoint, geometry=geometry,
                         native=(geometry == native), images=index,
                         f1=score["f1"], recall=score["recall"], precision=score["precision"],
                         bf1_2px=spatial["boundary_2px"]["F1"],
                         tiny_component_recall=comp["by_area"]["1-16"]["component_recall"],
                         tiny_pixel_recall=comp["by_area"]["1-16"]["pixel_recall"],
                         background_fp_rate=comp["background"]["fp_rate"]))
    C.write_csv(out / f"fixed_weight_{tag}.csv", rows)

    radius_rows = [dict(arm=args.arm, seed=args.seed, dataset=args.dataset,
                        checkpoint=args.checkpoint, group=name, **radius[name].summary())
                   for name in radius]
    C.write_csv(out / f"radius_{tag}.csv", radius_rows)
    C.write_json(out / f"numerical_{tag}.json", dict(
        checks=numerical, pair=dict(native=native, counterfactual=other),
        divergence=dict(
            low_relative_mean=float(np.mean(divergence["low_relative"])),
            high_relative_mean=float(np.mean(divergence["high_relative"])),
            low_cosine_mean=float(np.mean(divergence["low_cosine"])),
            high_cosine_mean=float(np.mean(divergence["high_cosine"])))))
    C.write_json(out / f"summary_{tag}.json", dict(
        tag=tag, images=index, native=native, record=record, metrics=rows))
    print(f"[geometry] {tag} native={native} f1_native={rows[0]['f1']:.4f} "
          f"f1_swapped={rows[1]['f1']:.4f} "
          f"low_rel={np.mean(divergence['low_relative']):.3f} "
          f"high_rel={np.mean(divergence['high_relative']):.3f}")


if __name__ == "__main__":
    main()
