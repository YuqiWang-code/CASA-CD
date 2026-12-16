# -*- coding: utf-8 -*-
"""S0 engineering acceptance for RepH v8 midpoint-TAR runs.

Standalone entry point (independent of the training-time verification, which
only checks the first primary-map image at training time).  On the same real
input batches it compares three networks under strict FP32:

  1. the original trained network (manifest + strictly loaded checkpoint),
  2. the folded deploy network (``switch_to_deploy``),
  3. a deploy-only skeleton rebuilt from the manifest, folded before loading
     and then strictly loaded with the folded state dict (round trip).

For all four supervised levels it records the maximum absolute logit
difference, the maximum absolute probability difference and binary flip counts
at 0.5, together with (truncated) flip positions.  It also records the training
and deploy parameter ledgers, floating buffers, forward timing and CUDA peak
memory, and performs a local float64 fold comparison (<= 1e-12).

Exit code is non-zero when any check fails.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose_midtar import (build_model, load_state, make_loader,  # noqa: E402
                             make_synthetic, resolve_run_dir, split_names)
from model.layers.midpoint_tar import fields, increments  # noqa: E402


def strict_fp32():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def ledger(model):
    return dict(
        params=sum(p.numel() for p in model.parameters()),
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        floating_buffers=sum(t.numel() for t in model.buffers() if t.is_floating_point()),
    )


def _positions(mask_bool, level, base_index, limit):
    idx = mask_bool.nonzero(as_tuple=False)
    out = []
    for row in idx[:limit].tolist():
        i, y, x = int(row[0]), int(row[1]), int(row[2])
        out.append(dict(level=level, image=base_index + i, y=y, x=x))
    return out


@torch.no_grad()
def run_eval(net, loader, device, flip_limit, name):
    net.eval()
    collected = None
    timing = 0.0
    n_samples = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    for images, _ in loader:
        a = images[:, :3].to(device, dtype=torch.float32)
        b = images[:, 3:].to(device, dtype=torch.float32)
        start = time.perf_counter()
        logits, _ = net.forward_logits(a, b, return_aux=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timing += time.perf_counter() - start
        n_samples += images.shape[0]
        current = [x.detach().float().cpu() for x in logits]
        if collected is None:
            collected = [[] for _ in current]
        for bucket, tensor in zip(collected, current):
            bucket.append(tensor)
    outputs = [torch.cat(bucket, 0) for bucket in collected] if collected else []
    return outputs, timing, n_samples


def compare_outputs(reference, candidate, flip_limit):
    levels = len(reference)
    stats = dict(level_logit_max_diff=[], level_prob_max_diff=[],
                 level_flips=[], flips=[], flips_truncated=False)
    offset = 0
    for lvl in range(levels):
        ref = reference[lvl]
        cand = candidate[lvl]
        logit_diff = float((ref - cand).abs().max())
        p_ref = ref.sigmoid()
        p_cand = cand.sigmoid()
        prob_diff = float((p_ref - p_cand).abs().max())
        flip_mask = (p_ref > 0.5) != (p_cand > 0.5)
        flips = int(flip_mask.sum())
        stats["level_logit_max_diff"].append(logit_diff)
        stats["level_prob_max_diff"].append(prob_diff)
        stats["level_flips"].append(flips)
        if flips:
            flat = flip_mask.reshape(flip_mask.shape[0], -1).any(dim=1)
            samples = [int(i) for i in torch.nonzero(flat, as_tuple=False).reshape(-1).tolist()]
            for sample in samples:
                per_sample = flip_mask[sample, 0]
                coords = per_sample.nonzero(as_tuple=False)
                for y, x in coords.tolist():
                    if len(stats["flips"]) >= flip_limit:
                        stats["flips_truncated"] = True
                        break
                    stats["flips"].append(dict(level=lvl, local_index=sample,
                                               y=int(y), x=int(x)))
                if stats["flips_truncated"]:
                    break
            stats["levels_with_flip_images"] = stats.get("levels_with_flip_images", [])
            stats["levels_with_flip_images"].append(
                dict(level=lvl, n_images=len(samples)))
    stats["max_logit_diff_all_levels"] = max(stats["level_logit_max_diff"])
    stats["max_prob_diff_all_levels"] = max(stats["level_prob_max_diff"])
    stats["max_prob_diff_primary"] = stats["level_prob_max_diff"][0]
    stats["total_flips"] = sum(stats["level_flips"])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=0,
                        help="number of batches; 0 iterates the whole split")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=2e-4)
    parser.add_argument("--fp64-tolerance", type=float, default=1e-12)
    parser.add_argument("--fp64-samples", type=int, default=1,
                        help="number of val images for the local float64 fold check; 0 disables")
    parser.add_argument("--flip-limit", type=int, default=50)
    parser.add_argument("--synthetic", action="store_true",
                        help="smoke test only; not a real acceptance run")
    args = parser.parse_args()

    manifest_path, checkpoint_path = resolve_run_dir(args.run_dir, args.manifest,
                                                     args.checkpoint)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_path = args.out or (args.run_dir / "deploy_check.json")
    strict_fp32()
    device = torch.device(args.device)

    model = build_model(manifest, device, args.pretrained)
    load_state(model, checkpoint_path)
    model.eval()
    folded = copy.deepcopy(model).switch_to_deploy().eval()
    train_ledger = ledger(model)
    deploy_ledger = ledger(folded)

    # deploy-only skeleton rebuilt from the manifest, folded before loading
    skeleton = build_model(manifest, torch.device("cpu"), pretrained="none")
    skeleton.switch_to_deploy().eval()
    state = folded.state_dict()
    missing, unexpected = skeleton.load_state_dict(state, strict=False)
    reload_error = None
    if missing or unexpected:
        reload_error = dict(missing=list(missing), unexpected=list(unexpected))
        reload_net = None
    else:
        reload_net = skeleton.to(device).eval()

    if args.synthetic:
        if args.batches <= 0:
            raise SystemExit("--synthetic requires --batches > 0")
        loader = list(make_synthetic(args.batch_size, args.batches))
        names = []
        n_expected = args.batches * args.batch_size
        batches_expected = args.batches
    else:
        if args.dataset_root is None:
            raise SystemExit("--dataset-root is required unless --synthetic is passed")
        limit = None if args.batches == 0 else args.batches * args.batch_size
        loader_obj = make_loader(args.dataset_root, args.batch_size, args.num_workers,
                                 limit, args.split)
        loader = list(loader_obj)
        names = split_names(args.dataset_root, args.split)
        if limit is not None:
            names = names[:limit]
        n_expected = sum(int(images.shape[0]) for images, _ in loader)
        batches_expected = len(loader)

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    # all models are moved to device for FP32 comparisons
    original_out, t_orig, n_orig = run_eval(model, loader, device, args.flip_limit, "original")
    folded_out, t_fold, n_fold = run_eval(folded, loader, device, args.flip_limit, "folded")
    if reload_net is not None:
        reload_out, t_reload, n_reload = run_eval(reload_net, loader, device,
                                                  args.flip_limit, "reloaded")
    else:
        reload_out, t_reload, n_reload = None, 0.0, 0

    peak_alloc = None
    peak_reserved = None
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_alloc = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))

    checks = {}
    fp32_original_folded = compare_outputs(original_out, folded_out, args.flip_limit)
    checks["original_vs_folded"] = fp32_original_folded
    if reload_out is not None:
        checks["original_vs_reloaded"] = compare_outputs(original_out, reload_out,
                                                         args.flip_limit)
        checks["folded_vs_reloaded"] = compare_outputs(folded_out, reload_out,
                                                       args.flip_limit)

    primary_prob = fp32_original_folded["max_prob_diff_primary"]
    all_level_prob = fp32_original_folded["max_prob_diff_all_levels"]
    reload_prob = (checks["original_vs_reloaded"]["max_prob_diff_all_levels"]
                   if reload_out is not None else None)
    frozen_passed = bool(primary_prob <= args.tolerance
                         and all_level_prob <= args.tolerance
                         and reload_net is not None
                         and reload_prob <= args.tolerance)

    # local float64 fold check of the actual midpoint kernel on the stage input
    # captured from real batches (the other re-parameterized layers fold in
    # float32 by design, so the FP64 identity is tested where it is claimed).
    fp64 = None
    if args.fp64_samples > 0:
        stage = getattr(model.tar, "stage2", None)
        if stage is None or not hasattr(stage, "pt") or not hasattr(stage.pt, "eta"):
            fp64 = dict(skipped=True,
                        reason="model has no midpoint-TAR stage2 kernel (e.g. CG control)")
            fp64_passed = True
        else:
            captured = {}

            def capture(module, inputs, output):
                if "pair" not in captured:
                    captured["pair"] = (inputs[0].detach().cpu(),
                                        inputs[1].detach().cpu())

            handle = stage.register_forward_hook(capture)
            try:
                sample_images = torch.cat(
                    [images[:args.fp64_samples] for images, _ in loader[:1]], 0).to(device)
                with torch.no_grad():
                    model.forward_logits(sample_images[:, :3].float(),
                                         sample_images[:, 3:].float())
            finally:
                handle.remove()
            if "pair" not in captured:
                raise SystemExit("failed to capture midpoint stage input")
            P, Q = captured["pair"]
            with torch.no_grad():
                P64, Q64 = P.double(), Q.double()
                norm = lambda x: x / F.avg_pool2d(  # noqa: E731
                    x.abs(), 7, 1, 3).clamp_min(1e-3)
                scale64 = stage.scale.detach().cpu().double()
                m, _, r, R = fields(norm(P64), norm(Q64), scale64,
                                    stage.family)
                z = list(increments(m, r, R, stage.family))
                pt64 = copy.deepcopy(stage.pt).cpu().double().eval()
                folded64 = copy.deepcopy(pt64).switch_to_deploy()
                err = float((pt64(z) - folded64(z)).abs().max())
            fp64 = dict(samples=int(P.shape[0]), family=stage.family,
                        stage_input_shape=list(P.shape), max_abs_diff=err,
                        tolerance=args.fp64_tolerance,
                        eta_alpha_removed=not hasattr(folded64, "eta")
                        and not hasattr(folded64, "alpha"),
                        passed=bool(err <= args.fp64_tolerance))
            fp64_passed = bool(fp64["passed"])
    else:
        fp64_passed = True

    report = dict(
        run_dir=str(args.run_dir), manifest=str(manifest_path),
        checkpoint=str(checkpoint_path),
        manifest_fields={k: manifest.get(k) for k in
                         ("protocol", "arm", "tar_variant", "decoder_variant", "mid_arm",
                          "mid_layer", "mid_scale", "seed", "dataset", "max_steps_requested")},
        split=args.split, synthetic=args.synthetic,
        batches=batches_expected, samples=int(n_orig), names_available=len(names),
        dtype="float32", strict_fp32=True,
        tolerance=args.tolerance,
        ledger=dict(training=train_ledger, deploy=deploy_ledger,
                    params_removed=train_ledger["params"] - deploy_ledger["params"]),
        timing=dict(original_sec=t_orig, folded_sec=t_fold, reloaded_sec=t_reload,
                    samples=int(n_orig)),
        peak_memory=dict(cuda_peak_allocated_bytes=peak_alloc,
                         cuda_peak_reserved_bytes=peak_reserved),
        reload_error=reload_error,
        fp64_fold=fp64,
        checks=checks,
        passed=bool(frozen_passed and fp64_passed),
        policy=f"all four levels: max |p_original - p_folded| <= {args.tolerance}, "
               f"max |p_original - p_reloaded| <= {args.tolerance}, strict reload, "
               f"local fp64 fold <= {args.fp64_tolerance}",
    )
    if names:
        report["names_head"] = names[:5]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "tolerance", "checks", "fp64_fold",
                                             "ledger", "timing", "peak_memory",
                                             "reload_error")}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
