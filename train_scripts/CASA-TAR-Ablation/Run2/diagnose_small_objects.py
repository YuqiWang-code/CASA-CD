"""Small-object diagnosis for the Run2 TAR ablation (val split only).

The trainer reports whole-image F1 and the stratified spatial diagnostics, but
it does not stratify by connected-component size and it does not report the
background false-positive rate.  The Run2 protocol gates the tiny-object
protection on exactly those two quantities, so this script re-runs the frozen
``best_model.pth`` on the validation list and measures, per (arm, dataset, seed):

* component recall for GT components of 1-16 px (also split 1 / 2-4 / 5-16),
  counting a component as recalled when at least one of its pixels is predicted
  positive at the 0.5 threshold;
* pixel recall inside those same small components;
* background false-positive rate (predicted-positive GT-background pixels over
  all GT-background pixels);
* mean TP/FP/FN per image and the overall F1, so the run can be checked against
  ``result.json`` before the stratified numbers are trusted.

Only the frozen runtime is read: no training, no checkpoint writes, no changes
to the staging tree.  Usage (from the runtime root on the server):

    PYTHONPATH=runtime/models python diagnose_small_objects.py \
        --root /home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run2 \
        --data /share_datasets/CD \
        --checkpoints /share_datasets/yqwang/checkpoints/CASA-CD/CASA-TAR-Ablation/Run2 \
        --out <root>/analysis/small_objects.json

``TARAB_ROOT`` / ``TARAB_DATA`` / ``TARAB_CHECKPOINTS`` are honoured when the
explicit flags are omitted.  Besides the aggregate ``--out`` report, every run
directory receives the ``small_object.json`` that ``compare.py`` reads (schema:
``components.by_area[stratum]`` + ``components.background``); pass
``--no-run-json`` to skip those per-run files.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# variant per arm base, mirroring Run2/config.py: model_options()
ARM_TARS = {"SYMCG": "cg", "DIFF": "diff", "SYMCG_NOGATE": "cg_nogate",
            "SYMCG_NOPROP": "cg_noprop"}


def base_of(arm):
    return arm.rsplit("-", 1)[0]


def seed_of(arm):
    return int(arm.rsplit("-", 1)[1])


def context_options(arm):
    """Same constructor options as Run2/config.py: model_options()."""
    return dict(module="manifold", tar_variant=ARM_TARS[base_of(arm)],
                decoder_variant="reparam", context_seed=seed_of(arm),
                context_heads=1, support="mass", prototype_pooling="lorentz",
                aggregate_mode="lorentz")


def build_model(arm, models_dir, pretrained, device):
    from model.casa_net import CASANet
    model = CASANet(pretrained, **context_options(arm)).to(device)
    model.eval()
    return model


def load_weights(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    return model


def strata_accumulator():
    return {name: dict(components=0, recalled=0, gt_pixels=0, tp=0)
            for name in ("1", "2-4", "5-16", "1-16")}


def update_strata(bucket, truth, prediction):
    """Accumulate component/pixel counts for one image (truth/pred = bool HxW)."""
    count, label_map = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        component = label_map == index
        area = int(component.sum())
        if area < 1 or area > 16:
            continue
        names = ["1-16"]
        if area == 1:
            names.append("1")
        elif area <= 4:
            names.append("2-4")
        else:
            names.append("5-16")
        hit = bool((component & prediction).any())
        for name in names:
            entry = bucket[name]
            entry["components"] += 1
            entry["gt_pixels"] += area
            entry["tp"] += int((component & prediction).sum())
            if hit:
                entry["recalled"] += 1


def evaluate_arm(model, loader, device):
    strata = strata_accumulator()
    tp = fp = fn = tn = 0
    images = 0
    for image, target in loader:
        image = image.to(device).float()
        target = target.to(device).float()
        outputs, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        model.context.collect_diag = False
        if not all(torch.isfinite(x).all() for x in outputs):
            raise FloatingPointError("non-finite evaluation prediction")
        prediction = outputs[0] > 0
        for offset in range(prediction.shape[0]):
            pred = prediction[offset, 0].cpu().numpy().astype(bool)
            truth = target[offset, 0].cpu().numpy().astype(bool)
            update_strata(strata, truth, pred)
            tp += int((pred & truth).sum())
            fp += int((pred & ~truth).sum())
            fn += int((~pred & truth).sum())
            tn += int((~pred & ~truth).sum())
            images += 1
    background = fp + tn
    recall = tp / (tp + fn) if tp + fn else None
    precision = tp / (tp + fp) if tp + fp else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    result = dict(
        images=images,
        f1=f1, precision=precision, recall=recall, iou=tp / (tp + fp + fn) if tp + fp + fn else None,
        per_image=dict(tp=tp / images, fp=fp / images, fn=fn / images),
        background_fp_rate=fp / background if background else None,
        background_pixels=background,
        strata={})
    for name, entry in strata.items():
        pixels = entry["gt_pixels"]
        result["strata"][name] = dict(
            components=entry["components"],
            component_recall=entry["recalled"] / entry["components"] if entry["components"] else None,
            pixel_recall=entry["tp"] / pixels if pixels else None,
            gt_pixels=pixels)
    return result


def run_payload(result):
    """The per-run ``small_object.json`` that prepare.py/compare.py already read.

    Schema (fractions, not percentages; compare.py converts with ``_pp``)::

        {"components": {"by_area": {"1-16": {"component_recall", "pixel_recall",
                                             "detected", "total", "coverage"}},
                        "background": {"fp_rate", "pixels"}}}
    """
    by_area = {}
    for name, entry in result["strata"].items():
        total = entry["components"]
        detected = int(round(entry["component_recall"] * total)) if total else 0
        by_area[name] = dict(component_recall=entry["component_recall"],
                             pixel_recall=entry["pixel_recall"],
                             detected=detected, total=total,
                             coverage=detected / total if total else None)
    return dict(protocol="casa_tar_ablation_run2_small_object_diagnosis_v1",
                split=result.get("split", "val"), threshold=0.5, connectivity=8,
                components=dict(by_area=by_area,
                                background=dict(fp_rate=result["background_fp_rate"],
                                                pixels=result["background_pixels"])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(os.environ.get(
        "TARAB_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run2")))
    parser.add_argument("--data", type=Path, default=Path(os.environ.get(
        "TARAB_DATA", "/share_datasets/CD")))
    parser.add_argument("--checkpoints", type=Path, default=Path(os.environ.get(
        "TARAB_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-TAR-Ablation/Run2")))
    parser.add_argument("--models", type=Path, help="models dir on PYTHONPATH (default: --root/runtime/models)")
    parser.add_argument("--pretrained", type=Path, default=Path(
        "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
    parser.add_argument("--arms", nargs="+",
                        default=["SYMCG-2334", "SYMCG-2335", "DIFF-2334", "DIFF-2335"])
    parser.add_argument("--datasets", nargs="+", default=["SYSU-CD-256", "LEVIR-CD-256"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-run-json", action="store_true",
                        help="do not write the per-run small_object.json that compare.py reads")
    args = parser.parse_args()
    args.models = args.models or args.root / "runtime" / "models"
    sys.path.insert(0, str(args.models))
    from train_CASA import make_loader  # noqa: E402  (needs the runtime models dir on the path)

    device = torch.device(args.device)
    arms = sorted(args.arms, key=lambda name: (list(ARM_TARS).index(base_of(name)), seed_of(name)))
    report = dict(protocol="casa_tar_ablation_run2_small_object_diagnosis_v1",
                  split=args.split, threshold=0.5, connectivity=8,
                  strata_definition="GT connected components of 1-16 px; a component counts "
                                    "as recalled when any of its pixels is predicted positive",
                  checkpoints=str(args.checkpoints), results={})
    for dataset in args.datasets:
        data_root = args.data / dataset
        loader = make_loader(data_root, args.split, batch_size=args.batch_size, workers=args.workers)
        for arm in arms:
            run_dir = args.root / arm / dataset
            checkpoint = args.checkpoints / arm / dataset / "best_model.pth"
            if not checkpoint.is_file():
                print(f"[SKIP] {arm} {dataset}: no {checkpoint.name}", flush=True)
                continue
            model = load_weights(build_model(arm, args.models, args.pretrained, device), checkpoint)
            print(f"[RUN] {arm} {dataset} split={args.split} images={len(loader.dataset)}", flush=True)
            result = evaluate_arm(model, loader, device)
            result["split"] = args.split
            result["checkpoint"] = str(checkpoint)
            report["results"].setdefault(dataset, {})[arm] = result
            if not args.no_run_json:
                (run_dir / "small_object.json").write_text(
                    json.dumps(run_payload(result), indent=2), encoding="utf-8")
            print(f"[DONE] {arm} {dataset} f1={result['f1']:.6f} "
                  f"small_comp_recall={result['strata']['1-16']['component_recall']:.6f} "
                  f"bg_fp={result['background_fp_rate']:.6f}", flush=True)
            del model
            torch.cuda.empty_cache()
    contrasts = {}
    for dataset, by_arm in report["results"].items():
        for seed in (2334, 2335):
            candidate = by_arm.get(f"SYMCG-{seed}")
            reference = by_arm.get(f"DIFF-{seed}")
            if not candidate or not reference:
                continue
            small_c, small_r = candidate["strata"]["1-16"], reference["strata"]["1-16"]
            contrasts[f"{dataset}/{seed}"] = dict(
                seed=seed,
                component_recall_pp=100 * (small_c["component_recall"] - small_r["component_recall"]),
                pixel_recall_pp=100 * (small_c["pixel_recall"] - small_r["pixel_recall"]),
                background_fp_pp=100 * (candidate["background_fp_rate"]
                                        - reference["background_fp_rate"]),
                f1_pp=100 * (candidate["f1"] - reference["f1"]))
    report["contrasts_SYMCG_minus_DIFF"] = contrasts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[WROTE] {args.out}", flush=True)


if __name__ == "__main__":
    main()
