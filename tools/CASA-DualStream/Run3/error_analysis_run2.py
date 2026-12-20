"""Spatial error decomposition of Run2 checkpoints on the test split (GPU1).

Loads the frozen runtime models and Run2 checkpoints, re-runs inference, and
aggregates errors by GT boundary band, distance to GT, GT-component size and
FP/FN component size.  Writes JSON for the Run3 design document.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

RUNTIME_MODELS = "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/models"
sys.path.insert(0, RUNTIME_MODELS)
from model.casa_net import CASANet  # noqa: E402
from train_CASA import make_loader  # noqa: E402

CKPT = "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2"
OUT = "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe"
SIZE_BUCKETS = [(1, 8), (9, 32), (33, 128), (129, 512), (513, 2048), (2049, 10 ** 9)]
DIST_BUCKETS = [(0.0, 1.5), (1.5, 3.5), (3.5, 6.5), (6.5, 1e9)]


def load_model(arm, dataset):
    model = CASANet(None, arm=arm).cuda().eval()
    state = torch.load(f"{CKPT}/{arm}/{dataset}/best_model.pth", map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(missing[:5])
    if model.attention is not None:
        model.attention.guide = None
    return model


def bucket_index(value, buckets):
    for index, (lo, hi) in enumerate(buckets):
        if lo <= value < hi:
            return index
    return len(buckets) - 1


@torch.no_grad()
def analyze(model, loader, device):
    strata = {k: dict(gt=0, pred=0, tp=0, fp=0, fn=0) for k in
              ("gt_band", "gt_interior", "bg_band", "bg_far")}
    size_gt = [[0, 0] for _ in SIZE_BUCKETS]
    fp_dist = [0 for _ in DIST_BUCKETS]
    fn_dist = [0 for _ in DIST_BUCKETS]
    fp_comp_pix = [0 for _ in SIZE_BUCKETS]
    fp_comp_cnt = [0 for _ in SIZE_BUCKETS]
    fn_comp_pix = [0 for _ in SIZE_BUCKETS]
    fn_comp_cnt = [0 for _ in SIZE_BUCKETS]
    gt_comp_cnt = [0 for _ in SIZE_BUCKETS]
    empty = dict(n_images=0, pred_images=0, fp=0)
    nonempty = dict(n_images=0)
    image_f1 = []
    image_fp = []
    image_fn = []
    image_gt = []
    image_pred = []
    totals = dict(tp=0, fp=0, fn=0, tn=0)
    n = 0
    start = time.time()
    for image, target in loader:
        image = image.to(device).float()
        target = target.to(device).float()
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        pred = (logits[0] > 0).cpu().numpy().astype(bool)
        gt = target.cpu().numpy() > 0.5
        for i in range(pred.shape[0]):
            p = pred[i, 0]
            g = gt[i, 0]
            tp = int((p & g).sum())
            fp = int((p & ~g).sum())
            fn = int((~p & g).sum())
            tn = int((~p & ~g).sum())
            totals["tp"] += tp
            totals["fp"] += fp
            totals["fn"] += fn
            totals["tn"] += tn
            n += 1
            # boundary band via 5x5 morphological gradient (2 px each side)
            gt_t = torch.from_numpy(g.astype(np.float32))[None, None].to(device)
            dil = F.max_pool2d(gt_t, 5, 1, 2)
            ero = -F.max_pool2d(-gt_t, 5, 1, 2)
            band = ((dil - ero) > 0.5)[0, 0].cpu().numpy().astype(bool)
            regions = {
                "gt_band": g & band,
                "gt_interior": g & ~band,
                "bg_band": ~g & band,
                "bg_far": ~g & ~band,
            }
            for name, mask in regions.items():
                st = strata[name]
                pred_pos = int((mask & p).sum())
                st["gt"] += int(mask.sum())
                st["pred"] += pred_pos
                if name.startswith("gt"):
                    st["tp"] += pred_pos
                    st["fn"] += int((mask & ~p).sum())
                else:
                    st["fp"] += pred_pos
            # distance transforms
            fp_mask = (p & ~g).astype(np.uint8)
            fn_mask = (g & ~p).astype(np.uint8)
            if fp_mask.any() or not g.any():
                dist_out = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 3)
                for d in dist_out[fp_mask.astype(bool)]:
                    fp_dist[bucket_index(float(d), DIST_BUCKETS)] += 1
            if fn_mask.any():
                dist_in = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3)
                for d in dist_in[fn_mask.astype(bool)]:
                    fn_dist[bucket_index(float(d), DIST_BUCKETS)] += 1
            # GT components
            n_gt, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), 8)
            for c in range(1, n_gt):
                area = int(stats_gt[c, cv2.CC_STAT_AREA])
                b = bucket_index(area, SIZE_BUCKETS)
                comp_mask = labels_gt == c
                size_gt[b][0] += area
                size_gt[b][1] += int((comp_mask & p).sum())
                gt_comp_cnt[b] += 1
            # FP components
            n_fp, labels_fp, stats_fp, _ = cv2.connectedComponentsWithStats(fp_mask, 8)
            for c in range(1, n_fp):
                area = int(stats_fp[c, cv2.CC_STAT_AREA])
                b = bucket_index(area, SIZE_BUCKETS)
                fp_comp_pix[b] += area
                fp_comp_cnt[b] += 1
            n_fn, labels_fn, stats_fn, _ = cv2.connectedComponentsWithStats(fn_mask, 8)
            for c in range(1, n_fn):
                area = int(stats_fn[c, cv2.CC_STAT_AREA])
                b = bucket_index(area, SIZE_BUCKETS)
                fn_comp_pix[b] += area
                fn_comp_cnt[b] += 1
            # per image
            if not g.any():
                empty["n_images"] += 1
                empty["fp"] += fp
                empty["pred_images"] += int(p.any())
                image_f1.append(float("nan"))
            else:
                nonempty["n_images"] += 1
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                image_f1.append(f1)
                image_fp.append(fp)
                image_fn.append(fn)
                image_gt.append(int(g.sum()))
                image_pred.append(int(p.sum()))
        if n % 512 == 0:
            print(f"processed {n} elapsed={time.time()-start:.1f}s", flush=True)
    f1s = np.array([x for x in image_f1 if not np.isnan(x)])
    err = np.array(image_fp, dtype=np.float64) + np.array(image_fn, dtype=np.float64)
    order = np.argsort(-err)
    k = max(1, int(round(0.1 * len(err))))
    total_err = err.sum()
    result = dict(
        images=n, time=time.time() - start,
        totals={k: int(v) for k, v in totals.items()},
        f1=2 * totals["tp"] / max(2 * totals["tp"] + totals["fp"] + totals["fn"], 1),
        strata={name: dict(
            gt=st["gt"], pred_pos=st["pred"],
            recall=st["tp"] / max(st["gt"], 1) if name.startswith("gt") else None,
            pred_rate=st["pred"] / max(st["gt"], 1) if name.startswith("bg") else None,
            fp=st["fp"], fn=st["fn"],
            fp_share=st["fp"] / max(totals["fp"], 1),
            fn_share=st["fn"] / max(totals["fn"], 1),
        ) for name, st in strata.items()},
        size_gt=[dict(lo=lo, hi=hi, gt=size_gt[i][0], tp=size_gt[i][1],
                      recall=size_gt[i][1] / max(size_gt[i][0], 1), comps=gt_comp_cnt[i])
                 for i, (lo, hi) in enumerate(SIZE_BUCKETS)],
        fn_dist=[dict(lo=lo, hi=hi, pixels=fn_dist[i],
                      share=fn_dist[i] / max(sum(fn_dist), 1))
                 for i, (lo, hi) in enumerate(DIST_BUCKETS)],
        fp_dist=[dict(lo=lo, hi=hi, pixels=fp_dist[i],
                      share=fp_dist[i] / max(sum(fp_dist), 1))
                 for i, (lo, hi) in enumerate(DIST_BUCKETS)],
        fp_components=[dict(lo=lo, hi=hi, count=fp_comp_cnt[i], pixels=fp_comp_pix[i],
                            pixel_share=fp_comp_pix[i] / max(sum(fp_comp_pix), 1))
                       for i, (lo, hi) in enumerate(SIZE_BUCKETS)],
        fn_components=[dict(lo=lo, hi=hi, count=fn_comp_cnt[i], pixels=fn_comp_pix[i],
                            pixel_share=fn_comp_pix[i] / max(sum(fn_comp_pix), 1))
                       for i, (lo, hi) in enumerate(SIZE_BUCKETS)],
        empty=empty, nonempty=nonempty,
        image_f1=dict(mean=float(f1s.mean()), p10=float(np.percentile(f1s, 10)),
                      p25=float(np.percentile(f1s, 25)), p50=float(np.percentile(f1s, 50)),
                      p75=float(np.percentile(f1s, 75)), p90=float(np.percentile(f1s, 90)),
                      ge90=float((f1s >= 0.9).mean()), lt50=float((f1s < 0.5).mean())),
        error_concentration=dict(top10_share=float(err[order[:k]].sum() / max(total_err, 1)),
                                 top10_abs=float(err[order[:k]].sum()),
                                 images_with_error=len(err),
                                 median_err=float(np.median(err))),
        fp_total=sum(fp_dist), fn_total=sum(fn_dist),
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="ALL")
    parser.add_argument("--dataset", default="SYSU-CD-256")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model = load_model(args.arm, args.dataset)
    loader = make_loader(Path(f"/share_datasets/CD/{args.dataset}"), "test",
                         batch_size=args.batch_size, workers=args.workers, seed=2336)
    result = analyze(model, loader, device)
    result.update(arm=args.arm, dataset=args.dataset)
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"error_{args.arm}_{args.dataset}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(result, indent=1)[:6000])


if __name__ == "__main__":
    main()
