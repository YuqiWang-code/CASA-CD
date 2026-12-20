"""Probe Run2 trained weights: attention contribution, decomposition stats, variants.

Run on the server (physical GPU1) with the casacd interpreter.  It never edits
the frozen runtime; it only imports it and writes JSON under the Run2 analysis
directory.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

RUNTIME_MODELS = "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/models"
sys.path.insert(0, RUNTIME_MODELS)

from model.casa_net import CASANet  # noqa: E402
from model.dual_tar import mccd_terms  # noqa: E402
from train_CASA import make_loader  # noqa: E402

CKPT = "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2"
DATA = "/share_datasets/CD"
OUT = "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe"


def lorentz_lift(vector):
    first = torch.sqrt(1.0 + vector.pow(2).sum(dim=-1, keepdim=True))
    return torch.cat((first, vector), dim=-1)


class Confusion:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, pred, target):
        p = pred.bool()
        t = target.bool()
        self.tp += int((p & t).sum())
        self.fp += int((p & ~t).sum())
        self.fn += int((~p & t).sum())
        self.tn += int((~p & ~t).sum())

    def f1(self):
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 0.0


class Hist:
    def __init__(self, bins=200, lo=0.0, hi=1.0):
        self.bins, self.lo, self.hi = bins, lo, hi
        self.pos = torch.zeros(bins, dtype=torch.float64)
        self.neg = torch.zeros(bins, dtype=torch.float64)

    def update(self, score, target):
        idx = ((score.clamp(self.lo, self.hi) - self.lo) / (self.hi - self.lo)
               * (self.bins - 1)).round().long()
        pos = target > 0.5
        self.pos += torch.bincount(idx[pos], minlength=self.bins).double().cpu()
        self.neg += torch.bincount(idx[~pos], minlength=self.bins).double().cpu()

    def sweep(self):
        pos, neg = self.pos, self.neg
        cum_pos = pos.flip(0).cumsum(0).flip(0)
        cum_neg = neg.flip(0).cumsum(0).flip(0)
        tp = cum_pos
        fp = cum_neg
        fn = pos.sum() - tp
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-12)
        i = int(f1.argmax())
        thr = self.lo + (self.hi - self.lo) * i / (self.bins - 1)
        return float(f1[i]), float(thr)

    def f1_at(self, thr):
        idx = int(round((thr - self.lo) / (self.hi - self.lo) * (self.bins - 1)))
        idx = max(0, min(self.bins - 1, idx))
        tp = self.pos[idx:].sum()
        fp = self.neg[idx:].sum()
        fn = self.pos[:idx].sum()
        return float(2 * tp / (2 * tp + fp + fn + 1e-12))


def load_model(arm, dataset, which="best_model.pth", attention_seed=2334):
    model = CASANet(None, arm=arm, attention_seed=attention_seed).cuda().eval()
    state = torch.load(f"{CKPT}/{arm}/{dataset}/{which}", map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing checkpoint tensors: {missing[:5]}")
    if model.attention is not None:
        model.attention.guide = None
    return model


def _center_terms(z0, evidence, size):
    maps = [F.interpolate(e, size=size, mode="bilinear", align_corners=False)
            for e in evidence]
    avg = torch.stack(maps, dim=0).mean(dim=0).float()
    base = z0.float()
    log_weight = -F.softplus(base.detach()) - F.softplus(-base.detach())
    weights = torch.softmax(log_weight.flatten(2), dim=2).view_as(base)
    centroid = (weights * avg).sum(dim=(1, 2, 3), keepdim=True)
    return base, maps, weights, avg, centroid


def _attention_maps(att, m_list, d_list):
    evidence, uniform = [], []
    stats = {k: [] for k in ("entropy", "attn_max", "contrast_abs", "q_norm", "v_norm",
                             "value_abs", "evidence_std")}
    for index in range(att.scales):
        m_hat = att.norm_m[index](m_list[index])
        d_hat = att.norm_d[index](d_list[index])
        u = att.proj_m(m_hat.float()) / 4.0
        v = att.proj_d(d_hat.float()).abs() / 4.0
        batch, _, height, width = u.shape
        q = lorentz_lift(u.flatten(2).transpose(1, 2))
        x = lorentz_lift(v.flatten(2).transpose(1, 2))
        anchors = lorentz_lift(att.anchors[index].float())
        keys, positive, negative = anchors[:, 0], anchors[:, 1], anchors[:, 2]
        qk = (q[..., :1] * keys[:, 0].view(1, 1, -1)
              - torch.einsum("bnd,gd->bng", q[..., 1:], keys[:, 1:]))
        logits = -(qk - 1.0) / att.temperature
        attention = torch.softmax(logits, dim=-1)
        xp_plus = (x[..., :1] * positive[:, 0].view(1, 1, -1)
                   - torch.einsum("bnd,gd->bng", x[..., 1:], positive[:, 1:]))
        xp_minus = (x[..., :1] * negative[:, 0].view(1, 1, -1)
                    - torch.einsum("bnd,gd->bng", x[..., 1:], negative[:, 1:]))
        contrast = (xp_minus - xp_plus) / (xp_minus + xp_plus).clamp_min(1e-6)
        value = (attention * contrast).sum(dim=-1)
        evidence.append(value.view(batch, 1, height, width))
        uniform.append(contrast.mean(dim=-1).view(batch, 1, height, width))
        logp = torch.log_softmax(logits, dim=-1)
        stats["entropy"].append(float((-(attention * logp).sum(dim=-1)).mean()))
        stats["attn_max"].append(float(attention.max(dim=-1).values.mean()))
        stats["contrast_abs"].append(float(contrast.abs().mean()))
        stats["q_norm"].append(float(q[..., 1:].norm(dim=-1).mean()))
        stats["v_norm"].append(float(x[..., 1:].norm(dim=-1).mean()))
        stats["value_abs"].append(float(value.abs().mean()))
        stats["evidence_std"].append(float(value.std()))
    return evidence, uniform, stats


def _decompose_stats(model, pre_feats, post_feats):
    """Local decomposition statistics before coarse-to-fine propagation."""
    out = {}
    local_m, local_d = [], []
    for index, stage in enumerate(model.dual_tar.stages):
        m, d = stage(pre_feats[index], post_feats[index])
        local_m.append(m)
        local_d.append(d)
    # propagation magnitude: compare local d with the actually propagated coarse map
    prop = {}
    propagated = [d.clone() for d in local_d]
    for index in range(2, -1, -1):
        up = F.interpolate(propagated[index + 1], size=local_d[index].shape[-2:],
                           mode="bilinear", align_corners=False)
        local_rms = float(local_d[index].pow(2).mean().sqrt())
        up_rms = float(up.pow(2).mean().sqrt())
        total = local_d[index] + up
        propagated[index] = total
        prop[f"S{index + 1}"] = dict(
            local_rms=local_rms, up_rms=up_rms, total_rms=float(total.pow(2).mean().sqrt()),
            up_over_local=up_rms / max(local_rms, 1e-8),
            cos_local_up=float(F.cosine_similarity(
                local_d[index].flatten(1), up.flatten(1), dim=1).clamp(-1, 1).mean()),
            local_energy_share=float((local_d[index].pow(2).sum()
                                      / total.pow(2).sum().clamp_min(1e-8)).item()),
        )
    prop["S4"] = dict(local_rms=float(local_d[3].pow(2).mean().sqrt()),
                      up_rms=0.0, total_rms=float(local_d[3].pow(2).mean().sqrt()),
                      up_over_local=0.0, cos_local_up=0.0,
                      local_energy_share=1.0)
    out["propagation"] = prop
    out["stream_rms"] = {
        f"S{i + 1}": dict(m=float(local_m[i].pow(2).mean().sqrt()),
                          d=float(local_d[i].pow(2).mean().sqrt()))
        for i in range(4)
    }
    mccd = {}
    for index in (1, 2):
        stage = model.dual_tar.stages[index]
        if not hasattr(stage, "proj_c"):
            continue
        pre, post = pre_feats[index], post_feats[index]
        _, d_raw, p_raw, c_raw, r_raw = mccd_terms(pre, post)
        pc = stage.proj_c(c_raw)
        pr = stage.proj_r(r_raw)
        pd = stage.proj_d(d_raw)
        pp = stage.proj_p(p_raw)
        mccd[f"S{index + 1}"] = dict(
            raw_abs=dict(m=float(mccd_terms(pre, post)[0].abs().mean()),
                         d=float(d_raw.abs().mean()), p=float(p_raw.abs().mean()),
                         c=float(c_raw.abs().mean()), r=float(r_raw.abs().mean())),
            proj_abs=dict(c=float(pc.abs().mean()), r=float(pr.abs().mean()),
                          d=float(pd.abs().mean()), p=float(pp.abs().mean())),
            cos_c_r=float(F.cosine_similarity(pc.flatten(1), pr.flatten(1), dim=1).mean()),
            cos_d_p=float(F.cosine_similarity(pd.flatten(1), pp.flatten(1), dim=1).mean()),
            content_energy_share=float(pc.pow(2).sum() / (pc.pow(2).sum() + pr.pow(2).sum() + 1e-8)),
            difference_energy_share=float(pd.pow(2).sum() / (pd.pow(2).sum() + pp.pow(2).sum() + 1e-8)),
        )
    out["mccd"] = mccd
    return out


def _plain_rerun(model, pre_feats, post_feats):
    """Counterfactual plain mean/diff through the trained MCCD projections."""
    m_list, d_local = [], []
    for index, stage in enumerate(model.dual_tar.stages):
        if index in (1, 2) and hasattr(stage, "plain_control"):
            m, d = stage.plain_control(pre_feats[index], post_feats[index])
        else:
            m, d = stage(pre_feats[index], post_feats[index])
        m_list.append(m)
        d_local.append(d)
    d_list = [d.clone() for d in d_local]
    for index in range(len(d_list) - 2, -1, -1):
        d_list[index] = d_list[index] + F.interpolate(
            d_list[index + 1], size=d_list[index].shape[-2:],
            mode="bilinear", align_corners=False)
    return m_list, d_list


@torch.no_grad()
def probe_split(model, loader, split_name, device, max_batches=0, do_plain=True):
    variants = ["full", "no_evidence", "no_center", "center_x0.25", "center_x0.5",
                "center_x2.0", "center_x4.0", "center_x8.0", "uniform_attention"]
    for s in range(4):
        variants.append(f"scale{s + 1}_only")
    if do_plain and model.arm in ("ALL", "WO_ATTN"):
        variants += ["plain_z0", "plain_full"]
    conf = {v: Confusion() for v in variants}
    hists = {v: Hist() for v in variants}
    ev_hist = Hist(bins=200, lo=-1.0, hi=1.0)
    comb = dict(zx=0.0, zsum=0.0, esum=0.0, zz=0.0, ee=0.0, zt=0.0, et=0.0,
                tsum=0.0, n=0)
    store = dict(
        n_images=0, n_pixels=0,
        logits=dict(z0_abs_sum=0.0, z0_sq_sum=0.0, ec_sq_sum=0.0, cent_sum=0.0,
                    full_abs_sum=0.0),
        attention={k: [0.0] * 4 for k in ("entropy", "attn_max", "contrast_abs",
                                           "q_norm", "v_norm", "value_abs",
                                           "evidence_std")},
        evidence=dict(sum=0.0, abs_sum=0.0, pos_sum=0.0, neg_sum=0.0,
                      pos_count=0, neg_count=0),
        corr=dict(sx=0.0, sy=0.0, sxy=0.0, sxx=0.0, syy=0.0, n=0),
        evidence_centered=dict(abs_sum=0.0),
        decomp={}, n_batches=0,
    )

    def acc_decomp(d):
        for key, val in d.items():
            if key == "propagation":
                store["decomp"].setdefault("propagation", {})
                for sk, sv in val.items():
                    tgt = store["decomp"]["propagation"].setdefault(sk, {})
                    for kk, vv in sv.items():
                        tgt[kk] = tgt.get(kk, 0.0) + vv
            elif key in ("stream_rms", "mccd"):
                tgt = store["decomp"].setdefault(key, {})
                for sk, sv in val.items():
                    t2 = tgt.setdefault(sk, {})
                    for kk, vv in sv.items():
                        if isinstance(vv, dict):
                            t3 = t2.setdefault(kk, {})
                            for k3, v3 in vv.items():
                                t3[k3] = t3.get(k3, 0.0) + v3
                        else:
                            t2[kk] = t2.get(kk, 0.0) + vv

    start = time.time()
    for bi, (image, target) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        image = image.to(device).float()
        target = target.to(device).float()
        a, b = image[:, :3], image[:, 3:]
        pre_feats_all = model.encoder(a)
        post_feats_all = model.encoder(b)
        pre_feats, post_feats = pre_feats_all[1:], post_feats_all[1:]

        decomp = _decompose_stats(model, pre_feats, post_feats)
        acc_decomp(decomp)

        m_list, d_list = model.dual_tar(pre_feats, post_feats)
        evidence, uniform, stats = _attention_maps(model.attention, m_list, d_list)
        for k, vals in stats.items():
            for i, v in enumerate(vals):
                store["attention"][k][i] += v * image.shape[0]

        enhanced = model.fuse(m_list, d_list)
        pyramid = model.decoder.forward_pyramid(enhanced)
        size = a.shape[-2:]
        z0 = F.interpolate(model.head(pyramid[0]), size=size, mode="bilinear",
                           align_corners=False)
        base, maps, weights, avg, centroid = _center_terms(z0, evidence, size)
        _, umaps, uweights, uavg, ucentroid = _center_terms(z0, uniform, size)

        preds = {
            "full": base + avg - centroid,
            "no_evidence": base,
            "no_center": base + avg,
            "center_x0.25": base + 0.25 * (avg - centroid),
            "center_x0.5": base + 0.5 * (avg - centroid),
            "center_x2.0": base + 2.0 * (avg - centroid),
            "center_x4.0": base + 4.0 * (avg - centroid),
            "center_x8.0": base + 8.0 * (avg - centroid),
            "uniform_attention": base + uavg - ucentroid,
        }
        for s in range(4):
            centered_s = (weights * maps[s]).sum(dim=(1, 2, 3), keepdim=True)
            preds[f"scale{s + 1}_only"] = base + maps[s] - centered_s
        if "plain_z0" in variants:
            pm, pd = _plain_rerun(model, pre_feats, post_feats)
            penh = model.fuse(pm, pd)
            ppyr = model.decoder.forward_pyramid(penh)
            pz0 = F.interpolate(model.head(ppyr[0]), size=size, mode="bilinear",
                                align_corners=False)
            pevi, _, _ = _attention_maps(model.attention, pm, pd)
            _, _, _, pavg, pcent = _center_terms(pz0, pevi, size)
            preds["plain_z0"] = pz0
            preds["plain_full"] = pz0 + pavg - pcent

        for name, z in preds.items():
            conf[name].update(z > 0, target)
            hists[name].update(torch.sigmoid(z), target)

        # evidence statistics at input resolution
        pos = target > 0.5
        store["evidence"]["sum"] += float(avg.double().sum())
        store["evidence"]["abs_sum"] += float(avg.abs().double().sum())
        store["evidence"]["pos_sum"] += float(avg[pos].double().sum())
        store["evidence"]["neg_sum"] += float(avg[~pos].double().sum())
        store["evidence"]["pos_count"] += int(pos.sum())
        store["evidence"]["neg_count"] += int((~pos).sum())
        store["evidence_centered"]["abs_sum"] += float((avg - centroid).abs().double().sum())
        ev_hist.update(avg, target)
        ec = avg - centroid
        store["logits"]["z0_abs_sum"] += float(base.abs().double().sum())
        store["logits"]["z0_sq_sum"] += float(base.double().pow(2).sum())
        store["logits"]["ec_sq_sum"] += float(ec.double().pow(2).sum())
        store["logits"]["cent_sum"] += float(centroid.double().sum())
        store["logits"]["full_abs_sum"] += float((base + ec).abs().double().sum())
        zz = base.double()
        ee = ec.double()
        yy = target.double()
        comb["zx"] += float((zz * ee).sum())
        comb["esum"] += float(ee.sum())
        comb["zsum"] += float(zz.sum())
        comb["zz"] += float(zz.pow(2).sum())
        comb["ee"] += float(ee.pow(2).sum())
        comb["zt"] += float((zz * yy).sum())
        comb["et"] += float((ee * yy).sum())
        comb["tsum"] += float(yy.sum())
        comb["n"] += int(yy.numel())

        x = avg.double()
        y = target.double()
        store["corr"]["sx"] += float(x.sum())
        store["corr"]["sy"] += float(y.sum())
        store["corr"]["sxy"] += float((x * y).sum())
        store["corr"]["sxx"] += float((x * x).sum())
        store["corr"]["syy"] += float((y * y).sum())
        store["corr"]["n"] += int(x.numel())
        store["n_images"] += int(image.shape[0])
        store["n_pixels"] += int(target.numel())
        store["n_batches"] += 1
        if bi % 10 == 0:
            print(f"[{split_name}] batch {bi}/{len(loader)} elapsed={time.time()-start:.1f}s",
                  flush=True)

    n_batches = max(store["n_batches"], 1)
    n_images = max(store["n_images"], 1)
    result = dict(
        dataset=split_name, n_images=store["n_images"], n_pixels=store["n_pixels"],
        timeout=time.time() - start,
        attention={k: [v / n_images for v in vals]
                   for k, vals in store["attention"].items()},
        evidence=dict(
            mean=store["evidence"]["sum"] / store["n_pixels"],
            abs_mean=store["evidence"]["abs_sum"] / store["n_pixels"],
            pos_mean=store["evidence"]["pos_sum"] / max(store["evidence"]["pos_count"], 1),
            neg_mean=store["evidence"]["neg_sum"] / max(store["evidence"]["neg_count"], 1),
            centered_abs_mean=store["evidence_centered"]["abs_sum"] / store["n_pixels"],
            auc=ev_hist.sweep()[0],
        ),
        logits=dict(
            z0_abs_mean=store["logits"]["z0_abs_sum"] / store["n_pixels"],
            z0_std=math.sqrt(store["logits"]["z0_sq_sum"] / store["n_pixels"]),
            ec_std=math.sqrt(store["logits"]["ec_sq_sum"] / store["n_pixels"]),
            centroid_mean=store["logits"]["cent_sum"] / store["n_images"],
            full_abs_mean=store["logits"]["full_abs_sum"] / store["n_pixels"],
            ec_ratio=math.sqrt(store["logits"]["ec_sq_sum"]
                               / max(store["logits"]["z0_sq_sum"], 1e-12)),
        ),
        combination=(lambda c: dict(
            corr_z0_target=(c["n"] * c["zt"] - c["zsum"] * c["tsum"])
            / max(math.sqrt(max(c["n"] * c["zz"] - c["zsum"] ** 2, 0.0)
                            * max(c["n"] * c["tsum"] - c["tsum"] ** 2, 0.0)), 1e-12),
            corr_e_target=(c["n"] * c["et"] - c["esum"] * c["tsum"])
            / max(math.sqrt(max(c["n"] * c["ee"] - c["esum"] ** 2, 0.0)
                            * max(c["n"] * c["tsum"] - c["tsum"] ** 2, 0.0)), 1e-12),
            corr_z0_e=(c["n"] * c["zx"] - c["zsum"] * c["esum"])
            / max(math.sqrt(max(c["n"] * c["zz"] - c["zsum"] ** 2, 0.0)
                            * max(c["n"] * c["ee"] - c["esum"] ** 2, 0.0)), 1e-12),
        ))(comb),
        corr=dict(
            r=(lambda c: (c["n"] * c["sxy"] - c["sx"] * c["sy"])
               / max(math.sqrt(max(c["n"] * c["sxx"] - c["sx"] ** 2, 0.0)
                               * max(c["n"] * c["syy"] - c["sy"] ** 2, 0.0)), 1e-12))(
                store["corr"]),
        ),
        decomp={},
        variants={v: dict(
            tp=conf[v].tp, fp=conf[v].fp, fn=conf[v].fn, tn=conf[v].tn,
            f1_05=conf[v].f1(),
            best_f1=hists[v].sweep()[0], best_thr=hists[v].sweep()[1],
            f1_at_03=hists[v].f1_at(0.3), f1_at_07=hists[v].f1_at(0.7),
        ) for v in variants},
    )
    for key, val in store["decomp"].items():
        if key == "propagation":
            result["decomp"][key] = {sk: {kk: vv / n_batches for kk, vv in sv.items()}
                                     for sk, sv in val.items()}
        else:
            out = {}
            for sk, sv in val.items():
                out[sk] = {}
                for kk, vv in sv.items():
                    if isinstance(vv, dict):
                        out[sk][kk] = {k3: v3 / n_batches for k3, v3 in vv.items()}
                    else:
                        out[sk][kk] = vv / n_batches
            result["decomp"][key] = out
    return result


def weight_stats(model):
    out = {}
    if model.attention is not None:
        att = model.attention
        anchors = att.anchors.detach().float()
        out["anchors_norm"] = [float(anchors[i].norm(dim=-1).mean()) for i in range(att.scales)]
        out["anchors_std"] = float(anchors.std())
        out["anchors_euclid_mean"] = [float(anchors[i].pow(2).sum(-1).sqrt().mean()) for i in range(att.scales)]
        out["proj_m_norm"] = float(att.proj_m.weight.detach().float().norm())
        out["proj_d_norm"] = float(att.proj_d.weight.detach().float().norm())
        out["proj_m_absmean"] = float(att.proj_m.weight.detach().float().abs().mean())
        out["proj_d_absmean"] = float(att.proj_d.weight.detach().float().abs().mean())
        out["norm_m_weight"] = [float(att.norm_m[i].weight.detach().float().mean()) for i in range(att.scales)]
        out["norm_d_weight"] = [float(att.norm_d[i].weight.detach().float().mean()) for i in range(att.scales)]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="ALL")
    parser.add_argument("--dataset", default="SYSU-CD-256")
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--out", default="")
    parser.add_argument("--checkpoint", default="best_model.pth")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(args.arm, args.dataset, args.checkpoint)
    report = dict(arm=args.arm, dataset=args.dataset, checkpoint=args.checkpoint,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                  weight_stats=weight_stats(model))
    for split in args.splits.split(","):
        loader = make_loader(Path(f"{DATA}/{args.dataset}"), split,
                             batch_size=args.batch_size, workers=args.workers,
                             seed=2334 + (1 if split == "val" else 2))
        report[split] = probe_split(model, loader, split, device,
                                    max_batches=args.max_batches,
                                    do_plain=(args.arm == "ALL"))
    out_dir = Path(args.out or OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.arm}_{args.dataset}_{args.checkpoint.replace('.pth','')}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    # concise summary
    for split in args.splits.split(","):
        print("=" * 20, args.arm, args.dataset, split)
        print("attention", report[split]["attention"])
        print("evidence", report[split]["evidence"], "corr", report[split]["corr"])
        print("logits", report[split]["logits"], "comb", report[split]["combination"])
        for name, v in report[split]["variants"].items():
            print(f"  {name:20s} F1@0.5={v['f1_05']:.5f} bestF1={v['best_f1']:.5f}@{v['best_thr']:.2f} "
                  f"FP={v['fp']} FN={v['fn']}")
        print("decomp", json.dumps(report[split]["decomp"], indent=1)[:2000])


if __name__ == "__main__":
    main()
