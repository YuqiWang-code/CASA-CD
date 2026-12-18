"""Frozen RGB feature probes and Run1 validation interventions, no test access."""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "models"))
from train_CASA import make_loader
from model.mobilenet_v2 import mobilenet_v2
from model.casa_net import CASANet
from model.layers import dual_stream_context as ds

DATA = Path("/share_datasets/CD")
PRETRAIN = "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"
WEIGHTS = Path("/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run1/FULL")
OUT = Path("results")
SEED = 2334


def batches(root, split, count, seed=SEED):
    # Use validation preprocessing on both splits, without changing the file lists.
    dataset = make_loader(root, "val", workers=0).dataset
    names = (root / "list" / (split + ".txt")).read_text().split()
    indices = np.random.default_rng(seed).permutation(len(names))[:count]
    dataset.file_list = [names[i] for i in indices]
    for field, folder in zip(("pre_images", "post_images", "gts"), ("A", "B", "label")):
        setattr(dataset, field, [str(root / folder / n) for n in dataset.file_list])
    (OUT / f"{root.name}_{split}_{count}_{seed}.txt").write_text("\n".join(dataset.file_list))
    for image, y in torch.utils.data.DataLoader(dataset, batch_size=8, num_workers=3):
        a, b = image.cuda().chunk(2, dim=1)
        yield a, b, y.cuda().float()


def descriptors(a, b, y, rng):
    n, c, h, w = a.shape
    count = min(128, h*w)
    idx = torch.rand((n, h*w), device=a.device, generator=rng).topk(count).indices
    def sample(x):
        return x.flatten(2).gather(2, idx[:, None].expand(-1, x.size(1), -1)).transpose(1, 2).reshape(n*count, -1)
    target = sample(F.adaptive_avg_pool2d(y, h))
    shift = torch.quantile((a-b).flatten(2), .5, dim=2)
    shift = shift[:, None, :].expand(-1, count, -1).reshape(n*count, c)
    a, b = sample(a), sample(b)
    def common(x, z):
        return x.minimum(z).relu() - (-x).minimum(-z).relu()
    m, d = (a+b)*.5, a-b
    u, v = a-shift*.5, b+shift*.5
    # Each parity-preserving feature is made invariant to swapping dates for a linear reader.
    return torch.cat([target, m, d.abs(), common(a, b), (a.abs()-b.abs()).abs(),
                      common(u, v), (u.abs()-v.abs()).abs(), (u-v).abs(),
                      (a*b<0).float().mean(1, keepdim=True)], 1).cpu().numpy()


def readout(train, val, stability=False):
    # A signed difference itself has zero linear signal if the order is randomized.
    # Absolute values retain even evidence. Report AP at majority-labelled cells.
    c = (train.shape[1]-2)//7
    y = train[:, 0].astype(np.float64)
    area = val[:, 0]
    label = area >= .5
    out = dict(positive=int(label.sum()), n=len(val))
    for tag, mask in (("bg", area == 0), ("fg", label)):
        m, d, cm, _, adj, _, dc = np.split(val[mask, 1:-1], 7, axis=1)
        out[tag] = dict(flip=float(val[mask, -1].mean()),
                        common_energy=float((cm**2).sum()/(m**2).sum()),
                        adj_energy=float((adj**2).sum()/(m**2).sum()),
                        residual_energy=float((dc**2).sum()/(d**2).sum()))
    def ap(scores):
        order = np.argsort(-scores)
        hit = label[order].cumsum()
        return float((hit/(np.arange(len(hit))+1))[label[order]].mean())
    out["ap"] = {}
    designs = {"mean":[0,1], "min":[2,1], "polar":[0,1,3], "mccd":[2,1,3],
               "robust":[4,1,5], "center_only":[4,6,5], "parallel":[2,1,3,6]}
    if stability:
        designs = {"mean":[0,1], "mccd":[2,1,3], "polar":[0,1,3], "recover":[0,1,3,7],
                   "offset":[0,1,3,6], "both":[0,1,3,7,6]}
    for name, blocks in designs.items():
        def design(t):
            parts = list(np.split(t[:, 1:-1], 7, axis=1))
            parts.append(parts[0]-parts[2])
            return np.concatenate([parts[i] for i in blocks], 1).astype(np.float64)
        x = design(train)
        mu, scale = x.mean(0), x.std(0).clip(1e-5)
        x -= mu
        x /= scale
        gram = x.T @ x
        gram.flat[::len(gram)+1] += .01*len(x)
        coef = np.linalg.solve(gram, x.T @ (y-y.mean()))
        out["ap"][name] = ap((design(val)-mu) @ (coef/scale))
    return out


def probe(model, root, seed=SEED, stability=False):
    samples = []
    for split, count in (("train", 512), ("val", 384)):
        rng = torch.Generator(device="cuda").manual_seed(seed+len(samples))
        usable = slice(2, 4) if stability else slice(1, None)
        groups = [[] for _ in range(2 if stability else 4)]
        for a, b, y in batches(root, split, count, seed):
            for group, feature in zip(groups, model(torch.cat([a, b]))[usable]):
                group.append(descriptors(*feature.chunk(2), y, rng))
        samples.append([np.concatenate(g) for g in groups])
    return [readout(t, v, stability) for t, v in zip(*samples)]


def summarize_bank(ctx, m, d, aux, y):
    keys, support, empty = [], [], []
    values = {}
    for i, (mi, di, logits, grid) in enumerate(zip(m, d, aux["guide_logits"], ctx.grid_sizes)):
        target = F.adaptive_avg_pool2d(y, logits.shape[-2:])
        w, s = ds.class_weights(logits.sigmoid(), grid)
        key = ds.pool_features(ctx.norm_d[i](di), w, grid)
        fraction = ds.pool_features(target, w, grid)[..., 0][:, ::2]
        absent = F.adaptive_max_pool2d(target, grid).flatten(1) == 0
        present = ~absent
        cover = F.adaptive_avg_pool2d(target, grid).flatten(1)
        sparse = present & (cover < .10)
        values[f"S{i+1}"] = torch.stack([s[:, ::2].sum(), (s[:, ::2]*absent).sum(),
                                        (fraction*present).sum(), present.sum(),
                                        (fraction*sparse).sum(), sparse.sum(), (cover*sparse).sum()])
        keys.append(key)
        support.append(s)
        empty.append(absent)
    # Read the exact Run1 D-stream scores for every fourth query in both axes at S1.
    k = F.linear(torch.cat(keys, 1), ctx.proj_k_d.weight[:, :, 0, 0]).unsqueeze(2)
    q = ctx.proj_q_d(ctx.norm_d[0](d[0]))[:, :, 1::4, 1::4].flatten(2).transpose(1, 2).unsqueeze(2)
    scale = math.sqrt(ctx.head_dim)
    dist = ds.geodesic_sq(ds.lift(q/scale), ds.lift(k/scale))
    tau = F.softplus(ctx.raw_temperature_d)*ctx.scale_log_temperature_d[0].exp()
    scores = -dist/(2*tau.square()) + torch.cat(support, 1).clamp_min(ctx.eps).log()[:, None, None]
    scores += ctx._bias_tokens(ctx.scale_bias_d, 0)[None, None]
    att = scores.softmax(-1).squeeze(2)
    target = F.adaptive_avg_pool2d(y, d[0].shape[-2:])[:, :, 1::4, 1::4].flatten(1)
    pos_mass = att[:, :, ::2].sum(-1)
    empty_mass = (att[:, :, ::2]*torch.cat(empty, 1)[:, None]).sum(-1)
    for name, select in (("fg",target>=.5), ("bg",target==0)):
        values[name] = torch.stack([select.sum(), (pos_mass*select).sum(), (empty_mass*select).sum(),
                                    (att.amax(-1)*select).sum()])
    return values


def intervention(root):
    model = CASANet(collect_diag=False)
    model.load_state_dict(torch.load(WEIGHTS / root.name / "best_model.pth",
                                     map_location="cpu", weights_only=True))
    model.cuda().eval()
    ctx = model.context
    counts, banks, effects = {}, {}, []
    def decode(m, d):
        return model._resize(model.head(model.decoder.forward_pyramid(model.fuse(m, d))[0]), (256, 256))
    original = ds.geodesic_sq
    def chord(q, k):
        x, z = q[..., 1:], k[..., 1:]
        return (x.square().sum(-1, keepdim=True) + z.square().sum(-1).transpose(1, 2)[:, None]
                -2*torch.einsum("bphd,bqhd->bphq", x, z)).clamp_min(0)
    for a, b, y in batches(root, "val", None):
        m, d = model.dual_tar(model.encoder(a)[1:], model.encoder(b)[1:])
        mo, do, aux = ctx(m, d, return_aux=True)
        vals = summarize_bank(ctx, m, d, aux, y)
        for key, value in vals.items():
            banks[key] = banks.get(key, 0.) + value.double()
        effects.append([float(aux["dual_geom"]["sep_violation_frac"]), float(aux["dual_geom"]["cos2_mean"])])
        try:
            ds.geodesic_sq = chord
            me, de, _ = ctx(m, d)
        finally:
            ds.geodesic_sq = original
        logit = decode(mo, do)
        for arm, pred in (("full", logit), ("no_m", decode(m, do)), ("no_d", decode(mo, d)),
                          ("bypass", decode(m, d)), ("euclid", decode(me, de)),
                          ("swap", decode(mo, [-x for x in do]))):
            p = pred > 0
            target = y > .5
            neg = ~target.flatten(1).any(-1)
            v = torch.stack([(p & target).sum(), (p & ~target).sum(), (~p & target).sum(),
                             (p != (logit > 0)).sum(), (pred-logit).abs().sum(dtype=torch.float64),
                             (neg & p.flatten(1).any(-1)).sum(), neg.sum(), p[neg].sum()])
            counts[arm] = counts.get(arm, 0.) + v.double()
    metrics = {}
    for tag, row in counts.items():
        tp, fp, fn, flips, delta, negfp, neg, fp_empty = row.tolist()
        metrics[tag] = dict(tp=tp, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn), flips=flips,
                            abs_delta_sum=delta, empty=neg, empty_with_fp=negfp, fp_empty=fp_empty)
    return dict(metrics=metrics, bank_sums={k:v.tolist() for k,v in banks.items()},
                geom_batch_means=np.mean(effects,0).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["readout", "attention", "stability"])
    task = parser.parse_args().task
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    with torch.inference_mode():
        if task == "stability":
            enc = mobilenet_v2(str(PRETRAIN)).cuda().eval()
            for dsname in ("LEVIR", "WHU", "SYSU", "CDD"):
                root = DATA / (dsname+"-CD-256")
                result = {seed:probe(enc, root, seed, True) for seed in (2334, 2335, 2336)}
                (OUT / f"{dsname}_stability.json").write_text(json.dumps(result, indent=2))
                print(dsname, "stability", flush=True)
        elif task == "readout":
            enc = mobilenet_v2(str(PRETRAIN)).cuda().eval()
            for dsname in ("LEVIR", "WHU", "SYSU", "CDD"):
                root = DATA / (dsname+"-CD-256")
                result = probe(enc, root)
                (OUT / f"{dsname}_probe.json").write_text(json.dumps(result, indent=2))
                print(dsname, "probe", flush=True)
        else:
            for dsname in ("LEVIR", "SYSU"):
                result = intervention(DATA / (dsname+"-CD-256"))
                (OUT / f"{dsname}_run1.json").write_text(json.dumps(result, indent=2))
                print(dsname, "Run1 val", result["metrics"]["full"], flush=True)
    print("peak allocated MiB", torch.cuda.max_memory_allocated()/2**20)
