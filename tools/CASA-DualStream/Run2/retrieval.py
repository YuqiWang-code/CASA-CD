"""Compare readout mechanisms at a common random initialization on frozen Run1 features."""
import argparse
import json
import math
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from features import batches, CASANet, DATA, ds, OUT, SEED, WEIGHTS
from train_CASA import loss_function


def evaluate(root, calibration=None):
    model = CASANet(collect_diag=False)
    model.load_state_dict(torch.load(WEIGHTS / root.name / "best_model.pth",
                                    map_location="cpu", weights_only=True))
    model.requires_grad_(False).cuda().eval()
    ctx = model.context
    torch.manual_seed(SEED)
    even = nn.Conv2d(128, 16, 1, bias=False).cuda()
    odd = nn.Conv2d(64, 16, 1, bias=False).cuda()
    grids = ctx.grid_sizes
    totals = {}
    tau = .5

    def predict(m, d):
        feats = model.decoder.forward_pyramid(model.fuse(m, d))
        return model._resize(model.head(feats[0]), (256, 256))

    for step, (a, b, y) in enumerate(batches(root, calibration or "val", 256)):
        m, d = model.dual_tar(model.encoder(a)[1:], model.encoder(b)[1:])
        if not calibration:
            base = predict(m, d)
        queries, km, kh, vm, vd, priors = [], [], [], [], [], []
        for i, grid in enumerate(grids):
            mh, dh = ctx.norm_m[i](m[i]), ctx.norm_d[i](d[i])
            u = torch.cat([even(torch.cat([mh, dh.abs()], 1)), odd(dh)], 1)/math.sqrt(32)
            queries.append(u.flatten(2).transpose(1, 2))
            w, s = ds.class_weights(ctx.guide(dh.abs()).sigmoid(), grid)
            km.append(ds.pool_features(u, w, grid))
            lifted = torch.cat([(1+u.square().sum(1, keepdim=True)).sqrt(), u], 1)
            mean = ds.pool_features(lifted, w, grid)
            den = (mean[:, :, :1].square()-mean[:, :, 1:].square().sum(2, keepdim=True)).sqrt()
            kh.append(mean/den)
            vm.append(ds.pool_features(mh, w, grid)[:, 1::2])
            vd.append(ds.pool_features(dh, w, grid))
            priors.append(s.log()-math.log(grid**2))
        k, h, v_m, v_d, prior = [torch.cat(x, 1) for x in (km, kh, vm, vd, priors)]
        sign = v_d.new_tensor([1., -1.]).repeat(v_d.size(1)//2)
        for variant in ("prior", "euclidean", "lift_mean", "lorentz"):
            if calibration and variant == "prior":
                continue
            out_m, out_d, losses = [], [], []
            for i, q in enumerate(queries):
                tag = variant + "_S" + str(i+1)
                target = F.adaptive_avg_pool2d(y, m[i].shape[-2:]).flatten(1)
                if variant == "prior":
                    score = prior[:, None, :].expand(-1, q.shape[1], -1)
                elif variant == "euclidean":
                    distance = torch.cdist(q, k).square()
                    score = prior[:, None, :] - distance/(2*tau**2)
                else:
                    key = h if variant == "lorentz" else ds.lift(k)
                    distance = ds.geodesic_sq(ds.lift(q).unsqueeze(2), key.unsqueeze(2)).squeeze(2)
                    score = prior[:, None, :] - distance/(2*tau**2)
                if calibration:
                    values = []
                    for temp in TEMPS:
                        s = prior[:, None, :] - distance/(2*temp**2)
                        z = s[:, :, ::2].logsumexp(-1)-s[:, :, 1::2].logsumexp(-1)
                        values.append(F.binary_cross_entropy_with_logits(z, target))
                    totals[tag] = totals.get(tag, 0.) + torch.stack(values).double()
                    continue
                att = score.softmax(-1)
                logit = score[:, :, ::2].logsumexp(-1)-score[:, :, 1::2].logsumexp(-1)
                losses.append(F.binary_cross_entropy_with_logits(logit, target))
                pos = target >= .5
                neg = target == 0
                mass = logit.sigmoid()
                row = torch.stack([pos.sum(), mass[pos].sum(), neg.sum(), mass[neg].sum(),
                                   losses[-1], (mass-mass.mean(dim=1, keepdim=True)).abs().mean()])
                totals[tag] = totals.get(tag, 0.) + row.detach().double()
                r_m = torch.bmm(att[:, :, 1::2], v_m).transpose(1, 2).reshape_as(m[i])
                r_d = torch.bmm(att*sign, v_d).transpose(1, 2).reshape_as(d[i])
                out_m.append(m[i]+.25*r_m)
                out_d.append(d[i]+.25*r_d)
            if calibration:
                continue
            pred = predict(out_m, out_d)
            if variant == "prior":
                prior_pred = pred
            row = torch.stack([(pred-base).abs().mean(), (pred-prior_pred).abs().mean(),
                               ((pred>0)!=(base>0)).float().mean()])
            totals[variant] = totals.get(variant, 0.) + row.detach().double()
            if step == 0 and variant == "lorentz":
                grad = {}
                for tag, loss in (("main", loss_function([pred], y)), ("ret", sum(losses))):
                    g = torch.autograd.grad(loss, (even.weight, odd.weight), retain_graph=tag=="main")
                    grad[tag] = [float(x.norm()) for x in g]
                torch.set_grad_enabled(False)
    if calibration:
        return {tag:(row/(step+1)).tolist() for tag, row in totals.items()}
    result = {"gradient_first_batch":grad}
    for tag, row in totals.items():
        x = row.cpu().tolist()
        if "_S" in tag:
            result[tag] = dict(fg=x[1]/x[0], bg=x[3]/x[2], bce=x[4]/(step+1), spatial_mad=x[5]/(step+1))
        else:
            result[tag] = dict(zip(("mae_bypass", "mae_prior", "flips"), (row/(step+1)).tolist()))
    return result


TEMPS = (.08, .12, .16, .20, .25, .32, .40, .50, .65, .85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["readout", "calibration"], nargs="?", default="readout")
    mode = parser.parse_args().mode
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for name in ("LEVIR", "SYSU"):
        if mode == "calibration":
            with torch.no_grad():
                loss = {s:evaluate(DATA / (name+"-CD-256"), s) for s in ("train", "val")}
            best = {}
            for tag, row in loss["train"].items():
                j = row.index(min(row))
                best[tag] = {"tau":TEMPS[j], "train":row[j], "val":loss["val"][tag][j]}
            results = dict(temps=TEMPS, best=best, losses=loss)
            (OUT / f"{name}_calibration.json").write_text(json.dumps(results, indent=2))
            print(name, best["lorentz_S1"], flush=True)
            continue
        with torch.enable_grad():
            results = evaluate(DATA / (name+"-CD-256"))
        (OUT / f"{name}_retrieval.json").write_text(json.dumps(results, indent=2))
        print(name, results["lorentz"], results["gradient_first_batch"], flush=True)
    print("peak allocated MiB", torch.cuda.max_memory_allocated()/2**20)
