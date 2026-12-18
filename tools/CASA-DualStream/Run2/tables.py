"""Export the Run2 fixed-width projection and readback tables (section 2.4 and 6.2-6.4)."""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

WIDTH_SEEDS = (2334, 2335, 2336)
READBACK_SEEDS = (2334, 2335, 2336)
OUT = Path("results")
SEED = 2334
WIDTH_SCHEMES = (
    ("m64|d64", (("m", 64),), (("d", 64),)),
    ("m64|d32,p32", (("m", 64),), (("d", 32), ("p", 32))),
    ("C64|d32,p32", (("C", 64),), (("d", 32), ("p", 32))),
    ("m32,R32|d32,p32", (("m", 32), ("R", 32)), (("d", 32), ("p", 32))),
    ("C48,R16|d32,p32", (("C", 48), ("R", 16)), (("d", 32), ("p", 32))),
    ("C32,R32|d64", (("C", 32), ("R", 32)), (("d", 64),)),
    ("C32,R32|d32,p16,d16", (("C", 32), ("R", 32)), (("d", 32), ("p", 16), ("d", 16))),
    ("C32,R32|d32,p16,d0_16", (("C", 32), ("R", 32)), (("d", 32), ("p", 16), ("d0", 16))),
    ("C32,R32|d32,p32", (("C", 32), ("R", 32)), (("d", 32), ("p", 32))),
)

READBACK_ROWS = ("bypass", "add_pos", "add_posneg", "convex_full", "convex_same")
READBACK_LABELS = {
    "bypass": "完全旁路",
    "add_pos": "全尺度相加，只加正类",
    "add_posneg": "全尺度相加，加正类且扣负类",
    "convex_full": "全尺度同类凸组合",
    "convex_same": "本尺度同类凸组合",
}


def _width_lines(summary):
    lines = [
        "| 偶流输入 | 奇流输入 | LEVIR | SYSU | WHU | CDD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, even_spec, odd_spec in WIDTH_SCHEMES:
        def fmt(spec):
            return ",".join(f"{k}{w}" for k, w in spec)
        cells = []
        for dsname in ("LEVIR", "SYSU", "WHU", "CDD"):
            r = summary[dsname][name]
            cells.append(f"{r['S2']:.2f} / {r['S3']:.2f}")
        lines.append("| " + fmt(even_spec) + " | " + fmt(odd_spec) + " | "
                     + " | ".join(cells) + " |")
    return lines


def _write_widths_report(out_dir, summary):
    lines = [
        "# §2.4 固定 64 通道投影的岭回归 AP（S2 / S3，AP×100）",
        "",
        "三组投影初值 2334/2335/2336 的均值；每格为 S2 / S3。原始逐种子数值见 `*_widths.json`。",
        "",
        *_width_lines(summary),
        "",
    ]
    (out_dir / "widths_tables.md").write_text("\n".join(lines), encoding="utf-8")


def _pair_rows(seed):
    p = seed["pair"]
    return {
        "FP → TN（纠正误报）": p["fp_corrected"],
        "TN → FP（新增误报）": p["fp_new"],
        "误报净变化": p["fp_net"],
        "TP → FN（新增漏检）": p["tp_to_fn"],
        "FN → TP（恢复漏检）": p["fn_to_tp"],
        "漏检净变化": p["fn_net"],
        "高色差背景纠正 / 新增误报": (p["hc_fp_corrected"], p["hc_fp_new"]),
        "S1 前景能量下降比例": p["s1_fg_dec_frac"],
        "S1 背景能量下降比例": p["s1_bg_dec_frac"],
    }


def _write_readback_report(out_dir, results):
    datasets = ("LEVIR", "SYSU")
    seeds = ("2334", "2335", "2336")
    out = [
        "# §6.2–6.4 图内原型读回干预导出表",
        "",
        "固定 τ=0.20、η=0.25；投影种子 2334/2335/2336。"
        "固定阈值 0.5；等召回以完全旁路在 0.5 阈值下检出的真变化像素数为 K。"
        "原始数值见 `LEVIR_readback.json` / `SYSU_readback.json`。",
        "",
        "## §6.2 固定种子 2334 的成对干预",
        "",
        "| 指标（像素或比例） | LEVIR | SYSU |",
        "|---|---:|---:|",
    ]
    row_maps = {d: _pair_rows(results[d]["seeds"]["2334"]) for d in datasets}
    for label in row_maps["LEVIR"]:
        vals = []
        for d in datasets:
            v = row_maps[d][label]
            if isinstance(v, tuple):
                vals.append(f"{v[0]} / {v[1]}")
            elif label.startswith("S1"):
                vals.append(f"{v * 100:.4f}%" if "背景" in label else f"{v * 100:.3f}%")
            else:
                vals.append(str(v))
        out.append(f"| {label} | " + " | ".join(vals) + " |")
    out += [
        "",
        "## §6.2 三种子汇总（误报净变化 / 漏检净变化）",
        "",
        "| 数据集 | 种子 | FP 净变化 | FN 净变化 | 高色差背景纠正 / 新增 | 前景能量下降 | 背景能量下降 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in datasets:
        for s in seeds:
            p = results[d]["seeds"][s]["pair"]
            out.append(
                f"| {d} | {s} | {p['fp_net']} | {p['fn_net']} | "
                f"{p['hc_fp_corrected']} / {p['hc_fp_new']} | "
                f"{p['s1_fg_dec_frac'] * 100:.3f}% | {p['s1_bg_dec_frac'] * 100:.4f}% |")
    out += [
        "",
        "## §6.3 固定阈值 FP / FN（像素，五法 × 三种子）",
        "",
        "| 读回方式 | LEVIR 2334 | LEVIR 2335 | LEVIR 2336 | SYSU 2334 | SYSU 2335 | SYSU 2336 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in READBACK_ROWS:
        cells = []
        for d in datasets:
            for s in seeds:
                r = results[d]["seeds"][s]["fixed"][k]
                cells.append(f"{r['fp']} / {r['fn']}")
        out.append(f"| {READBACK_LABELS[k]} | " + " | ".join(cells) + " |")
    out += [
        "",
        "## §6.4 等召回 FP（三种子）",
        "",
        "| 等召回 FP；LEVIR / SYSU 各按 2334 / 2335 / 2336 排列 | LEVIR | SYSU |",
        "|---|---:|---:|",
    ]
    for k in READBACK_ROWS:
        cells = []
        for d in datasets:
            cells.append(" / ".join(
                str(results[d]["seeds"][s]["equal_recall"]["rows"][k]["fp"]) for s in seeds))
        out.append(f"| {READBACK_LABELS[k]} | " + " | ".join(cells) + " |")
    out += [""]
    (out_dir / "readback_tables.md").write_text("\n".join(out), encoding="utf-8")


def _sample_batches(root, split, count, seed=SEED):
    """Deterministic subset matching features.batches, also yielding filenames."""
    from features import make_loader

    dataset = make_loader(root, "val", workers=0).dataset
    names = (root / "list" / (split + ".txt")).read_text().split()
    indices = np.random.default_rng(seed).permutation(len(names))[:count]
    dataset.file_list = [names[i] for i in indices]
    for field, folder in zip(("pre_images", "post_images", "gts"), ("A", "B", "label")):
        setattr(dataset, field, [str(root / folder / n) for n in dataset.file_list])
    (OUT / f"{root.name}_{split}_{count}_{seed}.txt").write_text("\n".join(dataset.file_list))
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False,
                                        num_workers=0, pin_memory=False)
    for batch_idx, (image, target) in enumerate(loader):
        names_batch = dataset.file_list[batch_idx * 8:(batch_idx + 1) * 8]
        yield image.cuda(), target.cuda().float(), names_batch


def _sample(x, idx):
    n = x.shape[0]
    count = idx.shape[1]
    return (x.flatten(2).gather(2, idx[:, None].expand(-1, x.size(1), -1))
            .transpose(1, 2).reshape(n * count, -1))


def _common(a, b):
    return a.minimum(b).relu() - (-a).minimum(-b).relu()


def _collect_width_components(enc, root, split, count, rng_seed, seed):
    rng = torch.Generator(device="cuda").manual_seed(rng_seed)
    bags = {2: {k: [] for k in ("m", "C", "R", "d", "p", "d0")},
            3: {k: [] for k in ("m", "C", "R", "d", "p", "d0")}}
    targets = {2: [], 3: []}
    with torch.inference_mode():
        for image, target, _ in _sample_batches(root, split, count, seed):
            a, b = image[:, :3], image[:, 3:]
            out = enc(torch.cat((a, b), dim=0))
            for layer in (2, 3):
                x = out[layer]
                n, c, h, w = x.shape[0] // 2, x.shape[1], x.shape[2], x.shape[3]
                pre, post = x.chunk(2, dim=0)
                cnt = min(128, h * w)
                idx = torch.rand((n, h * w), device=x.device, generator=rng).topk(cnt).indices
                a_s, b_s = _sample(pre, idx), _sample(post, idx)
                d_full = pre - post
                shift = torch.quantile(d_full.flatten(2), 0.5, dim=2)
                shift = shift[:, None, :].expand(-1, cnt, -1).reshape(n * cnt, c)
                m = (a_s + b_s) * 0.5
                d = a_s - b_s
                c_comp = _common(a_s, b_s)
                parts = dict(m=m, C=c_comp, R=m - c_comp, d=d, p=a_s.abs() - b_s.abs(),
                             d0=d - shift)
                for key, value in parts.items():
                    bags[layer][key].append(value)
                y_s = _sample(F.adaptive_avg_pool2d(target, h), idx)
                targets[layer].append(y_s)
    comps = {layer: {k: torch.cat(v, 0) for k, v in parts.items()}
             for layer, parts in bags.items()}
    targs = {layer: torch.cat(v, 0) for layer, v in targets.items()}
    return comps, targs


def _width_weights(c, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        even = nn.Linear(c, 64, bias=False).weight.detach().clone()
        odd = nn.Linear(c, 64, bias=False).weight.detach().clone()
    return even.cuda(), odd.cuda()


def _rms(x):
    return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-6)


def _compose_readout(spec, projs):
    parts, row = [], 0
    for name, width in spec:
        parts.append(projs[name][:, row:row + width])
        row += width
    if row != 64:
        raise ValueError(f"spec {spec} does not fill 64 channels")
    return _rms(torch.cat(parts, dim=1))


def _ridge_ap(x_train, y_train, x_val, label_val):
    x = x_train.detach().cpu().numpy().astype(np.float64)
    y = y_train.detach().cpu().numpy().reshape(-1).astype(np.float64)
    val = x_val.detach().cpu().numpy().astype(np.float64)
    label = label_val.detach().cpu().numpy().reshape(-1)
    mu = x.mean(axis=0)
    scale = x.std(axis=0).clip(1e-5)
    z = (x - mu) / scale
    gram = z.T @ z
    gram.flat[::len(gram) + 1] += 0.01 * len(z)
    coef = np.linalg.solve(gram, z.T @ (y - y.mean()))
    scores = ((val - mu) / scale) @ coef
    order = np.argsort(-scores)
    hit = label[order].cumsum()
    ap = float((hit / (np.arange(len(hit)) + 1))[label[order]].mean())
    return ap


def run_widths():
    global OUT, DATA, PRETRAIN
    import features as feat
    OUT, DATA, PRETRAIN = feat.OUT, feat.DATA, feat.PRETRAIN
    mobilenet_v2 = feat.mobilenet_v2
    OUT.mkdir(exist_ok=True)
    enc = mobilenet_v2(str(PRETRAIN)).cuda().eval()
    summary = {}
    for dsname in ("LEVIR", "SYSU", "WHU", "CDD"):
        root = DATA / (dsname + "-CD-256")
        train_c, train_t = _collect_width_components(
            enc, root, "train", 512, 2334, 2334)
        val_c, val_t = _collect_width_components(
            enc, root, "val", 384, 2335, 2334)
        result = {}
        for seed in WIDTH_SEEDS:
            result[str(seed)] = {}
            for layer, scale in ((2, "S2"), (3, "S3")):
                c = next(iter(train_c[layer].values())).shape[1]
                even, odd = _width_weights(c, seed)
                tr_p = {k: train_c[layer][k] @ even.T for k in ("m", "C", "R")}
                tr_o = {k: train_c[layer][k] @ odd.T for k in ("d", "p", "d0")}
                va_p = {k: val_c[layer][k] @ even.T for k in ("m", "C", "R")}
                va_o = {k: val_c[layer][k] @ odd.T for k in ("d", "p", "d0")}
                label = val_t[layer].reshape(-1) >= 0.5
                rows = {}
                for name, even_spec, odd_spec in WIDTH_SCHEMES:
                    x_tr = torch.cat((_compose_readout(even_spec, tr_p),
                                      _compose_readout(odd_spec, tr_o).abs()), dim=1)
                    x_va = torch.cat((_compose_readout(even_spec, va_p),
                                      _compose_readout(odd_spec, va_o).abs()), dim=1)
                    rows[name] = _ridge_ap(x_tr, train_t[layer],
                                           x_va, label) * 100.0
                result[str(seed)][scale] = rows
        means = {}
        for name, _, _ in WIDTH_SCHEMES:
            means[name] = {}
            for scale in ("S2", "S3"):
                means[name][scale] = float(np.mean(
                    [result[str(s)][scale][name] for s in WIDTH_SEEDS]))
        result["mean"] = means
        summary[dsname] = means
        (OUT / f"{dsname}_widths.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print(dsname, "widths done", flush=True)
    (OUT / "widths_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    _write_widths_report(OUT, summary)
    print("\n".join(_width_lines(summary)), flush=True)
    print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


def _readback_projection(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        even = nn.Conv2d(128, 16, 1, bias=False).cuda()
        odd = nn.Conv2d(64, 16, 1, bias=False).cuda()
    return even, odd


def _scale_offsets(g_sizes):
    sizes = [2 * g * g for g in g_sizes]
    offs = [0]
    for s in sizes:
        offs.append(offs[-1] + s)
    return sizes, offs


def _chroma_mask(names, root, target):
    pre, post = [], []
    for name in names:
        a = cv2.cvtColor(cv2.imread(str(root / "A" / name)), cv2.COLOR_BGR2RGB)
        b = cv2.cvtColor(cv2.imread(str(root / "B" / name)), cv2.COLOR_BGR2RGB)
        pre.append(cv2.resize(a, (256, 256)))
        post.append(cv2.resize(b, (256, 256)))
    diff = np.abs(np.asarray(pre, np.float32) - np.asarray(post, np.float32)).mean(axis=-1)
    truth = target > 0.5
    diluted = F.max_pool2d(truth.float(), kernel_size=5, stride=1, padding=2) > 0
    return (torch.from_numpy(diff >= 40.0).cuda().unsqueeze(1) & ~diluted)


def _decode(model, m_list, d_list):
    pyr = model.decoder.forward_pyramid(model.fuse(m_list, d_list))
    return model._resize(model.head(pyr[0]), (256, 256))


def _accumulate_fixed(logit, truth, store):
    pred = logit > 0
    store[0] += int((pred & truth).sum())
    store[1] += int((pred & ~truth).sum())
    store[2] += int((~pred & truth).sum())


def _f1(tp, fp, fn):
    return 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def run_readback():
    global OUT, DATA, WEIGHTS
    import features as feat
    OUT, DATA, WEIGHTS = feat.OUT, feat.DATA, feat.WEIGHTS
    CASANet, ds = feat.CASANet, feat.ds
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for dsname in ("LEVIR", "SYSU"):
        root = DATA / (dsname + "-CD-256")
        model = CASANet(collect_diag=False)
        state = torch.load(WEIGHTS / root.name / "best_model.pth",
                           map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.requires_grad_(False).cuda().eval()
        ctx = model.context
        tau, eta = 0.20, 0.25
        row_names = ("bypass", "add_pos", "add_posneg", "convex_full", "convex_same")
        result = {"dataset": dsname, "tau": tau, "eta": eta, "seeds": {}}
        for seed in READBACK_SEEDS:
            even, odd = _readback_projection(seed)
            fixed = {k: [0, 0, 0] for k in row_names}
            pair = {"fp_corrected": 0, "fp_new": 0, "tp_to_fn": 0, "fn_to_tp": 0,
                    "hc_fp_corrected": 0, "hc_fp_new": 0,
                    "s1_fg_dec": 0, "s1_fg_n": 0, "s1_bg_dec": 0, "s1_bg_n": 0}
            logits_store = {k: [] for k in row_names}
            truth_store = []
            chroma_store = []
            with torch.inference_mode():
                for image, target, names in _sample_batches(root, "val", 256, 2334):
                    a, b = image[:, :3], image[:, 3:]
                    m_raw, d_raw = model.dual_tar(
                        model.encoder(a)[1:], model.encoder(b)[1:])
                    mh = [ctx.norm_m[i](m_raw[i]) for i in range(4)]
                    dh = [ctx.norm_d[i](d_raw[i]) for i in range(4)]
                    queries, kh, vm, vd, priors = [], [], [], [], []
                    raw_m, raw_d = [], []
                    for i, grid in enumerate(ctx.grid_sizes):
                        u = torch.cat((even(torch.cat((mh[i], dh[i].abs()), 1)),
                                       odd(dh[i])), 1) / math.sqrt(32)
                        queries.append(u.flatten(2).transpose(1, 2))
                        w, s = ds.class_weights(ctx.guide(dh[i].abs()).sigmoid(), grid)
                        lifted = torch.cat(((1 + u.square().sum(1, keepdim=True)).sqrt(), u), 1)
                        mean = ds.pool_features(lifted, w, grid)
                        den = (mean[:, :, :1].square()
                               - mean[:, :, 1:].square().sum(2, keepdim=True)).clamp_min(1e-12).sqrt()
                        kh.append(mean / den)
                        vm.append(ds.pool_features(mh[i], w, grid)[:, 1::2])
                        vd.append(ds.pool_features(dh[i], w, grid))
                        priors.append(s.log() - math.log(grid * grid))
                        raw_m.append(ds.pool_features(m_raw[i], w, grid)[:, 1::2])
                        raw_d.append(ds.pool_features(d_raw[i], w, grid)[:, ::2])
                    kh_all = torch.cat(kh, 1)
                    vm_all = torch.cat(vm, 1)
                    vd_all = torch.cat(vd, 1)
                    vd_pos = vd_all[:, ::2]
                    vd_neg = vd_all[:, 1::2]
                    vm_raw = torch.cat(raw_m, 1)
                    vd_raw_pos = torch.cat(raw_d, 1)
                    prior = torch.cat(priors, 1)
                    g_sizes = ctx.grid_sizes
                    sizes, offs = _scale_offsets(g_sizes)
                    outs = {k: [[], []] for k in row_names}
                    for i, q in enumerate(queries):
                        h, w = m_raw[i].shape[-2:]
                        p = h * w
                        dist = ds.geodesic_sq(ds.lift(q).unsqueeze(2), kh_all.unsqueeze(2)).squeeze(2)
                        score = prior[:, None, :] - dist / (2 * tau * tau)
                        att = score.softmax(-1)
                        # readback maps for this scale
                        def reshape(vec):
                            return vec.transpose(1, 2).reshape(-1, 64, h, w)
                        rm = reshape(torch.bmm(att[:, :, 1::2], vm_all))
                        p_pos = torch.bmm(att[:, :, ::2], vd_pos)
                        b_neg = torch.bmm(att[:, :, 1::2], vd_neg)
                        pos_map = reshape(p_pos)
                        neg_map = reshape(b_neg)
                        mass_neg = att[:, :, 1::2].sum(-1, keepdim=True)
                        mass_pos = att[:, :, ::2].sum(-1, keepdim=True)
                        p_raw = torch.bmm(att[:, :, ::2], vd_raw_pos)
                        m_flat = m_raw[i].flatten(2).transpose(1, 2)
                        d_flat = d_raw[i].flatten(2).transpose(1, 2)
                        conv_m_full = reshape(torch.bmm(att[:, :, 1::2], vm_raw) - m_flat * mass_neg)
                        conv_d_full = reshape(p_raw - d_flat * mass_pos)
                        # same-scale slices
                        start = offs[i]
                        g = g_sizes[i]
                        g2 = g * g
                        pos_idx = torch.arange(start, start + 2 * g2, 2, device=att.device)
                        neg_idx = pos_idx + 1
                        cell_start = sum(gs * gs for gs in g_sizes[:i])
                        vm_raw_i = vm_raw[:, cell_start:cell_start + g2]
                        vd_raw_i = vd_raw_pos[:, cell_start:cell_start + g2]
                        att_m_i = att[:, :, neg_idx]
                        att_d_i = att[:, :, pos_idx]
                        m_flat_i = m_raw[i].flatten(2).transpose(1, 2)
                        d_flat_i = d_raw[i].flatten(2).transpose(1, 2)
                        conv_m_same = reshape(
                            torch.bmm(att_m_i, vm_raw_i)
                            - m_flat_i * att_m_i.sum(-1, keepdim=True))
                        conv_d_same = reshape(
                            torch.bmm(att_d_i, vd_raw_i)
                            - d_flat_i * att_d_i.sum(-1, keepdim=True))
                        m_add = m_raw[i] + eta * rm
                        updates = {
                            "bypass": (m_raw[i], d_raw[i]),
                            "add_pos": (m_add, d_raw[i] + eta * pos_map),
                            "add_posneg": (m_add, d_raw[i] + eta * (pos_map - neg_map)),
                            "convex_full": (m_raw[i] + eta * conv_m_full,
                                            d_raw[i] + eta * conv_d_full),
                            "convex_same": (m_raw[i] + eta * conv_m_same,
                                            d_raw[i] + eta * conv_d_same),
                        }
                        for k, (m_new, d_new) in updates.items():
                            outs[k][0].append(m_new)
                            outs[k][1].append(d_new)
                    truth = target > 0.5
                    chroma = _chroma_mask(names, root, target)
                    truth_store.append(truth.reshape(-1).cpu())
                    chroma_store.append(chroma.reshape(-1).cpu())
                    logs = {}
                    for k in row_names:
                        logit = _decode(model, outs[k][0], outs[k][1])
                        logs[k] = logit
                        _accumulate_fixed(logit, truth, fixed[k])
                        logits_store[k].append(logit.reshape(-1).cpu())
                    # pair comparisons (seed 2334 table and all seeds text)
                    pred_pos = logs["add_pos"] > 0
                    pred_neg = logs["add_posneg"] > 0
                    pair["fp_corrected"] += int((~truth & pred_pos & ~pred_neg).sum())
                    pair["fp_new"] += int((~truth & ~pred_pos & pred_neg).sum())
                    pair["tp_to_fn"] += int((truth & pred_pos & ~pred_neg).sum())
                    pair["fn_to_tp"] += int((truth & ~pred_pos & pred_neg).sum())
                    bg = chroma
                    pair["hc_fp_corrected"] += int((bg & pred_pos & ~pred_neg).sum())
                    pair["hc_fp_new"] += int((bg & ~pred_pos & pred_neg).sum())
                    # S1 energy changes
                    epos = (outs["add_pos"][1][0].square().sum(1, keepdim=True))
                    eneg = (outs["add_posneg"][1][0].square().sum(1, keepdim=True))
                    dec = eneg < epos
                    target_s1 = F.adaptive_avg_pool2d(target, epos.shape[-2:])
                    fg = target_s1 >= 0.5
                    bgg = target_s1 == 0.0
                    pair["s1_fg_dec"] += int((dec & fg).sum())
                    pair["s1_fg_n"] += int(fg.sum())
                    pair["s1_bg_dec"] += int((dec & bgg).sum())
                    pair["s1_bg_n"] += int(bgg.sum())
            # summary fixed
            fixed_rows = {}
            for k, (tp, fp, fn) in fixed.items():
                fixed_rows[k] = {"tp": tp, "fp": fp, "fn": fn, "f1": _f1(tp, fp, fn)}
            pair["fp_net"] = pair["fp_new"] - pair["fp_corrected"]
            pair["fn_net"] = pair["tp_to_fn"] - pair["fn_to_tp"]
            pair["hc_fp_net"] = pair["hc_fp_new"] - pair["hc_fp_corrected"]
            pair["s1_fg_dec_frac"] = (pair["s1_fg_dec"] / pair["s1_fg_n"]
                                      if pair["s1_fg_n"] else 0.0)
            pair["s1_bg_dec_frac"] = (pair["s1_bg_dec"] / pair["s1_bg_n"]
                                      if pair["s1_bg_n"] else 0.0)
            # equal recall across the 256-image subset
            truth_all = torch.cat(truth_store)
            chroma_all = torch.cat(chroma_store)
            logits_all = {k: torch.cat(v) for k, v in logits_store.items()}
            K = int((truth_all & (logits_all["bypass"] > 0)).sum())
            eq_rows = {}
            for k in row_names:
                vals = logits_all[k][truth_all]
                cutoff = vals.sort(descending=True).values[K - 1] if K > 0 else vals.max()
                pred = logits_all[k] >= cutoff
                eq_rows[k] = {
                    "cutoff": float(cutoff),
                    "tp": int((pred & truth_all).sum()),
                    "fp": int((pred & ~truth_all).sum()),
                    "hc_fp": int((pred & chroma_all).sum()),
                }
            result["seeds"][str(seed)] = {"fixed": fixed_rows, "pair": pair,
                                          "equal_recall": {"K": K, "rows": eq_rows}}
            print(dsname, seed, "pair", pair,
                  "fixed", {k: (v["fp"], v["fn"]) for k, v in fixed_rows.items()},
                  "eq", {k: (v["fp"], v["tp"]) for k, v in eq_rows.items()},
                  flush=True)
        (OUT / f"{dsname}_readback.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print(dsname, "readback done", flush=True)
    _write_readback_report(OUT, {
        d: json.loads((OUT / f"{d}_readback.json").read_text(encoding="utf-8"))
        for d in ("LEVIR", "SYSU")
    })
    print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["widths", "readback", "render-widths", "render-readback"])
    parser.add_argument("--dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.task == "render-widths":
        summary = json.loads((args.dir / "widths_summary.json").read_text(encoding="utf-8"))
        _write_widths_report(args.dir, summary)
        print("\n".join(_width_lines(summary)))
        raise SystemExit(0)
    if args.task == "render-readback":
        results = {
            d: json.loads((args.dir / f"{d}_readback.json").read_text(encoding="utf-8"))
            for d in ("LEVIR", "SYSU")
        }
        _write_readback_report(args.dir, results)
        print("wrote", args.dir / "readback_tables.md")
        raise SystemExit(0)
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if args.task == "widths":
        run_widths()
    else:
        run_readback()
