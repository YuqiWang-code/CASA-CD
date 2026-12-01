"""Test 4: is the Run13 CTRL decline explained by the common base?

Four evidence sources are collected here and compared between the Run12R and
Run13 CTRL arms:

* manifest / protocol diffs (initialisation order, guide, optimiser, seeds);
* FineRefine BN and per-channel weight statistics of the trained checkpoints;
* activation statistics averaged over the validation split (hooks);
* training curves and dataset label distributions.

Initialisation equivalence is checked by ``--mode dump-init``: each runtime is
imported in its own subprocess (the two ``model`` packages must never be mixed
in one process) and a state-dict plus fixed-input logits fingerprint is dumped.
``--mode compare-init`` then compares the two dumps.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

MANIFEST_KEYS = (
    "protocol", "module", "tar_variant", "decoder_variant", "context_seed",
    "seed", "selection_split", "batch_size", "max_steps_requested",
    "actual_steps", "epochs", "train_batches", "lr", "encoder_lr",
    "context_projection_weight_decay", "context_other_weight_decay",
    "optimizer", "deep_supervision", "guide_objective", "auxiliary_weights",
    "validation_threshold_grid", "warmup_steps", "lsd_geometry", "lsd_detail",
    "lsd_dim", "context_axis", "trainable_parameters", "deploy_parameters",
)


def _read(path):
    return json.loads(Path(path).read_text())


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): value}


def manifest_diff(run13, run12r, output):
    left = _read(Path(run13) / "run_manifest.json")
    right = _read(Path(run12r) / "run_manifest.json")
    rows = []
    for key in MANIFEST_KEYS:
        rows.append(dict(key=key, run13=left.get(key), run12r=right.get(key),
                         equal=(left.get(key) == right.get(key))))
    C.write_csv(Path(output) / "baseline" / "manifest_diff.csv", rows)
    only_left = sorted(set(_flatten(left)) - set(_flatten(right)))
    only_right = sorted(set(_flatten(right)) - set(_flatten(left)))
    print(f"[baseline] manifest keys run13-only={len(only_left)} run12r-only={len(only_right)}")
    return dict(rows=rows, run13_only=only_left, run12r_only=only_right)


def _bn_gain(layer, eps):
    var = layer.running_var.detach().float()
    weight = layer.weight.detach().float().abs()
    return (weight / (var + eps).sqrt()).cpu().numpy()


def fine_channel_stats(model, name, output):
    fine = model.fine
    eps = 1e-5
    rows = []
    for channel, value in enumerate(fine.fuse.weight.detach().float().flatten(1).norm(dim=1)):
        rows.append(dict(model=name, tensor="fuse.weight", channel=channel, value=float(value)))
    for module_name in ("norm", "dw_norm"):
        layer = getattr(fine, module_name)
        eps = float(getattr(layer, "eps", 1e-5))
        gain = _bn_gain(layer, eps)
        for channel, value in enumerate(gain):
            rows.append(dict(model=name, tensor=f"{module_name}.gain", channel=channel,
                             value=float(value)))
        rows.append(dict(model=name, tensor=f"{module_name}.running_var_mean", channel=-1,
                         value=float(layer.running_var.detach().float().mean())))
        rows.append(dict(model=name, tensor=f"{module_name}.num_batches", channel=-1,
                         value=float(getattr(layer, "num_batches_tracked", torch.tensor(0)))))
    for channel, value in enumerate(fine.dw.weight.detach().float().flatten(1).abs().mean(dim=1)):
        rows.append(dict(model=name, tensor="dw.weight.l1", channel=channel, value=float(value)))
    out_weight = fine.out.weight.detach().float()
    for channel, value in enumerate(out_weight.flatten(1).norm(dim=0)):
        rows.append(dict(model=name, tensor="out.weight.column_norm", channel=channel,
                         value=float(value)))
    rows.append(dict(model=name, tensor="out.bias", channel=0,
                     value=float(fine.out.bias.detach().float().abs().mean())))
    context = [p for n, p in model.named_parameters() if n.startswith("context.")]
    context_norm = float(torch.cat([p.detach().float().flatten() for p in context]).norm()) if context else 0.0
    gamma = getattr(getattr(model.context, "residual", None), "gamma", None)
    rows.append(dict(model=name, tensor="context.params.norm", channel=-1, value=context_norm))
    if gamma is not None:
        values = gamma.detach().float()
        rows.append(dict(model=name, tensor="hra.gamma.absmax", channel=-1,
                         value=float(values.abs().max())))
        rows.append(dict(model=name, tensor="hra.gamma.rms", channel=-1,
                         value=float(values.square().mean().sqrt())))
    C.write_csv(Path(output) / "baseline" / f"fine_channels_{name}.csv", rows)
    return rows


@torch.no_grad()
def activation_stats(model, loader, device, name, output, limit=0):
    modules = dict(fine_fuse=model.fine.fuse, fine_norm=model.fine.norm, fine_dw=model.fine.dw,
                   fine_dw_norm=model.fine.dw_norm, fine_out=model.fine.out, head=model.head)
    counts = 0
    store = {}

    def hook(key):
        def capture(module, inputs, out):
            tensor = out.detach().float()
            mean = tensor.mean(dim=(0, 2, 3))
            square = tensor.square().mean(dim=(0, 2, 3))
            zero = (tensor.abs() < 1e-6).float().mean(dim=(0, 2, 3))
            entry = store.setdefault(key, [torch.zeros_like(mean), torch.zeros_like(mean),
                                           torch.zeros_like(mean), 0])
            entry[0] += mean
            entry[1] += square
            entry[2] += zero
            entry[3] += 1
        return capture

    handles = [module.register_forward_hook(hook(key)) for key, module in modules.items()]
    try:
        index = 0
        for images, _ in loader:
            images = images.to(device)
            model(images[:, :3], images[:, 3:], return_aux=True)
            counts += images.shape[0]
            index += images.shape[0]
            if limit and index >= limit:
                break
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for key, entry in store.items():
        mean, square, zero, batches = entry
        mean = mean / batches
        rms = (square / batches).sqrt()
        zero = zero / batches
        for channel in range(mean.shape[0]):
            rows.append(dict(model=name, tensor=key, channel=channel,
                             mean=float(mean[channel]), rms=float(rms[channel]),
                             near_zero_fraction=float(zero[channel])))
    C.write_csv(Path(output) / "baseline" / f"activations_{name}.csv", rows)
    print(f"[baseline] activations {name}: {counts} images")
    return rows


def curve_stats(log_path, output, name):
    pattern = re.compile(r"Epoch\s+(\d+)/\d+\s*\|\s*Loss=([\d.]+).*?Recall=([\d.]+)\s*\|\s*"
                         r"Precision=([\d.]+)\s*\|\s*OA=([\d.]+)\s*\|\s*F1=([\d.]+)")
    rows = []
    for line in Path(log_path).read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            rows.append(dict(model=name, epoch=int(match.group(1)), loss=float(match.group(2)),
                             recall=float(match.group(3)), precision=float(match.group(4)),
                             oa=float(match.group(5)), f1=float(match.group(6))))
    C.write_csv(Path(output) / "baseline" / f"curves_{name}.csv", rows)
    if rows:
        best = max(rows, key=lambda row: row["f1"])
        print(f"[baseline] curve {name}: {len(rows)} epochs, best F1 {best['f1']:.4f} "
              f"@ {best['epoch']}")


def data_stats(dataset, split, output, name, limit=0):
    loader, files = C.build_loader(dataset, split, 32, 0)
    rows = []
    index = 0
    for images, targets in loader:
        target = targets[:, 0].numpy() > 0
        for sample in range(target.shape[0]):
            mask = target[sample]
            labels, areas = C.label_components(mask)
            changed = int(mask.sum())
            rows.append(dict(dataset=dataset, split=split, index=index, changed=changed,
                             fraction=float(changed) / mask.size,
                             components=int(areas.size),
                             tiny=int((areas <= 16).sum()), small=int(((areas > 16) & (areas <= 64)).sum()),
                             medium=int(((areas > 64) & (areas <= 256)).sum()),
                             large=int((areas > 256).sum())))
            index += 1
        if limit and index >= limit:
            break
    C.write_csv(Path(output) / "baseline" / f"data_{name}.csv", rows)
    fraction = np.mean([row["fraction"] for row in rows]) if rows else float("nan")
    empty = np.mean([row["components"] == 0 for row in rows]) if rows else float("nan")
    tiny = sum(row["tiny"] for row in rows) / max(1, sum(row["components"] for row in rows))
    print(f"[baseline] data {dataset}/{split}: {len(rows)} images, mean change {fraction:.4f}, "
          f"empty {empty:.3f}, tiny component share {tiny:.3f}")
    return rows


def _fingerprint(model, device):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().float().cpu().numpy().tobytes())
    torch.manual_seed(0)
    images = torch.randn(2, 6, 128, 128, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(images[:, :3], images[:, 3:])[0]
    return dict(state=digest.hexdigest(), logits_sum=float(logits.sum()), logits_abs=float(logits.abs().mean()))


def _runtime_config(runtime):
    import importlib.util
    matches = sorted((Path(runtime) / "train_scripts").glob("CASA-MinorGoal/*/config.py"))
    if not matches:
        raise FileNotFoundError(f"no runtime config below {runtime}")
    spec = importlib.util.spec_from_file_location("runtime_config", matches[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump_init(runtime, arm, seed, device, output):
    C.add_runtime(runtime)
    from model.casa_net import CASANet
    config = _runtime_config(runtime)
    base = arm.rsplit("-", 1)[0]
    kwargs = config.context_kwargs(arm)
    kwargs["context_seed"] = seed
    torch.manual_seed(seed)
    model = CASANet(None, **kwargs).to(device)
    payload = _fingerprint(model, device)
    payload.update(runtime=str(runtime), arm=arm, seed=seed,
                   context_seed=kwargs["context_seed"],
                   trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   keys=len(model.state_dict()))
    label = f"{Path(runtime).parent.name}_{arm}"
    C.write_json(Path(output) / "baseline" / f"init_{label}.json", payload)
    print(f"[baseline] dump-init {runtime} {arm}: {payload['state'][:12]} logits {payload['logits_sum']:.5f}")


def compare_init(output):
    files = [path for path in sorted((Path(output) / "baseline").glob("init_*.json"))
             if path.name != "init_compare.json"]
    if len(files) < 2:
        print("[baseline] compare-init needs two dumps")
        return
    payloads = [json.loads(path.read_text()) for path in files]
    grouped = {}
    for item in payloads:
        grouped.setdefault(item["arm"], {})[Path(item["runtime"]).parent.name] = item
    summary = []
    for arm in sorted(grouped):
        entries = grouped[arm]
        left = entries.get("Run13")
        right = next((value for name, value in entries.items() if name != "Run13"), None)
        if left is None or right is None:
            continue
        summary.append(dict(arm=arm, left=left["runtime"], right=right["runtime"],
                            seed=left["seed"], context_seed=left["context_seed"],
                            keys=left["keys"], trainable=left["trainable"],
                            state_equal=(left["state"] == right["state"]),
                            logits_sum_diff=abs(left["logits_sum"] - right["logits_sum"]),
                            logits_abs_diff=abs(left["logits_abs"] - right["logits_abs"]),
                            trainable_diff=left["trainable"] - right["trainable"]))
    C.write_json(Path(output) / "baseline" / "init_compare.json", summary)
    print(f"[baseline] compare-init: {json.dumps(summary)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="manifest",
                        choices=("manifest", "checkpoint", "curves", "data", "dump-init",
                                 "compare-init"))
    parser.add_argument("--run13", default=str(C.RUN13_ROOT))
    parser.add_argument("--run12r", default=str(C.RUN12R_ROOT))
    parser.add_argument("--dataset", default="SYSU-CD-256")
    parser.add_argument("--seed", default="2334")
    parser.add_argument("--arm13", default="CTRL-2334")
    parser.add_argument("--arm12r", default="CTRL-2334")
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--output-dir", default=str(C.DIAG_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--runtime", default="")
    parser.add_argument("--source", default="run13", choices=("run13", "run12r"))
    parser.add_argument("--module", default="guide")
    parser.add_argument("--arm", default="CTRL-2334")
    parser.add_argument("--log", default="")
    parser.add_argument("--ckpt-root", default="",
                        help="checkpoint root override for the selected --source")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()
    output = Path(args.output_dir)
    (output / "baseline").mkdir(parents=True, exist_ok=True)
    from common import add_runtime
    add_runtime(args.runtime or str(C.RUN13_ROOT / "runtime"))
    if args.mode == "manifest":
        manifest_diff(Path(args.run13) / args.arm13 / args.dataset,
                      Path(args.run12r) / args.arm12r / args.dataset, output)
    elif args.mode == "checkpoint":
        from common import add_runtime
        add_runtime(args.runtime or str(C.RUN13_ROOT / "runtime"))
        root = args.run13 if args.source == "run13" else args.run12r
        arm = args.arm13 if args.source == "run13" else args.arm12r
        ckpt_root = Path(args.ckpt_root) if args.ckpt_root else (
            C.RUN13_CKPT if args.source == "run13" else C.RUN12R_CKPT)
        ckpt = ckpt_root / arm / args.dataset
        run_dir = Path(root) / arm / args.dataset
        model, manifest, record = C.load_model(run_dir, ckpt, args.checkpoint, "cpu")
        fine_channel_stats(model, f"{args.source}_{arm}_{args.dataset}_{args.checkpoint}", output)
        del model
        model, manifest, record = C.load_model(run_dir, ckpt, args.checkpoint, args.device)
        loader, _ = C.build_loader(args.dataset, args.split, 16, 0)
        activation_stats(model, loader, args.device,
                         f"{args.source}_{arm}_{args.dataset}_{args.checkpoint}",
                         output, args.limit)
    elif args.mode == "curves":
        for root, arm, source in ((args.run13, args.arm13, "run13"),
                                  (args.run12r, args.arm12r, "run12r")):
            log = Path(root) / arm / args.dataset / "train_log.txt"
            if log.exists():
                curve_stats(log, output, f"{source}_{arm}_{args.dataset}")
    elif args.mode == "data":
        for dataset in ("SYSU-CD-256", "LEVIR-CD-256"):
            for split in ("train", "val"):
                data_stats(dataset, split, output, f"{dataset}_{split}", args.limit)
    elif args.mode == "dump-init":
        dump_init(Path(args.runtime or str(C.RUN13_ROOT / "runtime")), args.arm, int(args.seed), args.device, output)
    elif args.mode == "compare-init":
        compare_init(output)


if __name__ == "__main__":
    main()
