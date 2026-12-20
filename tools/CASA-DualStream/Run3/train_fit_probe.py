"""Quantify train-fit vs val/test generalization for Run2 checkpoints.

Run on the server GPU1 with the casacd python; writes JSON into the Run2
analysis directory.  Train is evaluated on the first 2000 images with the
deterministic eval transform (no augmentation, no shuffle).
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as tv_transforms

RUNTIME_MODELS = "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/models"
sys.path.insert(0, RUNTIME_MODELS)
from model.casa_net import CASANet  # noqa: E402
from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as T  # noqa: E402
from train_CASA import MEAN, STD, evaluate, make_loader  # noqa: E402

CKPT = "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2"
DATA = Path("/share_datasets/CD")
OUT = Path("/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe")
OUT.mkdir(parents=True, exist_ok=True)


def load_model(arm, dataset, which):
    model = CASANet(None, arm=arm, attention_seed=2334).cuda().eval()
    state = torch.load(f"{CKPT}/{arm}/{dataset}/{which}", map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        if "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    return model


def train_eval_loader(root, n=2000, batch_size=32, workers=2):
    ops = [T.Scale(256, 256), T.Normalize(MEAN, STD), T.ToTensor()]
    ds = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"),
                 transform=T.Compose(ops))
    ds = Subset(ds, list(range(min(n, len(ds)))))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                      pin_memory=False, drop_last=False)


def metrics_from_scores(scores):
    keys = ("F1", "recall", "precision", "OA", "IoU", "Kappa")
    out = {}
    for k in keys:
        if k in scores:
            out[k] = float(scores[k])
    # metric_tool keys may be lowercase/different names; dump all scalars too
    for k, v in scores.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def main():
    jobs = [
        ("SYSU-CD-256", "ALL", ("best", "last"), True),
        ("SYSU-CD-256", "BASE", ("best", "last"), True),
        ("SYSU-CD-256", "WO_ATTN", ("best",), False),
        ("SYSU-CD-256", "WO_MCCD", ("best",), False),
        ("LEVIR-CD-256", "ALL", ("best", "last"), True),
        ("LEVIR-CD-256", "BASE", ("best", "last"), True),
        ("LEVIR-CD-256", "WO_ATTN", ("best",), False),
        ("LEVIR-CD-256", "WO_MCCD", ("best",), False),
    ]
    results = {}
    loaders_cache = {}
    with torch.no_grad():
        for dataset, arm, whiches, with_val_test in jobs:
            root = DATA / dataset
            cache_key = f"train:{dataset}"
            if cache_key not in loaders_cache:
                loaders_cache[cache_key] = train_eval_loader(root)
            for which in whiches:
                fname = "best_model.pth" if which == "best" else "last.pth"
                model = load_model(arm, dataset, fname)
                entry = {}
                loss, scores, _ = evaluate(model, loaders_cache[cache_key], "cuda:0", per_image=False)
                entry["train_eval2000"] = {"loss": float(loss), **metrics_from_scores(scores)}
                if with_val_test:
                    for split in ("val", "test"):
                        loader = make_loader(root, split, batch_size=32, workers=2)
                        loss, scores, _ = evaluate(model, loader, "cuda:0", per_image=False)
                        entry[split] = {"loss": float(loss), **metrics_from_scores(scores)}
                key = f"{arm}/{dataset}/{which}"
                results[key] = entry
                print("DONE", key, json.dumps(entry, indent=None)[:600], flush=True)
                del model
    (OUT / "train_fit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("WROTE", OUT / "train_fit.json", flush=True)


if __name__ == "__main__":
    main()
