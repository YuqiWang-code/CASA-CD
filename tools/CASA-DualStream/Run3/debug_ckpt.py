import sys, torch
from pathlib import Path
RUNTIME_MODELS = "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/models"
sys.path.insert(0, RUNTIME_MODELS)
from train_CASA import MEAN, STD, make_loader, evaluate
from dataset.dataset import Dataset
from dataset import casa_transforms as T
from model.casa_net import CASANet
from torch.utils.data import DataLoader, Subset

CKPT = "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2"
for p in [f"{CKPT}/ALL/SYSU-CD-256/last.pth", f"{CKPT}/ALL/SYSU-CD-256/best_model.pth"]:
    s = torch.load(p, map_location="cpu", weights_only=False)
    print("FILE", p, "type", type(s), flush=True)
    if isinstance(s, dict):
        print(" KEYS", list(s.keys())[:20], flush=True)
        for k, v in s.items():
            if isinstance(v, dict):
                print("  sub", k, "len", len(v), "first", list(v.keys())[:3], flush=True)
            else:
                print("  val", k, type(v), str(v)[:80], flush=True)

root = Path("/share_datasets/CD/LEVIR-CD-256")
print("train.txt head", open(root / "list" / "train.txt").read().splitlines()[:3], flush=True)
for split in ("train", "val"):
    lines = open(root / "list" / f"{split}.txt").read().splitlines()
    print(split, "n", len(lines), "head", lines[:2], flush=True)
ops = [T.Scale(256, 256), T.Normalize(MEAN, STD), T.ToTensor()]
ds = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"), transform=T.Compose(ops))
for i in (0, 1, 2, 10, 100):
    img, lab = ds[i]
    print("ITEM", i, "img", tuple(img.shape), float(img[:, :3].mean()), float(img[:, 3:].mean()), "lab", tuple(lab.shape), float(lab.float().mean()), flush=True)

model = CASANet(None, arm="ALL", attention_seed=2334).cuda().eval()
state = torch.load(f"{CKPT}/ALL/LEVIR-CD-256/best_model.pth", map_location="cpu", weights_only=False)
if "state_dict" in state:
    state = state["state_dict"]
print("best keys", list(state.keys())[:3], len(state), flush=True)
missing, unexpected = model.load_state_dict(state, strict=False)
print("load missing", len(missing), missing[:5], "unexpected", len(unexpected), unexpected[:5], flush=True)

loader = DataLoader(Subset(ds, list(range(2000))), batch_size=32, shuffle=False, num_workers=2)
loss, scores, _ = evaluate(model, loader, "cuda:0", per_image=False)
print("TRAIN_EVAL2000", loss, {k: round(float(v), 4) for k, v in scores.items() if isinstance(v, (int, float))}, flush=True)
vals = make_loader(root, "val", batch_size=32, workers=2)
loss, scores, _ = evaluate(model, vals, "cuda:0", per_image=False)
print("VAL", loss, {k: round(float(v), 4) for k, v in scores.items() if isinstance(v, (int, float))}, flush=True)
